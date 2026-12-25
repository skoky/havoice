//! The device as a **voice satellite** for your own assistant: after its wake word it streams
//! its microphone to this program, and the reply plays on its speaker. That is the job Home
//! Assistant's Assist pipeline normally does; here this program does it instead.
//!
//! ```no_run
//! # async fn demo() -> anyhow::Result<()> {
//! use std::sync::Arc;
//! use havoice::voice::{Satellite, VoiceEvent};
//!
//! let pe = Arc::new(havoice::VoicePe::from_env().await?);
//! let mut sat = Satellite::subscribe(pe.clone()).await?;
//! while let Some(ev) = sat.next().await {
//!     match ev {
//!         VoiceEvent::Start(req) => {
//!             println!("woken by {:?}", req.wake_word);
//!             sat.accept().await?;            // the device starts streaming its microphone
//!         }
//!         VoiceEvent::Audio(samples) => {
//!             // 16 kHz mono i16: feed your speech recogniser. When the user is done:
//!             // sat.stop_listening("what they said").await?;
//!             // sat.reply_pcm(&answer, "the answer", false).await?;
//!             # let _ = samples;
//!         }
//!         _ => {}
//!     }
//! }
//! # Ok(()) }
//! ```
//!
//! # How a conversation goes
//!
//! 1. The device detects a wake word on its own (microWakeWord, e.g. *Ahoj Hugo*), or the
//!    centre button is pressed, or an [`announce`](Satellite::announce) with
//!    `start_conversation` finishes - and sends [`VoiceEvent::Start`].
//! 2. [`accept`](Satellite::accept): the device streams [`VoiceEvent::Audio`] - 16 kHz mono
//!    16-bit PCM, already through its XMOS chip (echo cancellation, beamforming, noise
//!    suppression). It keeps streaming until told to stop.
//! 3. [`stop_listening`](Satellite::stop_listening) stops the microphone.
//! 4. [`reply_pcm`](Satellite::reply_pcm) / [`reply_url`](Satellite::reply_url) plays the
//!    answer and ends the run; [`finish`](Satellite::finish) ends it silently,
//!    [`error`](Satellite::error) with the device's error sound.
//!
//! The device can end a run itself (button, mute switch, the *Stop* wake word):
//! [`VoiceEvent::Stop`].
//!
//! # One owner
//!
//! The firmware lets **one** API client own its voice assistant. If Home Assistant already uses
//! the device for Assist, [`Satellite::subscribe`] fails and says so; remove the device from
//! Home Assistant's ESPHome integration (or stop that program) first. Everything else in this
//! crate keeps working next to Home Assistant.
//!
//! # Replies
//!
//! The firmware's voice assistant has no raw-audio speaker path (its feature flags lack
//! `SPEAKER`), so a reply is a URL the device fetches: [`reply_pcm`](Satellite::reply_pcm)
//! encodes FLAC and serves it from this computer (see [`crate::serve`]), which the device must
//! be able to reach over HTTP.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, bail};
use esphome_client::types as pb;
use esphome_client::types::EspHomeMessage as Msg;
use pb::VoiceAssistantEvent as Ev;
use tokio::sync::broadcast;

use crate::VoicePe;
use crate::audio::Pcm;
use crate::serve;

/// Sample rate of the microphone stream (mono, signed 16-bit).
pub const MIC_RATE: u32 = 16_000;

/// What the device asked for when it started a run.
#[derive(Debug, Clone)]
pub struct StartRequest {
    /// The wake word that triggered it (`"Ahoj Hugo"`), empty when started by the button or
    /// after an announcement.
    pub wake_word: String,
    /// Conversation id from an earlier [`reply`](Satellite::reply_url) that continued.
    pub conversation_id: String,
    /// The device wants the server to detect the end of speech (it always does today).
    pub wants_vad: bool,
    /// The device wants the server to detect the wake word in the stream (not used by the
    /// current Voice PE firmware, which detects it on the device).
    pub wants_wake_word: bool,
    /// Noise suppression / auto gain / volume settings the device applies to the stream.
    pub audio_settings: Option<pb::VoiceAssistantAudioSettings>,
}

/// Something the voice assistant side of the device did.
#[derive(Debug, Clone)]
pub enum VoiceEvent {
    /// The device wants to start a run: [`accept`](Satellite::accept) or
    /// [`reject`](Satellite::reject) it.
    Start(StartRequest),
    /// Microphone samples, [`MIC_RATE`] Hz mono.
    Audio(Vec<i16>),
    /// The device marked the end of the microphone stream.
    AudioEnd,
    /// The device ended the run itself (button, mute, *Stop* wake word).
    Stop,
    /// An [`announce`](Satellite::announce) finished playing.
    AnnounceFinished {
        /// Whether it played.
        success: bool,
    },
    /// This receiver fell behind and `n` device messages (possibly audio) were lost.
    Dropped(u64),
}

/// The device's voice assistant, owned by this program. See the [module docs](self).
pub struct Satellite {
    pe: Arc<VoicePe>,
    rx: broadcast::Receiver<Msg>,
    /// `end` arrived together with the last audio frame; reported on the next call
    end_pending: bool,
}

impl Satellite {
    /// Take over the device's voice assistant, asking for microphone audio over the API
    /// connection. Fails if another client (usually Home Assistant) already owns it.
    pub async fn subscribe(pe: Arc<VoicePe>) -> Result<Self> {
        let rx = pe.client().subscribe();
        // the firmware rejects a second owner only in its log, so listen for that
        let mut log = pe.client().subscribe();
        pe.client().subscribe_logs(pb::LogLevel::Error).await?;
        pe.client()
            .send(pb::SubscribeVoiceAssistantRequest {
                subscribe: true,
                flags: pb::VoiceAssistantSubscribeFlag::VoiceAssistantSubscribeApiAudio as u32,
            })
            .await?;
        if let Some(owner) = other_owner(&mut log, Duration::from_millis(1500)).await {
            bail!(
                "the device's voice assistant is already used by {owner} - remove the device from \
                 Home Assistant's ESPHome integration (or stop that program), then try again"
            );
        }
        Ok(Self {
            pe,
            rx,
            end_pending: false,
        })
    }

    /// The device this satellite runs on.
    pub fn device(&self) -> &Arc<VoicePe> {
        &self.pe
    }

    /// Next event; `None` once the connection is gone.
    pub async fn next(&mut self) -> Option<VoiceEvent> {
        if std::mem::take(&mut self.end_pending) {
            return Some(VoiceEvent::AudioEnd);
        }
        loop {
            let msg = match self.rx.recv().await {
                Ok(m) => m,
                Err(broadcast::error::RecvError::Lagged(n)) => return Some(VoiceEvent::Dropped(n)),
                Err(_) => return None,
            };
            match msg {
                Msg::VoiceAssistantRequest(r) if r.start => {
                    use pb::VoiceAssistantRequestFlag as F;
                    return Some(VoiceEvent::Start(StartRequest {
                        wake_word: r.wake_word_phrase,
                        conversation_id: r.conversation_id,
                        wants_vad: r.flags & F::VoiceAssistantRequestUseVad as u32 != 0,
                        wants_wake_word: r.flags & F::VoiceAssistantRequestUseWakeWord as u32 != 0,
                        audio_settings: r.audio_settings,
                    }));
                }
                Msg::VoiceAssistantRequest(_) => return Some(VoiceEvent::Stop),
                Msg::VoiceAssistantAudio(a) => {
                    if a.data.is_empty() {
                        if a.end {
                            return Some(VoiceEvent::AudioEnd);
                        }
                        continue;
                    }
                    self.end_pending = a.end;
                    return Some(VoiceEvent::Audio(samples(&a.data)));
                }
                Msg::VoiceAssistantAnnounceFinished(f) => {
                    return Some(VoiceEvent::AnnounceFinished { success: f.success });
                }
                _ => {}
            }
        }
    }

    /// Accept a [`VoiceEvent::Start`]: the device starts streaming its microphone and shows
    /// that it listens.
    pub async fn accept(&self) -> Result<()> {
        // port 0 = audio over this API connection, not UDP
        self.pe
            .client()
            .send(pb::VoiceAssistantResponse {
                port: 0,
                error: false,
            })
            .await?;
        self.event(Ev::VoiceAssistantRunStart, &[]).await?;
        self.event(Ev::VoiceAssistantSttStart, &[]).await
    }

    /// Decline a [`VoiceEvent::Start`] (e.g. busy); the device goes back to waiting.
    pub async fn reject(&self) -> Result<()> {
        self.pe
            .client()
            .send(pb::VoiceAssistantResponse {
                port: 0,
                error: true,
            })
            .await
    }

    /// Tell the device speech was heard (its LEDs may react).
    pub async fn speech_started(&self) -> Result<()> {
        self.event(Ev::VoiceAssistantSttVadStart, &[]).await
    }

    /// Stop the microphone stream; `text` is what was understood (the firmware may log it).
    pub async fn stop_listening(&self, text: &str) -> Result<()> {
        self.event(Ev::VoiceAssistantSttVadEnd, &[]).await?;
        self.event(Ev::VoiceAssistantSttEnd, &[("text", text)])
            .await
    }

    /// Play the answer at `url` (FLAC or MP3) and end the run. With `continue_conversation`
    /// the device listens again after playing, without a wake word.
    pub async fn reply_url(
        &self,
        url: &str,
        text: &str,
        continue_conversation: bool,
    ) -> Result<()> {
        let cont = if continue_conversation { "1" } else { "0" };
        self.event(Ev::VoiceAssistantIntentStart, &[]).await?;
        self.event(
            Ev::VoiceAssistantIntentEnd,
            &[("continue_conversation", cont)],
        )
        .await?;
        self.event(Ev::VoiceAssistantTtsStart, &[("text", text)])
            .await?;
        self.event(Ev::VoiceAssistantTtsEnd, &[("url", url)])
            .await?;
        self.finish().await
    }

    /// [`reply_url`](Self::reply_url) with audio generated here: encoded to FLAC and served
    /// from this computer. Returns the URL.
    pub async fn reply_pcm(
        &self,
        pcm: &Pcm,
        text: &str,
        continue_conversation: bool,
    ) -> Result<String> {
        let url = serve::serve_bytes(pcm.to_flac()?, "reply.flac", self.pe.ip()).await?;
        self.reply_url(&url, text, continue_conversation).await?;
        Ok(url)
    }

    /// End the run without an answer.
    pub async fn finish(&self) -> Result<()> {
        self.event(Ev::VoiceAssistantRunEnd, &[]).await
    }

    /// End the run with an error (`code` such as `stt-no-text-recognized`); the firmware
    /// shows its error state.
    pub async fn error(&self, code: &str, message: &str) -> Result<()> {
        self.event(
            Ev::VoiceAssistantError,
            &[("code", code), ("message", message)],
        )
        .await?;
        self.finish().await
    }

    /// Play `url` (FLAC or MP3) as an announcement outside a run. With `start_conversation`
    /// the device then listens, without a wake word, and sends [`VoiceEvent::Start`].
    /// [`VoiceEvent::AnnounceFinished`] follows when it has played.
    pub async fn announce(&self, url: &str, text: &str, start_conversation: bool) -> Result<()> {
        self.pe
            .client()
            .send(pb::VoiceAssistantAnnounceRequest {
                media_id: url.into(),
                text: text.into(),
                preannounce_media_id: String::new(),
                start_conversation,
            })
            .await
    }

    /// [`announce`](Self::announce) audio generated here. Returns the URL.
    pub async fn announce_pcm(
        &self,
        pcm: &Pcm,
        text: &str,
        start_conversation: bool,
    ) -> Result<String> {
        let url = serve::serve_bytes(pcm.to_flac()?, "announce.flac", self.pe.ip()).await?;
        self.announce(&url, text, start_conversation).await?;
        Ok(url)
    }

    /// Give the voice assistant back, so another client (Home Assistant) can take it.
    /// Disconnecting does the same.
    pub async fn unsubscribe(self) -> Result<()> {
        self.pe
            .client()
            .send(pb::SubscribeVoiceAssistantRequest {
                subscribe: false,
                flags: 0,
            })
            .await
    }

    async fn event(&self, kind: Ev, data: &[(&str, &str)]) -> Result<()> {
        self.pe
            .client()
            .send(pb::VoiceAssistantEventResponse {
                event_type: kind as i32,
                data: data
                    .iter()
                    .map(|(name, value)| pb::VoiceAssistantEventData {
                        name: (*name).into(),
                        value: (*value).into(),
                    })
                    .collect(),
            })
            .await
    }
}

/// Little-endian 16-bit PCM bytes to samples (an odd trailing byte is dropped).
fn samples(data: &[u8]) -> Vec<i16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect()
}

/// Watch the device log for the firmware refusing us as a second voice assistant client;
/// returns the current owner as the log names it.
async fn other_owner(log: &mut broadcast::Receiver<Msg>, wait: Duration) -> Option<String> {
    let mut refused = false;
    let deadline = tokio::time::Instant::now() + wait;
    loop {
        let msg = match tokio::time::timeout_at(deadline, log.recv()).await {
            Ok(Ok(m)) => m,
            Ok(Err(broadcast::error::RecvError::Lagged(_))) => continue,
            _ => break,
        };
        let Msg::SubscribeLogsResponse(l) = msg else {
            continue;
        };
        // one message, several lines:
        //   Multiple API Clients attempting to connect to Voice Assistant
        //   Current client: Home Assistant 2026.11.1 (10.0.10.112)
        //   New client: havoice (10.0.10.110)
        // (older firmware logs them as separate messages)
        let text = strip_ansi(&String::from_utf8_lossy(&l.message));
        refused |= text.contains("Multiple API Clients");
        if refused && let Some(who) = current_client(&text) {
            return Some(who);
        }
    }
    refused.then(|| "another API client".to_string())
}

/// `Home Assistant 2026.11.1 (10.0.10.112)` from a `Current client: ...` line.
fn current_client(text: &str) -> Option<String> {
    let (_, rest) = text.split_once("Current client:")?;
    Some(rest.lines().next().unwrap_or("").trim().to_string()).filter(|s| !s.is_empty())
}

/// Drop ANSI colour codes (`\x1b[...m`) the firmware puts around log lines.
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_bytes_to_samples() {
        assert_eq!(
            samples(&[0x01, 0x00, 0xff, 0xff, 0x00, 0x80, 0x7f]),
            vec![1, -1, i16::MIN]
        );
    }

    #[test]
    fn owner_from_log_line() {
        // as the 2026.12 firmware sends it: one message, three lines
        let msg = "\x1b[1;31m[E][voice_assistant:728]: Multiple API Clients attempting to connect \
                   to Voice Assistant\n  Current client: Home Assistant 2026.11.1 (10.0.10.112)\n  \
                   New client: havoice (10.0.10.110)\x1b[0m";
        assert_eq!(
            current_client(&strip_ansi(msg)).as_deref(),
            Some("Home Assistant 2026.11.1 (10.0.10.112)")
        );
        // older firmware: a line of its own
        assert_eq!(
            current_client(&strip_ansi(
                "\x1b[0;31m[E][voice_assistant:239]: Current client: Home Assistant 2026.11 (10.0.0.2)\x1b[0m"
            ))
            .as_deref(),
            Some("Home Assistant 2026.11 (10.0.0.2)")
        );
        assert_eq!(current_client("New client: havoice"), None);
    }
}
