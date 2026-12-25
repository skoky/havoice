//! The Voice PE as a microphone and speaker for this computer, in place of Home Assistant's
//! Assist: say the wake word (e.g. *Ahoj Hugo*) or press the centre button, speak, and the
//! recording is saved as a WAV here and played back on the device. The LED ring is green while
//! the device is unlocked (listening).
//!
//!     cargo run --example satellite                   # wait for the wake word, repeat forever
//!     cargo run --example satellite -- --trigger      # start right away: beep, then listen
//!     cargo run --example satellite -- --secs 30 --silence 0   # how long does the device stream?
//!     cargo run --example satellite -- --no-playback --out ~/recordings
//!
//! A recording ends after `--silence` seconds of quiet following speech (0 = never), after
//! `--secs`, or when the device ends the run (button, mute, *Stop*). Each one prints what the
//! stream looked like: frames, frame size, real-time rate, gaps, level.
//!
//! Only one API client may own the device's voice assistant: if Home Assistant uses this device
//! for Assist, remove it from Home Assistant's ESPHome integration first. Playback needs the
//! device to reach this computer over HTTP (allow the port in the firewall on Linux/Windows).
//!
//! Pure Rust and network only: the same on macOS, Windows, Linux and a Raspberry Pi.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use havoice::audio::{envelope, sine};
use havoice::voice::{MIC_RATE, Satellite, VoiceEvent};
use havoice::{Pcm, Rgb, VoicePe};

#[derive(Parser)]
struct Args {
    /// Longest recording, seconds.
    #[arg(long, default_value_t = 10.0)]
    secs: f32,
    /// Seconds of quiet after speech that end a recording (0 = record the full --secs).
    #[arg(long, default_value_t = 1.2)]
    silence: f32,
    /// RMS level (0..32767) that counts as speech.
    #[arg(long, default_value_t = 400.0)]
    level: f32,
    /// Folder for the WAV files.
    #[arg(long, default_value = "recordings")]
    out: PathBuf,
    /// Don't play the recording back on the device.
    #[arg(long)]
    no_playback: bool,
    /// Start a conversation at once (beep, then listen) instead of waiting for the wake word.
    #[arg(long)]
    trigger: bool,
    /// Stop after one recording.
    #[arg(long)]
    once: bool,
    /// LED ring colour while unlocked (listening), hex `rrggbb`, or `none` to leave the LEDs
    /// to the firmware.
    #[arg(long, default_value = "00ff00")]
    unlocked_color: String,
}

/// One run being recorded, with what the stream looked like.
struct Take {
    pcm: Pcm,
    accepted: Instant,
    first: Option<Instant>,
    last: Instant,
    frames: usize,
    frame_min: usize,
    frame_max: usize,
    max_gap: Duration,
    heard_speech: bool,
    quiet_since: Option<Instant>,
}

impl Take {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            pcm: Pcm::new(MIC_RATE),
            accepted: now,
            first: None,
            last: now,
            frames: 0,
            frame_min: usize::MAX,
            frame_max: 0,
            max_gap: Duration::ZERO,
            heard_speech: false,
            quiet_since: None,
        }
    }

    /// Add a frame; true when the recording should end.
    fn push(&mut self, samples: &[i16], args: &Args) -> bool {
        let now = Instant::now();
        if self.first.is_some() {
            self.max_gap = self.max_gap.max(now - self.last);
        } else {
            self.first = Some(now);
        }
        self.last = now;
        self.frames += 1;
        self.frame_min = self.frame_min.min(samples.len());
        self.frame_max = self.frame_max.max(samples.len());
        self.pcm.samples.extend_from_slice(samples);

        if rms(samples) >= args.level {
            if !self.heard_speech {
                eprintln!("  speech");
            }
            self.heard_speech = true;
            self.quiet_since = None;
        } else if self.heard_speech {
            self.quiet_since.get_or_insert(now);
        }
        let quiet_for = self.quiet_since.map_or(Duration::ZERO, |t| now - t);
        self.pcm.seconds() >= args.secs
            || (args.silence > 0.0 && quiet_for.as_secs_f32() >= args.silence)
    }

    fn report(&self, why: &str) {
        let audio = self.pcm.seconds();
        let wall = self.first.map_or(0.0, |f| (self.last - f).as_secs_f32());
        println!("  ended: {why}");
        println!(
            "  {audio:.2} s of audio in {} frames ({}..{} samples each), first frame {} ms after accept",
            self.frames,
            if self.frames == 0 { 0 } else { self.frame_min },
            self.frame_max,
            self.first.map_or(0, |f| (f - self.accepted).as_millis())
        );
        if wall > 0.5 {
            println!(
                "  real-time rate {:.0} samples/s (expect {MIC_RATE}), longest gap {} ms",
                (self.pcm.samples.len() as f32) / wall,
                self.max_gap.as_millis()
            );
        }
        let peak = self
            .pcm
            .samples
            .iter()
            .map(|s| s.unsigned_abs())
            .max()
            .unwrap_or(0);
        println!(
            "  level: rms {:.0}, peak {peak}{}",
            rms(&self.pcm.samples),
            if self.heard_speech {
                ""
            } else {
                "  (no speech above --level)"
            }
        );
    }
}

fn rms(s: &[i16]) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    let sum: f64 = s.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum / s.len() as f64).sqrt() as f32
}

fn beep() -> Pcm {
    let mut p = Pcm::new(22_050);
    p.push(0.18, |t| {
        0.4 * sine(880.0, t) * envelope(t, 0.18, 0.01, 0.08)
    });
    p
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.out)?;
    let unlocked_color = match args.unlocked_color.as_str() {
        "none" | "off" => None,
        hex => Some(Rgb::hex(hex)?),
    };

    let pe = Arc::new(VoicePe::from_env().await?);
    let info = pe.info().await?;
    println!(
        "{} - ESPHome {}, voice flags {:#b}",
        info.friendly_name, info.esphome_version, info.voice_assistant_feature_flags
    );
    let mut sat = Satellite::subscribe(pe.clone()).await?;
    println!("voice assistant is ours");

    if args.trigger {
        sat.announce_pcm(&beep(), "", true).await?;
        println!("triggered - speak after the beep");
    } else {
        println!("say the wake word (\"Ahoj Hugo\") or press the centre button - Ctrl-C to stop");
    }

    let mut take: Option<Take> = None;
    let mut stray_audio = 0usize;
    let mut count = 0usize;
    loop {
        let ev = tokio::select! {
            ev = sat.next() => ev,
            _ = tokio::signal::ctrl_c() => break,
        };
        let Some(ev) = ev else {
            println!("connection closed: {}", pe.client().close_reason());
            break;
        };
        let ended = match ev {
            VoiceEvent::Start(req) => {
                println!(
                    "start: wake word {:?}, vad {}, settings {:?}",
                    req.wake_word, req.wants_vad, req.audio_settings
                );
                if take.is_some() {
                    sat.reject().await?;
                    println!("  busy - rejected");
                    continue;
                }
                sat.accept().await?;
                if let Some(c) = unlocked_color {
                    pe.led(c, 0.7).await?;
                }
                take = Some(Take::new());
                None
            }
            VoiceEvent::Audio(samples) => match take.as_mut() {
                Some(t) => t.push(&samples, &args).then_some("silence or --secs"),
                None => {
                    stray_audio += 1;
                    if stray_audio == 1 {
                        println!("(audio outside a run)");
                    }
                    None
                }
            },
            VoiceEvent::AudioEnd => take.is_some().then_some("device ended the audio stream"),
            VoiceEvent::Stop => {
                println!("device ended the run");
                take.is_some().then_some("device stopped")
            }
            VoiceEvent::AnnounceFinished { success } => {
                println!("announcement finished (success: {success})");
                None
            }
            VoiceEvent::Dropped(n) => {
                println!("WARNING: fell behind, {n} messages lost");
                None
            }
        };

        let Some(why) = ended else { continue };
        let t = take.take().expect("ended only while recording");
        let device_stopped = why == "device stopped";
        if !device_stopped {
            sat.stop_listening("").await?;
        }
        if unlocked_color.is_some() {
            pe.led_off().await?;
        }
        count += 1;
        t.report(why);
        if t.pcm.samples.is_empty() {
            println!("  nothing recorded");
            sat.finish().await?;
        } else {
            let file = args
                .out
                .join(format!("satellite-{}-{count}.wav", std::process::id()));
            std::fs::write(&file, t.pcm.to_wav())?;
            println!("  saved {}", file.display());
            if args.no_playback || device_stopped {
                sat.finish().await?;
            } else {
                let url = sat.reply_pcm(&t.pcm, "playback", false).await?;
                println!("  playing back from {url}");
            }
        }
        if args.once {
            // let the device fetch the reply before the process (and its server) exits
            if !args.no_playback {
                tokio::time::sleep(Duration::from_secs_f32(t.pcm.seconds() + 2.0)).await;
            }
            break;
        }
        println!("ready for the next one");
    }

    sat.unsubscribe().await?;
    if let Some(pe) = Arc::into_inner(pe) {
        pe.close().await;
    }
    Ok(())
}
