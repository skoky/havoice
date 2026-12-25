//! Endless audio for the device: PCM produced here as it plays (a radio stream decoded on this
//! computer, a synthesizer) is encoded to FLAC on the fly and served over HTTP, and the device
//! plays it like an internet radio station. The firmware decodes only FLAC and MP3, so this is how
//! anything else - AAC radio, generated sound - reaches its speaker.
//!
//! ```no_run
//! # async fn demo(pe: &havoice::VoicePe) -> anyhow::Result<()> {
//! use havoice::live::LiveStream;
//!
//! let live = LiveStream::start(pe.ip(), 44_100, 2).await?;
//! pe.play_url(live.url(), false).await?;   // the device connects and keeps listening
//! loop {
//!     let pcm: Vec<i16> = next_interleaved_block();   // in real time, from your decoder
//!     live.push(&pcm);
//! }
//! # fn next_interleaved_block() -> Vec<i16> { vec![] }
//! # }
//! ```

use std::net::IpAddr;
use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use flacenc::source::{FrameBuf, MemSource, Source};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::broadcast;
use tokio::task::JoinHandle;

use crate::serve::lan_ip_towards;

/// Samples per channel in one FLAC frame (93 ms at 44.1 kHz).
pub const BLOCK_SIZE: usize = 4096;

/// FLAC encoder for a stream of unknown length: [`header`](Self::header) once, then
/// [`push`](Self::push) PCM as it comes and send the bytes it returns.
pub struct FlacStream {
    config: flacenc::error::Verified<flacenc::config::Encoder>,
    info: flacenc::component::StreamInfo,
    rate: u32,
    channels: usize,
    frame: usize,
    /// interleaved samples not yet making a whole block
    pending: Vec<i32>,
}

impl FlacStream {
    /// 16-bit PCM, `channels` (1 or 2) interleaved, at `rate` Hz.
    pub fn new(rate: u32, channels: usize) -> Result<Self> {
        ensure!(
            (1..=2).contains(&channels),
            "1 or 2 channels, not {channels}"
        );
        let mut config = flacenc::config::Encoder::default();
        config.block_size = BLOCK_SIZE;
        let config = config
            .into_verified()
            .map_err(|(_, e)| anyhow!("flac config: {e:?}"))?;
        let info = flacenc::component::StreamInfo::new(rate as usize, channels, 16)
            .map_err(|e| anyhow!("flac stream info: {e:?}"))?;
        Ok(Self {
            config,
            info,
            rate,
            channels,
            frame: 0,
            pending: Vec::new(),
        })
    }

    /// `fLaC` and the STREAMINFO block, length and checksum unknown. Written by hand because a
    /// stream with no frames yet would carry placeholder block sizes, and a decoder sizes its
    /// buffers from them.
    pub fn header(&self) -> Vec<u8> {
        let mut h = b"fLaC".to_vec();
        h.extend([0x80, 0, 0, 34]); // last metadata block, STREAMINFO, 34 bytes
        h.extend((BLOCK_SIZE as u16).to_be_bytes()); // min block size
        h.extend((BLOCK_SIZE as u16).to_be_bytes()); // max block size
        h.extend([0; 6]); // min / max frame size: unknown
        // sample rate (20 bits), channels - 1 (3), bits per sample - 1 (5), total samples (36) = 0
        let packed: u64 =
            (u64::from(self.rate) << 44) | ((self.channels as u64 - 1) << 41) | (15 << 36);
        h.extend(packed.to_be_bytes());
        h.extend([0; 16]); // MD5: not computed
        h
    }

    /// Add interleaved samples; returns the FLAC frames completed by them (maybe none).
    pub fn push(&mut self, interleaved: &[i16]) -> Result<Vec<u8>> {
        self.pending
            .extend(interleaved.iter().map(|&s| i32::from(s)));
        let block = BLOCK_SIZE * self.channels;
        let mut out = Vec::new();
        while self.pending.len() >= block {
            let rest = self.pending.split_off(block);
            let samples = std::mem::replace(&mut self.pending, rest);
            let mut src = MemSource::from_samples(&samples, self.channels, 16, self.rate as usize);
            let mut fb = FrameBuf::with_size(self.channels, BLOCK_SIZE)
                .map_err(|e| anyhow!("flac frame buffer: {e:?}"))?;
            src.read_samples(BLOCK_SIZE, &mut fb)
                .map_err(|e| anyhow!("flac read: {e:?}"))?;
            let frame = flacenc::encode_fixed_size_frame(&self.config, &fb, self.frame, &self.info)
                .map_err(|e| anyhow!("flac encode: {e:?}"))?;
            self.frame += 1;
            let mut sink = flacenc::bitsink::ByteSink::new();
            frame
                .write(&mut sink)
                .map_err(|e| anyhow!("flac write: {e:?}"))?;
            out.extend_from_slice(sink.as_slice());
        }
        Ok(out)
    }
}

/// An endless FLAC stream served over HTTP from this computer. Every client that connects gets
/// the stream from that moment on, encoded for it; PCM pushed while nobody listens is dropped.
pub struct LiveStream {
    url: String,
    pcm: broadcast::Sender<Arc<Vec<i16>>>,
    task: JoinHandle<()>,
}

impl LiveStream {
    /// Listen on an ephemeral port of the interface that reaches `device_ip`, for 16-bit PCM of
    /// `channels` (1 or 2) at `rate` Hz.
    pub async fn start(device_ip: IpAddr, rate: u32, channels: usize) -> Result<Self> {
        FlacStream::new(rate, channels)?; // fail here, not in a client task
        let listener = TcpListener::bind("0.0.0.0:0").await?;
        let port = listener.local_addr()?.port();
        let ip = lan_ip_towards(device_ip)?;
        // ~12 s of 100 ms pushes: a client that falls further behind skips ahead
        let (pcm, _) = broadcast::channel(128);
        let feed = pcm.clone();
        let task = tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                tokio::spawn(serve_client(sock, feed.subscribe(), rate, channels));
            }
        });
        Ok(Self {
            url: format!("http://{ip}:{port}/live.flac"),
            pcm,
            task,
        })
    }

    /// The URL to hand the device ([`crate::VoicePe::play_url`]).
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Queue interleaved samples for every connected client. Push in real time: the device
    /// buffers only a little, and audio pushed faster than it plays is lost.
    pub fn push(&self, interleaved: &[i16]) {
        let _ = self.pcm.send(Arc::new(interleaved.to_vec()));
    }

    /// How many clients are listening now.
    pub fn listeners(&self) -> usize {
        self.pcm.receiver_count()
    }
}

impl Drop for LiveStream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve_client(
    mut sock: TcpStream,
    mut pcm: broadcast::Receiver<Arc<Vec<i16>>>,
    rate: u32,
    channels: usize,
) {
    let mut req = [0u8; 2048];
    if sock.read(&mut req).await.is_err() {
        return;
    }
    let Ok(mut enc) = FlacStream::new(rate, channels) else {
        return;
    };
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/flac\r\nCache-Control: no-cache\r\n\
               Connection: close\r\n\r\n";
    if sock.write_all(hdr.as_bytes()).await.is_err() || sock.write_all(&enc.header()).await.is_err()
    {
        return;
    }
    loop {
        let block = match pcm.recv().await {
            Ok(b) => b,
            Err(broadcast::error::RecvError::Lagged(_)) => continue,
            Err(broadcast::error::RecvError::Closed) => return,
        };
        let Ok(bytes) = enc.push(&block) else { return };
        if !bytes.is_empty() && sock.write_all(&bytes).await.is_err() {
            return; // the device stopped or switched to something else
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::sine;

    #[test]
    fn header_is_a_valid_streaminfo() {
        let h = FlacStream::new(44_100, 2).unwrap().header();
        assert_eq!(h.len(), 4 + 4 + 34);
        assert_eq!(&h[..4], b"fLaC");
        assert_eq!(h[4], 0x80);
        assert_eq!(u16::from_be_bytes([h[8], h[9]]), BLOCK_SIZE as u16);
        // the packed sample rate / channels / bits
        let packed = u64::from_be_bytes(h[18..26].try_into().unwrap());
        assert_eq!(packed >> 44, 44_100);
        assert_eq!((packed >> 41) & 0x7, 1); // 2 channels
        assert_eq!((packed >> 36) & 0x1f, 15); // 16 bits
        assert_eq!(packed & 0xf_ffff_ffff, 0); // length unknown
    }

    #[test]
    fn frames_come_out_per_whole_block_and_carry_the_sync_code() {
        let mut enc = FlacStream::new(44_100, 2).unwrap();
        let tone: Vec<i16> = (0..BLOCK_SIZE * 3 / 2)
            .flat_map(|i| {
                let s = (sine(440.0, i as f32 / 44_100.0) * 8000.0) as i16;
                [s, s]
            })
            .collect();
        let first = enc.push(&tone).unwrap();
        assert!(!first.is_empty(), "one whole block in 1.5");
        assert_eq!(&first[..2], &[0xff, 0xf8], "frame sync, fixed block size");
        let second = enc.push(&tone[..BLOCK_SIZE]).unwrap(); // completes the 2nd block
        assert_eq!(&second[..2], &[0xff, 0xf8]);
        assert!(enc.push(&[0, 0]).unwrap().is_empty());
    }
}

#[cfg(test)]
mod decode_check {
    use super::*;

    /// Writes a 3 s stream to `$HAVOICE_LIVE_DUMP` for checking with a real decoder
    /// (`flac -t`, `ffprobe`): `HAVOICE_LIVE_DUMP=/tmp/x.flac cargo test --lib dump_live`.
    #[test]
    fn dump_live_stream() {
        let Ok(path) = std::env::var("HAVOICE_LIVE_DUMP") else {
            return;
        };
        let mut enc = FlacStream::new(44_100, 2).unwrap();
        let mut out = enc.header();
        for i in 0..44_100 * 3 / 1000 {
            let block: Vec<i16> = (0..1000)
                .flat_map(|j| {
                    let t = (i * 1000 + j) as f32 / 44_100.0;
                    let s = (crate::audio::sine(440.0, t) * 8000.0) as i16;
                    [s, -s]
                })
                .collect();
            out.extend(enc.push(&block).unwrap());
        }
        std::fs::write(path, out).unwrap();
    }
}
