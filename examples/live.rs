//! Stream endless generated music to the device as live FLAC, the way a radio station that the
//! firmware can't decode itself (AAC) is relayed through this computer.
//!
//!     cargo run --example live                    # 60 s, 44.1 kHz stereo
//!     cargo run --example live -- --secs 300 --rate 48000
//!
//! Prints the media player's state as the device reports it; it should stay `playing`.

use std::time::{Duration, Instant};

use clap::Parser;
use havoice::audio::{envelope, midi, sine};
use havoice::live::LiveStream;
use havoice::{Event, MediaPlayerCommand, VoicePe};

#[derive(Parser)]
struct Args {
    /// How long to stream, seconds.
    #[arg(long, default_value_t = 60)]
    secs: u64,
    /// Sample rate.
    #[arg(long, default_value_t = 44_100)]
    rate: u32,
}

/// A slow arpeggio, left and right a little apart, so a gap or a stutter is easy to hear.
fn music(rate: u32, start: u64, len: usize) -> Vec<i16> {
    const NOTES: [u8; 8] = [57, 60, 64, 69, 72, 69, 64, 60];
    let note_len = rate as u64 / 4; // 250 ms
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len as u64 {
        let n = start + i;
        let note = NOTES[((n / note_len) % NOTES.len() as u64) as usize];
        let t = (n % note_len) as f32 / rate as f32;
        let env = envelope(t, 0.25, 0.01, 0.2);
        let left = 0.3 * sine(midi(note), t) * env;
        let right = 0.3 * sine(midi(note) * 1.5, t) * env;
        out.push((left * i16::MAX as f32) as i16);
        out.push((right * i16::MAX as f32) as i16);
    }
    out
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let pe = VoicePe::from_env().await?;
    let live = LiveStream::start(pe.ip(), args.rate, 2).await?;
    println!("streaming {} for {} s", live.url(), args.secs);
    pe.play_url(live.url(), false).await?;

    let mut events = pe.events().await?;
    tokio::spawn(async move {
        let mut last = String::new();
        while let Some(ev) = events.next().await {
            if let Event::Media { state, .. } = ev
                && state != last
            {
                println!("  media player: {state}");
                last = state;
            }
        }
    });

    // 100 ms of audio every 100 ms, against the clock so it doesn't drift
    let step = args.rate as usize / 10;
    let started = Instant::now();
    let mut sample = 0u64;
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    let mut reported = false;
    while started.elapsed() < Duration::from_secs(args.secs) {
        tick.tick().await;
        // a little ahead from the start, so the device's buffer fills
        let due = (started.elapsed().as_secs_f64() + 1.0) * args.rate as f64;
        while (sample as f64) < due {
            live.push(&music(args.rate, sample, step));
            sample += step as u64;
        }
        if !reported && live.listeners() > 0 {
            println!(
                "  device connected after {} ms",
                started.elapsed().as_millis()
            );
            reported = true;
        }
    }
    pe.media(MediaPlayerCommand::Stop).await?;
    println!(
        "done, {:.1} s of audio sent",
        sample as f64 / args.rate as f64
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    pe.close().await;
    Ok(())
}
