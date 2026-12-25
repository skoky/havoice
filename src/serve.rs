//! Tiny HTTP servers the device fetches audio from: [`serve_bytes`] / [`serve_file`] for one
//! file, [`ClipServer`] for a long-running program that hands the device many short clips.

use std::collections::HashMap;
use std::net::{IpAddr, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

/// The local IP this Mac uses to reach `device_ip`.
pub fn lan_ip_towards(device_ip: IpAddr) -> Result<IpAddr> {
    let s = UdpSocket::bind("0.0.0.0:0")?;
    s.connect((device_ip, 6053))?;
    Ok(s.local_addr()?.ip())
}

fn mime(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        Some("wav") => "audio/wav",
        Some("ogg") | Some("opus") => "audio/ogg",
        _ => "application/octet-stream",
    }
}

/// Serve `file` on an ephemeral port; returns the URL the device should fetch.
pub async fn serve_file(file: PathBuf, device_ip: IpAddr) -> Result<String> {
    let body = tokio::fs::read(&file)
        .await
        .with_context(|| format!("reading {}", file.display()))?;
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    serve_bytes(body, &name, device_ip).await
}

/// Serve in-memory `body` as `name` (the extension picks the Content-Type, which the
/// device uses to choose a decoder) on an ephemeral port; returns the URL.
pub async fn serve_bytes(body: Vec<u8>, name: &str, device_ip: IpAddr) -> Result<String> {
    let listener = TcpListener::bind("0.0.0.0:0").await?;
    let port = listener.local_addr()?.port();
    let ip = lan_ip_towards(device_ip)?;
    let ctype = mime(Path::new(name));
    let name = name.replace(' ', "%20");
    let body = std::sync::Arc::new(body);
    tokio::spawn(async move {
        while let Ok((mut sock, peer)) = listener.accept().await {
            let body = body.clone();
            tokio::spawn(async move {
                let mut req = [0u8; 2048];
                let _ = sock.read(&mut req).await;
                eprintln!("# {peer} fetched the file");
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(hdr.as_bytes()).await;
                let _ = sock.write_all(&body).await;
            });
        }
    });
    Ok(format!("http://{ip}:{port}/{name}"))
}

/// One HTTP server for many short clips - speech, beeps - for a program that runs for days and
/// talks through the device the whole time. [`serve_bytes`] opens a listener per file and keeps
/// it for the life of the process; this keeps one port and forgets each clip after its `ttl`.
///
/// ```no_run
/// # async fn demo(pe: &havoice::VoicePe, pcm: &havoice::Pcm) -> anyhow::Result<()> {
/// use std::time::Duration;
/// let clips = havoice::serve::ClipServer::start(pe.ip()).await?;
/// let url = clips.publish(pcm.to_flac()?, "flac", Duration::from_secs(60));
/// pe.play_url(&url, true).await?;
/// # Ok(()) }
/// ```
pub struct ClipServer {
    base: String,
    clips: Clips,
    next: AtomicU64,
    task: JoinHandle<()>,
}

type Clips = Arc<Mutex<HashMap<String, Clip>>>;

struct Clip {
    body: Arc<Vec<u8>>,
    ctype: &'static str,
    expires: Instant,
}

impl ClipServer {
    /// Listen on an ephemeral port of the interface that reaches `device_ip`'s network.
    pub async fn start(device_ip: IpAddr) -> Result<Self> {
        let listener = TcpListener::bind("0.0.0.0:0").await?;
        let port = listener.local_addr()?.port();
        let ip = lan_ip_towards(device_ip)?;
        let clips: Clips = Arc::default();
        let served = clips.clone();
        let task = tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                tokio::spawn(answer(sock, served.clone()));
            }
        });
        Ok(Self {
            base: format!("http://{ip}:{port}"),
            clips,
            next: AtomicU64::new(1),
            task,
        })
    }

    /// Offer `body` for `ttl` (long enough for the device to fetch it, which it does when it
    /// starts playing); `ext` (`flac`, `mp3`) picks the Content-Type. Returns its URL.
    pub fn publish(&self, body: Vec<u8>, ext: &str, ttl: Duration) -> String {
        let name = format!("{}.{ext}", self.next.fetch_add(1, Ordering::Relaxed));
        let now = Instant::now();
        let mut clips = self.clips.lock().unwrap();
        clips.retain(|_, c| c.expires > now);
        clips.insert(
            name.clone(),
            Clip {
                body: Arc::new(body),
                ctype: mime(Path::new(&name)),
                expires: now + ttl,
            },
        );
        format!("{}/{name}", self.base)
    }

    /// `http://ip:port` the device fetches from.
    pub fn base_url(&self) -> &str {
        &self.base
    }
}

impl Drop for ClipServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn answer(mut sock: TcpStream, clips: Clips) {
    let mut req = [0u8; 2048];
    let Ok(n) = sock.read(&mut req).await else {
        return;
    };
    // "GET /12.flac HTTP/1.1"
    let line = String::from_utf8_lossy(&req[..n]);
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let clip = {
        let clips = clips.lock().unwrap();
        clips
            .get(path.trim_start_matches('/'))
            .filter(|c| c.expires > Instant::now())
            .map(|c| (c.body.clone(), c.ctype))
    };
    let Some((body, ctype)) = clip else {
        let _ = sock
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await;
        return;
    };
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = sock.write_all(hdr.as_bytes()).await;
    if method != "HEAD" {
        let _ = sock.write_all(&body).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn get(url: &str) -> (String, Vec<u8>) {
        let rest = url.strip_prefix("http://").unwrap();
        let (host, path) = rest.split_once('/').unwrap();
        let mut sock = TcpStream::connect(host).await.unwrap();
        sock.write_all(format!("GET /{path} HTTP/1.1\r\nHost: {host}\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut out = Vec::new();
        sock.read_to_end(&mut out).await.unwrap();
        let split = out.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        (
            String::from_utf8_lossy(&out[..split]).into_owned(),
            out[split + 4..].to_vec(),
        )
    }

    #[tokio::test]
    async fn clips_are_served_until_they_expire() {
        let server = ClipServer::start("127.0.0.1".parse().unwrap())
            .await
            .unwrap();
        let a = server.publish(b"flac bytes".to_vec(), "flac", Duration::from_secs(60));
        let b = server.publish(b"mp3".to_vec(), "mp3", Duration::from_millis(1));
        assert_ne!(a, b);

        let (hdr, body) = get(&a).await;
        assert!(
            hdr.starts_with("HTTP/1.1 200") && hdr.contains("audio/flac"),
            "{hdr}"
        );
        assert_eq!(body, b"flac bytes");

        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(get(&b).await.0.starts_with("HTTP/1.1 404"));
        let base = server.base_url().to_string();
        assert!(
            get(&format!("{base}/nope.flac"))
                .await
                .0
                .starts_with("HTTP/1.1 404")
        );
    }
}
