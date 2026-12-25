//! A looping clip player: a decode thread running ahead of a clock.
//!
//! The decode thread produces frames tagged with an ever-increasing
//! sequence number (frame index plus loops). The render side asks for the
//! frame that should be on screen now; anything older is dropped. For
//! random-access sources (HAP) the decoder also jumps straight to the
//! current target when it falls behind, so a slow frame never snowballs.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::Result;

use crate::frame::Frame;
use crate::source::{ClipInfo, VideoSource};

/// Frames decoded ahead of the clock.
const QUEUE_DEPTH: usize = 4;

/// A frame plus how it was made.
#[derive(Debug)]
pub struct Decoded {
    /// Sequence number: frame index plus loops times frame count.
    pub seq: u64,
    pub frame: Frame,
    /// Time spent reading and decompressing, in milliseconds.
    pub decode_ms: f32,
}

/// Running totals, reset by the caller whenever it likes.
#[derive(Debug, Default, Clone)]
pub struct PlayerStats {
    pub shown: u64,
    pub dropped: u64,
    pub decoded: u64,
    pub decode_ms_total: f64,
    pub decode_ms_max: f32,
}

impl PlayerStats {
    pub fn decode_ms_avg(&self) -> f64 {
        if self.decoded == 0 {
            0.0
        } else {
            self.decode_ms_total / self.decoded as f64
        }
    }
}

pub struct ClipPlayer {
    info: ClipInfo,
    rx: Receiver<Result<Decoded, String>>,
    target: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    pending: Option<Decoded>,
    base_secs: f64,
    running_since: Option<Instant>,
    pub stats: PlayerStats,
    /// Last decode error, if the decoder gave up.
    pub error: Option<String>,
}

impl ClipPlayer {
    /// Start decoding `source` and the clock at time zero.
    pub fn start(source: Box<dyn VideoSource>) -> Self {
        let info = source.info().clone();
        let (tx, rx) = sync_channel(QUEUE_DEPTH);
        let target = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (target, stop) = (target.clone(), stop.clone());
            std::thread::Builder::new()
                .name("decode".into())
                .spawn(move || decode_loop(source, tx, target, stop))
                .expect("spawn decode thread")
        };
        Self {
            info,
            rx,
            target,
            stop,
            thread: Some(thread),
            pending: None,
            base_secs: 0.0,
            running_since: Some(Instant::now()),
            stats: PlayerStats::default(),
            error: None,
        }
    }

    pub fn info(&self) -> &ClipInfo {
        &self.info
    }

    pub fn elapsed_secs(&self) -> f64 {
        self.base_secs
            + self
                .running_since
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0)
    }

    pub fn is_paused(&self) -> bool {
        self.running_since.is_none()
    }

    pub fn set_paused(&mut self, paused: bool) {
        match (paused, self.running_since) {
            (true, Some(t)) => {
                self.base_secs += t.elapsed().as_secs_f64();
                self.running_since = None;
            }
            (false, None) => self.running_since = Some(Instant::now()),
            _ => {}
        }
    }

    /// Sequence number that should be on screen now.
    pub fn target_seq(&self) -> u64 {
        (self.elapsed_secs() * self.info.fps).floor() as u64
    }

    /// The newest decoded frame that is due, if a new one is ready.
    /// Older due frames are dropped and counted.
    pub fn poll(&mut self) -> Option<Decoded> {
        let target = self.target_seq();
        self.target.store(target, Ordering::Relaxed);
        let mut show: Option<Decoded> = None;
        loop {
            let next = match self.pending.take() {
                Some(d) => d,
                None => match self.rx.try_recv() {
                    Ok(Ok(d)) => {
                        self.stats.decoded += 1;
                        self.stats.decode_ms_total += d.decode_ms as f64;
                        self.stats.decode_ms_max = self.stats.decode_ms_max.max(d.decode_ms);
                        d
                    }
                    Ok(Err(e)) => {
                        self.error = Some(e);
                        break;
                    }
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                },
            };
            if next.seq > target {
                self.pending = Some(next);
                break;
            }
            if show.replace(next).is_some() {
                self.stats.dropped += 1;
            }
        }
        if show.is_some() {
            self.stats.shown += 1;
        }
        show
    }
}

impl Drop for ClipPlayer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Drain so a decoder blocked on a full queue wakes up and sees `stop`.
        while self.rx.try_recv().is_ok() {}
        if let Some(t) = self.thread.take() {
            // Dropping `rx` (with self) also unblocks it; join best-effort.
            drop(std::mem::replace(&mut self.rx, sync_channel(1).1));
            let _ = t.join();
        }
    }
}

fn decode_loop(
    mut source: Box<dyn VideoSource>,
    tx: SyncSender<Result<Decoded, String>>,
    target: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
) {
    let mut seq = 0u64;
    let mut failures = 0;
    while !stop.load(Ordering::Relaxed) {
        let t = target.load(Ordering::Relaxed);
        if source.random_access() && seq < t {
            seq = t;
        }
        let count = source.info().frame_count.max(1) as u64;
        let index = (seq % count) as usize;
        let started = Instant::now();
        match source.decode(index) {
            Ok(frame) => {
                failures = 0;
                // A streamed source may discover the clip is shorter than
                // promised and wrap early; keep seq in step with it.
                let count = source.info().frame_count.max(1) as u64;
                if frame.index as u64 != seq % count {
                    seq = (seq / count + 1) * count + frame.index as u64;
                }
                let d = Decoded {
                    seq,
                    frame,
                    decode_ms: started.elapsed().as_secs_f32() * 1000.0,
                };
                if tx.send(Ok(d)).is_err() {
                    return;
                }
            }
            Err(e) => {
                failures += 1;
                log::warn!("decode failed at frame {index}: {e:#}");
                if failures >= 10 {
                    let _ = tx.send(Err(format!("{e:#}")));
                    return;
                }
            }
        }
        seq += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{TexFormat, TexturePlane};
    use std::path::PathBuf;

    struct Counter {
        info: ClipInfo,
    }

    impl VideoSource for Counter {
        fn info(&self) -> &ClipInfo {
            &self.info
        }
        fn decode(&mut self, index: usize) -> Result<Frame> {
            let p = TexturePlane {
                padded: None,
                format: TexFormat::Rgba8,
                width: 1,
                height: 1,
                data: vec![index as u8; 4],
            };
            Ok(Frame::from_planes(index, 1, 1, vec![p]))
        }
        fn random_access(&self) -> bool {
            true
        }
    }

    fn counter(fps: f64, frames: usize) -> Box<dyn VideoSource> {
        Box::new(Counter {
            info: ClipInfo {
                path: PathBuf::from("test"),
                codec: "test".into(),
                fourcc: String::new(),
                width: 1,
                height: 1,
                fps,
                frame_count: frames,
                gpu_native: false,
            },
        })
    }

    #[test]
    fn plays_and_loops() {
        let mut p = ClipPlayer::start(counter(200.0, 5));
        let mut seen = Vec::new();
        let t0 = Instant::now();
        while t0.elapsed().as_millis() < 300 {
            if let Some(d) = p.poll() {
                assert_eq!(d.frame.index as u64, d.seq % 5);
                seen.push(d.seq);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(
            seen.windows(2).all(|w| w[0] < w[1]),
            "sequence goes forward"
        );
        assert!(*seen.last().unwrap() > 5, "looped past the end");
    }

    #[test]
    fn pause_freezes_clock() {
        let mut p = ClipPlayer::start(counter(30.0, 10));
        p.set_paused(true);
        let a = p.elapsed_secs();
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(a, p.elapsed_secs());
        p.set_paused(false);
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(p.elapsed_secs() > a);
    }
}
