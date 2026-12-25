//! Command-line tools that need no window: probe and bench.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use bitchboy_media::{collect_clips, open_clip, probe_clip};

pub fn probe(paths: &[PathBuf]) -> Result<()> {
    let clips = collect_clips(paths)?;
    if clips.is_empty() {
        println!("No video files found.");
        return Ok(());
    }
    let mut native = 0;
    for path in &clips {
        match probe_clip(path) {
            Ok(i) => {
                if i.gpu_native {
                    native += 1;
                }
                println!(
                    "{}\n    {} ({}), {}x{}, {:.2} fps, {} frames, {:.1} s, {}",
                    path.display(),
                    i.codec,
                    i.fourcc,
                    i.width,
                    i.height,
                    i.fps,
                    i.frame_count,
                    i.duration_secs(),
                    if i.gpu_native {
                        "plays on the GPU directly"
                    } else {
                        "decoded by ffmpeg on the CPU"
                    },
                );
            }
            Err(e) => println!("{}\n    cannot read: {e:#}", path.display()),
        }
    }
    println!(
        "\n{} clips, {} HAP or DXV (GPU direct), {} through ffmpeg.",
        clips.len(),
        native,
        clips.len() - native
    );
    Ok(())
}

pub fn bench(paths: &[PathBuf], frames: Option<usize>, cpu_expand: bool) -> Result<()> {
    for path in collect_clips(paths)? {
        let mut src = open_clip(&path)?;
        let info = src.info().clone();
        let n = frames.unwrap_or(info.frame_count).max(1);
        let started = Instant::now();
        let mut bytes = 0usize;
        let mut worst = 0f64;
        for i in 0..n {
            let t = Instant::now();
            let frame = src.decode(i % src.info().frame_count.max(1))?;
            if cpu_expand {
                for p in &frame.planes {
                    if let Some(x) = p.to_bgra8() {
                        bytes += x.data.len();
                    }
                }
            }
            bytes += frame.byte_size();
            worst = worst.max(t.elapsed().as_secs_f64());
        }
        let secs = started.elapsed().as_secs_f64();
        let fps = n as f64 / secs;
        println!(
            "{}\n    {} {}x{} @ {:.2} fps: decoded {} frames at {:.0} fps ({:.1}x real time), worst frame {:.1} ms, {:.0} MB/s to upload",
            path.display(),
            info.codec,
            info.width,
            info.height,
            info.fps,
            n,
            fps,
            fps / info.fps,
            worst * 1000.0,
            bytes as f64 / secs / 1e6,
        );
    }
    Ok(())
}
