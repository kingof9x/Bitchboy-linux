//! Decode HAP clips made by ffmpeg and compare the first frame against
//! ffmpeg's own HAP decoder. Skipped when ffmpeg is not installed.

use std::path::{Path, PathBuf};
use std::process::Command;

use bitchboy_media::{ColorMode, open_clip};

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn make_clip(dir: &Path, format: &str, extra: &[&str]) -> PathBuf {
    let out = dir.join(format!("{format}.mov"));
    let ok = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=200x116:rate=30:duration=0.2",
        ])
        .args(["-c:v", "hap", "-format", format])
        .args(extra)
        .arg(&out)
        .status()
        .unwrap()
        .success();
    assert!(ok, "ffmpeg could not make a {format} clip");
    out
}

fn ffmpeg_rgba(path: &Path) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .output()
        .unwrap();
    assert!(out.status.success());
    out.stdout
}

/// CPU version of the shader: expand BC, convert YCoCg, crop padding.
fn ours_rgba(path: &Path) -> (Vec<u8>, ColorMode) {
    let mut src = open_clip(path).unwrap();
    let frame = src.decode(0).unwrap();
    let plane = frame.planes[0].to_bgra8().unwrap();
    let (w, h) = (frame.width as usize, frame.height as usize);
    let sw = plane.stored_size().0 as usize;
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let p = &plane.data[(y * sw + x) * 4..][..4];
            let (r, g, b, a) = (
                p[2] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[0] as f32 / 255.0,
                p[3] as f32 / 255.0,
            );
            let rgba = match frame.color {
                ColorMode::YCoCg => {
                    let scale = b * (255.0 / 8.0) + 1.0;
                    let co = (r - 0.501_960_8) / scale;
                    let cg = (g - 0.501_960_8) / scale;
                    [a + co - cg, a + cg, a - co - cg, 1.0]
                }
                _ => [r, g, b, a],
            };
            out.extend(rgba.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
        }
    }
    (out, frame.color)
}

fn compare(name: &str, format: &str, extra: &[&str], want_mode: ColorMode) {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not installed; skipping {format}");
        return;
    }
    let dir = std::env::temp_dir().join(format!("bitchboy-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let clip = make_clip(&dir, format, extra);
    let reference = ffmpeg_rgba(&clip);
    let (ours, mode) = ours_rgba(&clip);
    assert_eq!(mode, want_mode);
    assert_eq!(ours.len(), reference.len(), "frame size differs");
    let worst = ours
        .iter()
        .zip(&reference)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(
        worst <= 3,
        "{format}: max channel difference {worst} vs ffmpeg"
    );
}

#[test]
fn hap_matches_ffmpeg() {
    compare("hap_matches", "hap", &[], ColorMode::Rgba);
}

#[test]
fn hap_chunked_matches_ffmpeg() {
    compare(
        "hap_chunked_matches",
        "hap",
        &["-chunks", "4"],
        ColorMode::Rgba,
    );
}

#[test]
fn hap_uncompressed_matches_ffmpeg() {
    compare(
        "hap_uncompressed_matches",
        "hap",
        &["-compressor", "none"],
        ColorMode::Rgba,
    );
}

#[test]
fn hap_alpha_matches_ffmpeg() {
    compare("hap_alpha_matches", "hap_alpha", &[], ColorMode::Rgba);
}

#[test]
fn hap_q_matches_ffmpeg() {
    compare(
        "hap_q_matches",
        "hap_q",
        &["-chunks", "3"],
        ColorMode::YCoCg,
    );
}
