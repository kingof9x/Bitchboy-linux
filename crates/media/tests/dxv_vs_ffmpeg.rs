//! Decode DXV clips natively and compare every frame with ffmpeg's own DXV
//! decoder. Skipped when ffmpeg is not installed.
//!
//! The clips in `tests/data` are DXT1, made with ffmpeg 7+ (`-c:v dxv`),
//! the only DXV flavour ffmpeg can write. For the other flavours, point
//! `DXV_SAMPLES` at a folder of Resolume-made clips, such as FFmpeg's test
//! samples (`dxv3-nqna.mov`, `dxv3-nqwa.mov`, `dxv3-hqna.mov`,
//! `dxv3-hqwa.mov` from <https://fate-suite.ffmpeg.org/dxv/>). Every `.mov`
//! there is checked.

use std::path::{Path, PathBuf};
use std::process::Command;

use bitchboy_media::{ColorMode, Frame, open_clip, probe_clip};

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

/// All frames from ffmpeg in `pix_fmt`, one Vec per frame.
fn ffmpeg_frames(path: &Path, pix_fmt: &str, frame_bytes: usize) -> Vec<Vec<u8>> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
        .output()
        .unwrap();
    assert!(out.status.success(), "ffmpeg could not decode {path:?}");
    out.stdout.chunks(frame_bytes).map(<[u8]>::to_vec).collect()
}

/// Expand plane `i` on the CPU and return channel `ch` (0 R, 1 G, 2 B,
/// 3 A) cropped to `w` x `h`.
fn channel(frame: &Frame, i: usize, ch: usize, w: usize, h: usize) -> Vec<u8> {
    let p = frame.planes[i].to_bgra8().unwrap();
    let byte = [2, 1, 0, 3][ch];
    let sw = p.stored_size().0 as usize;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(p.data[(y * sw + x) * 4 + byte]);
        }
    }
    out
}

fn worst(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len(), "plane sizes differ");
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap()
}

/// Compare every frame of `path`; returns the colour mode it decoded as.
fn compare_clip(path: &Path) -> ColorMode {
    let info = probe_clip(path).unwrap();
    assert!(info.gpu_native, "{path:?} should decode natively");
    let mut src = open_clip(path).unwrap();
    let (w, h) = (info.width as usize, info.height as usize);
    let first = src.decode(0).unwrap();
    let mode = first.color;
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let (pix_fmt, size) = match mode {
        ColorMode::Rgba | ColorMode::Premultiplied => ("rgba", w * h * 4),
        ColorMode::YCoCgPlanar => ("yuv420p", w * h + 2 * cw * ch),
        ColorMode::YCoCgPlanarAlpha => ("yuva420p", 2 * w * h + 2 * cw * ch),
        m => panic!("unexpected colour mode {m:?}"),
    };
    let reference = ffmpeg_frames(path, pix_fmt, size);
    assert_eq!(reference.len(), info.frame_count, "frame count");

    for (i, want) in reference.iter().enumerate() {
        let f = src.decode(i).unwrap();
        assert_eq!(f.color, mode);
        let diff = match mode {
            ColorMode::Rgba => (0..3)
                .map(|c| {
                    let want_c: Vec<u8> = want.chunks(4).map(|px| px[c]).collect();
                    worst(&channel(&f, 0, c, w, h), &want_c)
                })
                .max()
                .unwrap(),
            ColorMode::Premultiplied => {
                // ffmpeg un-premultiplies; multiply back before comparing.
                let a = channel(&f, 0, 3, w, h);
                let want_a: Vec<u8> = want.chunks(4).map(|px| px[3]).collect();
                let mut d = worst(&a, &want_a);
                for c in 0..3 {
                    let got = channel(&f, 0, c, w, h);
                    let want_c: Vec<u8> = want
                        .chunks(4)
                        .map(|px| ((px[c] as u32 * px[3] as u32 + 127) / 255) as u8)
                        .collect();
                    d = d.max(worst(&got, &want_c));
                }
                d
            }
            ColorMode::YCoCgPlanar | ColorMode::YCoCgPlanarAlpha => {
                // ffmpeg's planes: Y, U = Cg, V = Co, then A.
                let (y, rest) = want.split_at(w * h);
                let (cg, rest) = rest.split_at(cw * ch);
                let (co, a) = rest.split_at(cw * ch);
                let mut d = worst(&channel(&f, 0, 0, w, h), y);
                if mode == ColorMode::YCoCgPlanarAlpha {
                    d = d.max(worst(&channel(&f, 0, 1, w, h), a));
                }
                // Our chroma plane may stop short when FFmpeg rounds the
                // block count down; compare what both have.
                let pw = f.planes[1].width as usize;
                let ph = f.planes[1].height as usize;
                let crop = |p: &[u8]| -> Vec<u8> {
                    (0..ph)
                        .flat_map(|r| p[r * cw..r * cw + pw].to_vec())
                        .collect()
                };
                d = d.max(worst(&channel(&f, 1, 0, pw, ph), &crop(co)));
                d.max(worst(&channel(&f, 1, 1, pw, ph), &crop(cg)))
            }
            _ => unreachable!(),
        };
        assert!(
            diff <= 3,
            "{}: frame {i} differs from ffmpeg by up to {diff}",
            path.display()
        );
    }
    mode
}

#[test]
fn dxt1_matches_ffmpeg() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not installed; skipping");
        return;
    }
    for name in ["dxv-dxt1-200x116.mov", "dxv-dxt1-70x38.mov"] {
        assert_eq!(compare_clip(&data(name)), ColorMode::Rgba);
    }
}

#[test]
fn dxv_samples_match_ffmpeg() {
    let Some(dir) = std::env::var_os("DXV_SAMPLES") else {
        eprintln!("DXV_SAMPLES not set; skipping Resolume-made DXV clips");
        return;
    };
    assert!(have_ffmpeg(), "DXV_SAMPLES needs ffmpeg");
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("mov")) {
            eprintln!("checking {}", p.display());
            let mode = compare_clip(&p);
            eprintln!("{}: {mode:?} matches ffmpeg", p.display());
            n += 1;
        }
    }
    assert!(n > 0, "no .mov files in DXV_SAMPLES");
}
