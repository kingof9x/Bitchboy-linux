# bitchboy-linux

A Linux-native VJ app, written in Rust, built around the **Bitchboy** MIDI
controller. The aim is a focused subset of Resolume: the clip grid, layers,
effects and Advanced Output that the Bitchboy template uses, without the rest.

**Status: milestone 1, the playback engine.** It plays clips fullscreen at the
display's refresh rate. The controller, layers and effects come next.

## What plays

| Codec | How | Notes |
|---|---|---|
| HAP, HAP Alpha, HAP Q, HAP Q Alpha, HAP R, HAP HDR | Native: frames go to the GPU still compressed | Best choice. A 1080p frame decodes in about 1 ms. |
| DXV (Resolume) | Through `ffmpeg`, decoded on the CPU | Works, uses more CPU. Native DXV is planned. |
| Anything else ffmpeg reads (ProRes, H.264, …) | Through `ffmpeg` | Fine for testing. Convert to HAP for shows. |

## Install

Download `bitchboy-linux-x86_64.tar.gz` from a release or a pull request's
test build, then:

```sh
tar xzf bitchboy-linux-x86_64.tar.gz
cd bitchboy
./bitchboy --help
```

You need a Vulkan GPU driver (any current Mesa or NVIDIA driver) and, for
non-HAP clips, `ffmpeg`:

```sh
sudo apt install ffmpeg        # Debian, Ubuntu, Mint
sudo dnf install ffmpeg        # Fedora (RPM Fusion)
sudo pacman -S ffmpeg          # Arch
```

## Use

```sh
./bitchboy probe ~/Videos/VJ          # codec, size, fps of every clip
./bitchboy play ~/Videos/VJ           # play every clip in a folder, fullscreen
./bitchboy play clip.mov --windowed   # in a window
./bitchboy displays                   # list displays
./bitchboy play ~/Videos/VJ --display 1
./bitchboy bench ~/Videos/VJ          # decode speed without a window
```

Keys while playing: **Esc** or **Q** quit, **Space** pause, **←/→** previous
or next clip, **F** toggle fullscreen.

Every couple of seconds the terminal shows the display rate, the video frames
shown and dropped, and decode and upload times.

## Converting to HAP

Until the built-in converter lands, ffmpeg makes HAP Q, which looks closest to
the original:

```sh
ffmpeg -i input.mp4 -c:v hap -format hap_q -chunks 4 -an output.mov
```

Use `-format hap` for smaller files at lower quality, or `-format hap_alpha`
for clips with transparency. Width and height must be multiples of 4.

## Building

```sh
cargo build
cargo test     # decode and GPU tests need ffmpeg and a Vulkan driver
```
