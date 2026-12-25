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
| DXV 3 (Resolume), normal and high quality, with or without alpha | Native: frames go to the GPU still compressed | About 2 ms per 1080p frame. |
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
clips that are neither HAP nor DXV, `ffmpeg`:

```sh
sudo apt install ffmpeg        # Debian, Ubuntu, Mint
sudo dnf install ffmpeg        # Fedora (RPM Fusion)
sudo pacman -S ffmpeg          # Arch
```

## Use

### The interface

```sh
./bitchboy ~/Videos/VJ                # open the interface with this clip folder
./bitchboy                            # open it with the last folder and grid
```

Two windows open:

- **Control window.** The library of clips on the left, a clip grid of 4
  layers by 8 columns in the middle, and the output preview on the right.
  Drag clips from the library onto slots (or press **Fill empty slots**),
  click a slot to play it on its layer, and click a **Column** button (or press
  **1** to **8**) to play that column on every layer. Each layer has opacity,
  a blend mode (Normal, Add, Multiply, Screen), **B** for bypass and **Stop**.
  Layer 1 is at the bottom of the stack. **Esc** stops everything. Right-click
  a slot to remove its clip, drag a slot to move it.
- **Output window.** The composition. Pick a display under **Show on** to make
  it fullscreen there, or press **F** in it; **Esc** puts it back in a window.

The grid, layer settings and clip folder are saved in
`~/.config/bitchboy/deck.json`.

### Single-clip player and tools

```sh
./bitchboy probe ~/Videos/VJ          # codec, size, fps of every clip
./bitchboy play ~/Videos/VJ           # play every clip in a folder, fullscreen
./bitchboy play clip.mov --windowed   # in a window
./bitchboy displays                   # list displays
./bitchboy play ~/Videos/VJ --display 1
./bitchboy bench ~/Videos/VJ          # decode speed without a window
```

If a DXV clip looks wrong, `BITCHBOY_DXV=ffmpeg ./bitchboy play …` plays
DXV through ffmpeg instead, as before native DXV existed.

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

The DXV decoder in `crates/dxv` is a port of FFmpeg's and is licensed
LGPL-2.1-or-later, like FFmpeg. Set `DXV_SAMPLES` to a folder of
Resolume-made DXV clips to check them against ffmpeg in `cargo test`.
