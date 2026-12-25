# bitchboy-linux

Linux-native, Rust VJ app built around the Bitchboy MIDI controller: a
focused subset of Resolume (clip grid, layers, effects, Advanced Output).

## Layout

- `crates/dxv`: DXV frame decompressor, a port of FFmpeg's `dxv.c` (LGPL-2.1-or-later; keep it a separate crate).
- `crates/media`: QuickTime demuxer, HAP decoder, native DXV source, ffmpeg fallback decoder, looping clip player (no GPU).
- `crates/render`: wgpu renderer that uploads frames (HAP stays BC-compressed) and draws them into any texture view.
- `crates/render` also has the layer compositor (blend modes, opacity, master) and the output blitter.
- `app`: the `bitchboy` binary. With no command it opens the egui interface (`ui.rs`, grid state in `deck.rs`); also `play`, `probe`, `bench`, `displays`.

## GitHub workflow

- Work on a `claude/<topic>` branch. Never commit or push to `main`, never force-push a pushed branch.
- Never merge pull requests, and never delete branches or tags. Callum tests and merges.
- Follow the ship-for-testing skill: open a draft PR straight away, fill in the PR template, link every file the test steps mention, wait for the ✅ test build, then hand off with PR link, Actions link, download links and numbered test steps.
- Keep PRs mergeable: merge (not rebase) the latest `main` into the branch before handing off.
- Releases are Callum's (Actions → Build and release → Run workflow). Don't create tags or releases.

## Rust fast loop

- In agent sessions use `cargo check` and `cargo test` only. Never build with `--release`.
- Before pushing: `cargo fmt --all --check` and `cargo clippy --all-targets -- -D warnings`.
- Decode and GPU tests need `ffmpeg` and a Vulkan driver (Mesa's `mesa-vulkan-drivers` gives a software one). They skip themselves when either is missing.
