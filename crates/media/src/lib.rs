//! Clip reading and decoding for bitchboy-linux.
//!
//! HAP and DXV clips are read natively and handed to the GPU still
//! compressed. Every other codec goes through an `ffmpeg` child process and
//! arrives as RGBA.

pub mod dxv;
pub mod frame;
pub mod hap;
pub mod mov;
pub mod player;
pub mod source;

pub use frame::{ColorMode, Frame, TexFormat, TexturePlane};
pub use player::{ClipPlayer, PlayerStats};
pub use source::{ClipInfo, VideoSource, collect_clips, open_clip, probe_clip};
