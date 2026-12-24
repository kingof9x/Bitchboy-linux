//! Clip reading and decoding for bitchboy-linux.
//!
//! HAP clips are read natively and handed to the GPU still compressed.
//! Every other codec, DXV included for now, goes through an `ffmpeg` child
//! process and arrives as RGBA.

pub mod frame;
pub mod hap;
pub mod mov;
pub mod player;
pub mod source;

pub use frame::{ColorMode, Frame, TexFormat, TexturePlane};
pub use player::{ClipPlayer, PlayerStats};
pub use source::{ClipInfo, VideoSource, collect_clips, open_clip, probe_clip};
