//! The deck: layers of clip slots, saved between runs.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use bitchboy_render::BlendMode;
use serde::{Deserialize, Serialize};

/// Layers in the clip grid, matching the BitchBoy's 4 key rows.
pub const LAYERS: usize = 4;
/// Clip slots per layer, matching the BitchBoy's 8 key columns.
pub const COLUMNS: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerState {
    pub name: String,
    pub opacity: f32,
    pub blend: BlendMode,
    /// Hidden from the output without stopping the clip.
    pub bypass: bool,
    pub clips: Vec<Option<PathBuf>>,
}

impl Default for LayerState {
    fn default() -> Self {
        Self {
            name: String::new(),
            opacity: 1.0,
            blend: BlendMode::Normal,
            bypass: false,
            clips: vec![None; COLUMNS],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Deck {
    /// Layer 1 first. Layer 1 is the bottom of the stack.
    pub layers: Vec<LayerState>,
    pub master: f32,
    /// Folder shown in the library.
    pub library: Option<PathBuf>,
}

impl Default for Deck {
    fn default() -> Self {
        Self {
            layers: (0..LAYERS)
                .map(|i| LayerState {
                    name: format!("Layer {}", i + 1),
                    ..Default::default()
                })
                .collect(),
            master: 1.0,
            library: None,
        }
    }
}

impl Deck {
    /// Where the deck is saved: `$XDG_CONFIG_HOME/bitchboy/deck.json`.
    pub fn default_path() -> Option<PathBuf> {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
        Some(base.join("bitchboy").join("deck.json"))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut deck: Deck =
            serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
        deck.normalise();
        Ok(deck)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Fix up a deck from an older or hand-edited file: exactly
    /// `LAYERS` x `COLUMNS`, values in range.
    pub fn normalise(&mut self) {
        self.layers.truncate(LAYERS);
        while self.layers.len() < LAYERS {
            let n = self.layers.len() + 1;
            self.layers.push(LayerState {
                name: format!("Layer {n}"),
                ..Default::default()
            });
        }
        for l in &mut self.layers {
            l.clips.resize(COLUMNS, None);
            l.opacity = l.opacity.clamp(0.0, 1.0);
        }
        self.master = self.master.clamp(0.0, 1.0);
    }

    /// Put `clips` into empty slots, layer 1 first, left to right.
    /// Returns how many were placed.
    pub fn fill_empty(&mut self, clips: &[PathBuf]) -> usize {
        let mut it = clips.iter();
        let mut placed = 0;
        for l in &mut self.layers {
            for slot in &mut l.clips {
                if slot.is_none() {
                    match it.next() {
                        Some(p) => {
                            *slot = Some(p.clone());
                            placed += 1;
                        }
                        None => return placed,
                    }
                }
            }
        }
        placed
    }

    pub fn clip(&self, layer: usize, column: usize) -> Option<&PathBuf> {
        self.layers.get(layer)?.clips.get(column)?.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalise_fixes_shape() {
        let mut d = Deck {
            layers: vec![LayerState {
                clips: vec![None; 2],
                opacity: 3.0,
                ..Default::default()
            }],
            master: -1.0,
            library: None,
        };
        d.normalise();
        assert_eq!(d.layers.len(), LAYERS);
        assert!(d.layers.iter().all(|l| l.clips.len() == COLUMNS));
        assert_eq!(d.layers[0].opacity, 1.0);
        assert_eq!(d.master, 0.0);
        assert_eq!(d.layers[3].name, "Layer 4");
    }

    #[test]
    fn fill_skips_used_slots() {
        let mut d = Deck::default();
        d.layers[0].clips[0] = Some("keep.mov".into());
        let clips: Vec<PathBuf> = (0..10).map(|i| format!("{i}.mov").into()).collect();
        assert_eq!(d.fill_empty(&clips), 10);
        assert_eq!(d.clip(0, 0).unwrap(), Path::new("keep.mov"));
        assert_eq!(d.clip(0, 1).unwrap(), Path::new("0.mov"));
        assert_eq!(d.clip(1, 2).unwrap(), Path::new("9.mov"));
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = std::env::temp_dir().join(format!("bitchboy-deck-{}", std::process::id()));
        let path = dir.join("deck.json");
        let mut d = Deck::default();
        d.layers[2].blend = BlendMode::Screen;
        d.layers[1].clips[7] = Some("/clips/a.mov".into());
        d.save(&path).unwrap();
        let back = Deck::load(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(back.layers[2].blend, BlendMode::Screen);
        assert_eq!(back.clip(1, 7).unwrap(), Path::new("/clips/a.mov"));
    }
}
