// File: src/persistence.rs
use crate::core::engine::ImeEngine;
use crate::core::trie::Trie;
use crate::core::types::TransliterationModel;
use crate::fuzzy::symspell::SymSpell;

const STATE_MAGIC: &[u8; 8] = b"AKUDICT\x01";
const STATE_VERSION: u32 = 2;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct SerializableState {
    pub trie: Trie,
    pub context_model: crate::core::context::ContextModel,
    pub symspell: SymSpell,
    #[serde(default)]
    pub transliteration_model: TransliterationModel,
}

impl SerializableState {
    pub fn from_engine(engine: &ImeEngine) -> Self {
        Self {
            trie: engine.trie.clone(),
            context_model: engine.context_model.clone(),
            symspell: engine.symspell.clone(),
            transliteration_model: engine.transliteration_model.clone(),
        }
    }
    pub fn apply_to_engine(self, engine: &mut ImeEngine) {
        let mut trie = self.trie;
        trie.rebuild_index();
        engine.trie = trie;
        engine.context_model = self.context_model;
        engine.symspell = self.symspell;
        engine.transliteration_model = self.transliteration_model;
        // Exp 6: ranked lists cached under the old trie must not survive import.
        engine.clear_suggestion_cache();
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut out = Vec::with_capacity(12 + 256);
        out.extend_from_slice(STATE_MAGIC);
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        bincode::serialize_into(&mut out, self)?;
        Ok(out)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        if bytes.starts_with(STATE_MAGIC) {
            if bytes.len() < STATE_MAGIC.len() + 4 {
                return Err("truncated user dictionary header".into());
            }
            let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            if ver > STATE_VERSION {
                return Err(format!("unsupported user dictionary version: {ver}").into());
            }
            Ok(bincode::deserialize(&bytes[STATE_MAGIC.len() + 4..])?)
        } else {
            // Legacy unheadered v1 format (backwards compatible load).
            Ok(bincode::deserialize(bytes)?)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_fs {
    use super::*;
    use std::fs;
    use std::io::Error;
    use std::path::Path;
    use tempfile::NamedTempFile;

    pub fn save_state_to_disk(state: &SerializableState, path: &Path) -> Result<(), Error> {
        let parent_dir = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent_dir)?;

        let bytes = state
            .to_bytes()
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let mut temp_file = NamedTempFile::new_in(parent_dir)?;
        std::io::Write::write_all(&mut temp_file, &bytes)?;
        temp_file.as_file().sync_all()?;
        temp_file.persist(path)?;
        Ok(())
    }

    pub fn save_to_disk(engine: &ImeEngine, path: &Path) -> Result<(), Error> {
        let state = SerializableState::from_engine(engine);
        save_state_to_disk(&state, path)
    }

    pub fn load_from_disk(path: &Path) -> Result<ImeEngine, Box<dyn std::error::Error>> {
        let bytes = fs::read(path)?;
        let state = SerializableState::from_bytes(&bytes)?;

        let mut engine = ImeEngine::new();
        state.apply_to_engine(&mut engine);

        Ok(engine)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_fs::{load_from_disk, save_state_to_disk, save_to_disk};
