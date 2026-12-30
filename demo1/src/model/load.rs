//! Safetensors loading and per-stage weight selection.
//!
//! Tensors are read and widened to f32 one at a time. This needs no `unsafe`
//! mmap, and peak memory stays at the loaded weights plus one tensor.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Config, LlamaConfig};
use serde::Deserialize;
use tokenizers::Tokenizer;

/// Name of the embedding matrix, which is also the LM head (tied weights).
pub const EMBED_TENSOR: &str = "model.embed_tokens.weight";
/// Upper bound on the safetensors header, as in the reference implementation.
const MAX_HEADER_LEN: u64 = 100_000_000;

/// Errors from reading model files.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// File involved.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// A file does not have the expected format.
    #[error("{path}: {reason}")]
    Format {
        /// File involved.
        path: PathBuf,
        /// What was wrong.
        reason: String,
    },
    /// A tensor needed by the requested part is not in the file.
    #[error("tensor {0} is missing")]
    MissingTensor(String),
    /// Error from candle.
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

/// Which part of the model to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// The unsplit model.
    Full,
    /// Embedding and layers `0..split`.
    StageA {
        /// First layer not held by this stage.
        split: usize,
    },
    /// Layers `split..`, final norm, and the embedding matrix as LM head.
    StageB {
        /// First layer held by this stage.
        split: usize,
    },
}

impl Part {
    /// Whether this part holds the tensor called `name`.
    ///
    /// Assumes Hugging Face Llama names with tied embeddings. Across stages A and
    /// B every known tensor is held once, except the embedding, held by both.
    pub fn holds(self, name: &str) -> bool {
        if name == EMBED_TENSOR {
            return true;
        }
        let layer = name
            .strip_prefix("model.layers.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|n| n.parse::<usize>().ok());
        match (self, layer) {
            (Part::Full, Some(_)) => true,
            (Part::StageA { split }, Some(layer)) => layer < split,
            (Part::StageB { split }, Some(layer)) => layer >= split,
            (Part::Full | Part::StageB { .. }, None) => name == "model.norm.weight",
            (Part::StageA { .. }, None) => false,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

/// An open safetensors file whose header has been checked against its length.
#[derive(Debug)]
pub struct TensorFile {
    path: PathBuf,
    file: File,
    data_start: u64,
    tensors: BTreeMap<String, TensorInfo>,
}

impl TensorFile {
    /// Opens `path` and reads its header. Fails if any tensor lies outside the
    /// file or has a size that does not match its shape.
    pub fn open(path: &Path) -> Result<Self, LoadError> {
        let io = |source| LoadError::Io {
            path: path.to_owned(),
            source,
        };
        let bad = |reason: String| LoadError::Format {
            path: path.to_owned(),
            reason,
        };
        let mut file = File::open(path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        let mut len = [0u8; 8];
        file.read_exact(&mut len).map_err(io)?;
        let header_len = u64::from_le_bytes(len);
        if header_len > MAX_HEADER_LEN || header_len > file_len - 8 {
            return Err(bad(format!("invalid header length {header_len}")));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header).map_err(io)?;
        let mut entries: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&header).map_err(|e| bad(e.to_string()))?;
        entries.remove("__metadata__");

        let data_start = 8 + header_len;
        let data_len = file_len - data_start;
        let mut tensors = BTreeMap::new();
        for (name, value) in entries {
            let info: TensorInfo =
                serde_json::from_value(value).map_err(|e| bad(format!("{name}: {e}")))?;
            let width = match info.dtype.as_str() {
                "F32" => 4,
                "BF16" => 2,
                other => return Err(bad(format!("{name}: unsupported dtype {other}"))),
            };
            let expected = info
                .shape
                .iter()
                .try_fold(width, |n: u64, &d| n.checked_mul(d as u64));
            let (start, end) = info.data_offsets;
            if end > data_len || end.checked_sub(start) != expected {
                return Err(bad(format!("{name}: data range does not match its shape")));
            }
            tensors.insert(name, info);
        }
        Ok(Self {
            path: path.to_owned(),
            file,
            data_start,
            tensors,
        })
    }

    /// Names of all tensors in the file, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Reads one tensor as f32 on the CPU. bf16 widens to f32 exactly.
    pub fn load(&mut self, name: &str) -> Result<Tensor, LoadError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor(name.to_owned()))?;
        let (start, end) = info.data_offsets;
        let mut bytes = vec![0u8; (end - start) as usize];
        self.file
            .seek(SeekFrom::Start(self.data_start + start))
            .and_then(|_| self.file.read_exact(&mut bytes))
            .map_err(|source| LoadError::Io {
                path: self.path.clone(),
                source,
            })?;
        let data: Vec<f32> = if info.dtype == "BF16" {
            bytes
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect()
        } else {
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        };
        Ok(Tensor::from_vec(data, info.shape.as_slice(), &Device::Cpu)?)
    }
}

/// Loads the weights of `part` from `model.safetensors` in `model_dir`.
///
/// Tensors keep their file names, so layer indices are the original ones.
pub fn load_weights(model_dir: &Path, part: Part) -> Result<VarBuilder<'static>, LoadError> {
    let mut file = TensorFile::open(&model_dir.join("model.safetensors"))?;
    let names: Vec<String> = file
        .names()
        .filter(|n| part.holds(n))
        .map(str::to_owned)
        .collect();
    let mut tensors = HashMap::new();
    for name in names {
        let tensor = file.load(&name)?;
        tensors.insert(name, tensor);
    }
    Ok(VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu))
}

/// Reads `config.json` from `model_dir`. Requires tied embeddings, which stage B
/// relies on for its LM head.
pub fn load_config(model_dir: &Path) -> Result<Config, LoadError> {
    let path = model_dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|source| LoadError::Io {
        path: path.clone(),
        source,
    })?;
    let config = serde_json::from_slice::<LlamaConfig>(&bytes)
        .map_err(|e| LoadError::Format {
            path: path.clone(),
            reason: e.to_string(),
        })?
        .into_config(false);
    if !config.tie_word_embeddings {
        return Err(LoadError::Format {
            path,
            reason: "expected tie_word_embeddings = true".to_owned(),
        });
    }
    Ok(config)
}

/// Reads `tokenizer.json` from `model_dir`.
pub fn load_tokenizer(model_dir: &Path) -> Result<Tokenizer, LoadError> {
    let path = model_dir.join("tokenizer.json");
    Tokenizer::from_file(&path).map_err(|e| LoadError::Format {
        path,
        reason: e.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempFile(PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write(name: &str, header: &str, data: &[u8]) -> TempFile {
        let path = std::env::temp_dir().join(format!("demo1-{}-{name}", std::process::id()));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        std::fs::write(&path, bytes).unwrap();
        TempFile(path)
    }

    #[test]
    fn reads_f32_and_widens_bf16() {
        let header = r#"{"__metadata__":{"format":"pt"},
            "a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
            "b":{"dtype":"F32","shape":[1,2],"data_offsets":[4,12]}}"#;
        // bf16 is the top half of an f32: 1.0 = 0x3f80, -2.5 = 0xc020.
        let mut data = vec![0x80, 0x3f, 0x20, 0xc0];
        data.extend(0.1f32.to_le_bytes());
        data.extend(7.0f32.to_le_bytes());
        let tmp = write("dtypes", header, &data);
        let mut file = TensorFile::open(&tmp.0).unwrap();
        assert_eq!(file.names().collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(
            file.load("a").unwrap().to_vec1::<f32>().unwrap(),
            [1.0, -2.5]
        );
        assert_eq!(
            file.load("b").unwrap().to_vec2::<f32>().unwrap(),
            [[0.1, 7.0]]
        );
        assert!(matches!(file.load("c"), Err(LoadError::MissingTensor(_))));
    }

    #[test]
    fn rejects_truncated_and_inconsistent_files() {
        let header = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let short = write("short", header, &[0; 7]);
        assert!(TensorFile::open(&short.0).is_err());
        let header = r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#;
        let wrong = write("wrong", header, &[0; 8]);
        assert!(TensorFile::open(&wrong.0).is_err());
    }

    #[test]
    fn stages_partition_the_tensors() {
        let mut names = vec![EMBED_TENSOR.to_owned(), "model.norm.weight".to_owned()];
        for i in 0..16 {
            names.push(format!("model.layers.{i}.mlp.up_proj.weight"));
        }
        for name in &names {
            let a = Part::StageA { split: 8 }.holds(name);
            let b = Part::StageB { split: 8 }.holds(name);
            assert!(Part::Full.holds(name));
            assert_eq!(a && b, name == EMBED_TENSOR, "{name}");
            assert!(a || b, "{name}");
        }
        assert!(Part::StageA { split: 8 }.holds("model.layers.7.mlp.up_proj.weight"));
        assert!(Part::StageB { split: 8 }.holds("model.layers.10.mlp.up_proj.weight"));
    }
}
