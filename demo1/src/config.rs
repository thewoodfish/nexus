//! Constants shared by the stages and the driver (§5, §10).

/// Number of transformer layers in Llama-3.2-1B.
pub const NUM_LAYERS: usize = 16;
/// First layer held by stage B; stage A holds `0..SPLIT_LAYER`.
pub const SPLIT_LAYER: usize = 8;
/// Width of the hidden state passed between stages.
pub const HIDDEN_SIZE: usize = 2048;
/// Vocabulary size, the width of the logits.
pub const VOCAB_SIZE: usize = 128_256;

/// Default model directory, overridden by `DEMO1_MODEL_DIR`.
pub const DEFAULT_MODEL_DIR: &str = "./models";
/// Default stage A address, overridden by `DEMO1_STAGE_A_ADDR`.
pub const DEFAULT_STAGE_A_ADDR: &str = "127.0.0.1:7001";
/// Default stage B address, overridden by `DEMO1_STAGE_B_ADDR`.
pub const DEFAULT_STAGE_B_ADDR: &str = "127.0.0.1:7002";
/// Default per-message timeout, overridden by `DEMO1_TIMEOUT_MS`.
pub const DEFAULT_TIMEOUT_MS: u64 = 30_000;
/// Default metrics file, overridden by `DEMO1_METRICS_PATH`.
pub const DEFAULT_METRICS_PATH: &str = "./metrics.jsonl";
/// Default generation length, overridden by `DEMO1_MAX_NEW_TOKENS`.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 64;
