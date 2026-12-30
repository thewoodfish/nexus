//! The real weights load and run one forward pass (step 3).

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_transformers::models::llama::{Cache, Llama, Llama3RopeType};
use demo1::config;
use demo1::model::load::{self, EMBED_TENSOR, Part, TensorFile};

fn model_dir() -> PathBuf {
    std::env::var("DEMO1_MODEL_DIR")
        .unwrap_or_else(|_| config::DEFAULT_MODEL_DIR.into())
        .into()
}

#[test]
fn config_matches_the_spec() {
    let cfg = load::load_config(&model_dir()).unwrap();
    assert_eq!(cfg.num_hidden_layers, config::NUM_LAYERS);
    assert_eq!(cfg.hidden_size, config::HIDDEN_SIZE);
    assert_eq!(cfg.vocab_size, config::VOCAB_SIZE);
    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.num_key_value_heads, 8);
    let rope = cfg.rope_scaling.unwrap();
    println!("rope_theta={} {rope:?}", cfg.rope_theta);
    assert!(matches!(rope.rope_type, Llama3RopeType::Llama3));
    assert_eq!(rope.factor, 32.0);
    assert_eq!(rope.low_freq_factor, 1.0);
    assert_eq!(rope.high_freq_factor, 4.0);
    assert_eq!(rope.original_max_position_embeddings, 8192);
}

#[test]
fn stages_load_every_tensor_once_except_the_embedding() {
    let file = TensorFile::open(&model_dir().join("model.safetensors")).unwrap();
    let split = config::SPLIT_LAYER;
    for name in file.names() {
        let count = usize::from(Part::StageA { split }.holds(name))
            + usize::from(Part::StageB { split }.holds(name));
        assert_eq!(count, if name == EMBED_TENSOR { 2 } else { 1 }, "{name}");
    }
}

#[test]
fn one_forward_pass() {
    let dir = model_dir();
    let cfg = load::load_config(&dir).unwrap();
    let tokenizer = load::load_tokenizer(&dir).unwrap();
    assert_eq!(tokenizer.token_to_id("<|begin_of_text|>"), Some(128_000));
    let model = Llama::load(load::load_weights(&dir, Part::Full).unwrap(), &cfg).unwrap();
    let mut cache = Cache::new(true, DType::F32, &cfg, &Device::Cpu).unwrap();
    let x = Tensor::new(&[[128_000u32]], &Device::Cpu).unwrap();
    let logits = model.forward(&x, 0, &mut cache).unwrap();
    assert_eq!(logits.dims(), [1, config::VOCAB_SIZE]);
    let logits: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
}
