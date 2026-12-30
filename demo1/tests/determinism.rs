//! candle's CPU kernels are bit-reproducible on this machine (§6, step 2).
//!
//! Uses candle's own Llama with seeded random weights at the real layer width,
//! so it needs no download.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Cache, Config, Llama, Llama3RopeConfig, Llama3RopeType};
use rand::{Rng, SeedableRng, rngs::StdRng};

const LAYERS: usize = 2;
const VOCAB: usize = 1000;
const PROMPT: [u32; 5] = [1, 17, 256, 999, 42];
const DECODES: u32 = 8;

fn config() -> Config {
    Config {
        hidden_size: 2048,
        intermediate_size: 8192,
        vocab_size: VOCAB,
        num_hidden_layers: LAYERS,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        use_flash_attn: false,
        rms_norm_eps: 1e-5,
        rope_theta: 500_000.0,
        bos_token_id: None,
        eos_token_id: None,
        rope_scaling: Some(Llama3RopeConfig {
            factor: 32.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
            rope_type: Llama3RopeType::Llama3,
        }),
        max_position_embeddings: 512,
        tie_word_embeddings: true,
    }
}

fn weights() -> HashMap<String, Tensor> {
    let mut rng = StdRng::seed_from_u64(7);
    let mut out = HashMap::new();
    let mut add = |name: String, shape: &[usize], centre: f32| {
        let n = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|_| centre + rng.random_range(-0.03f32..0.03))
            .collect();
        out.insert(name, Tensor::from_vec(data, shape, &Device::Cpu).unwrap());
    };
    add("model.embed_tokens.weight".into(), &[VOCAB, 2048], 0.0);
    add("model.norm.weight".into(), &[2048], 1.0);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        add(format!("{p}.input_layernorm.weight"), &[2048], 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), &[2048], 1.0);
        add(format!("{p}.self_attn.q_proj.weight"), &[2048, 2048], 0.0);
        add(format!("{p}.self_attn.k_proj.weight"), &[512, 2048], 0.0);
        add(format!("{p}.self_attn.v_proj.weight"), &[512, 2048], 0.0);
        add(format!("{p}.self_attn.o_proj.weight"), &[2048, 2048], 0.0);
        add(format!("{p}.mlp.gate_proj.weight"), &[8192, 2048], 0.0);
        add(format!("{p}.mlp.up_proj.weight"), &[8192, 2048], 0.0);
        add(format!("{p}.mlp.down_proj.weight"), &[2048, 8192], 0.0);
    }
    out
}

/// Logit bits for one prefill followed by single-token decodes (§8.5 call pattern).
fn run(model: &Llama, cfg: &Config) -> Vec<u32> {
    let mut cache = Cache::new(true, DType::F32, cfg, &Device::Cpu).unwrap();
    let mut bits = Vec::new();
    let mut step = |tokens: &[u32], pos: usize| {
        let x = Tensor::new(tokens, &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let logits = model.forward(&x, pos, &mut cache).unwrap();
        let logits: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
        bits.extend(logits.iter().map(|v| v.to_bits()));
    };
    step(&PROMPT, 0);
    for i in 0..DECODES {
        step(&[i * 31 + 3], PROMPT.len() + i as usize);
    }
    bits
}

#[test]
fn repeated_runs_are_bit_identical() {
    let cfg = config();
    let vb = VarBuilder::from_tensors(weights(), DType::F32, &Device::Cpu);
    let model = Llama::load(vb, &cfg).unwrap();
    let first = run(&model, &cfg);
    let bytes: Vec<u8> = first.iter().flat_map(|b| b.to_le_bytes()).collect();
    println!(
        "threads={} logits_crc32={:08x}",
        candle_core::utils::get_num_threads(),
        crc32fast::hash(&bytes)
    );
    for n in 1..5 {
        assert!(run(&model, &cfg) == first, "run {n} differs from run 0");
    }
}
