# Candle notes

Findings for SPEC.md §5.2, from candle **0.11.1** (latest release on 2026-12-30,
pinned with `=`). `llama.rs` means `candle-transformers-0.11.1/src/models/llama.rs`.

**Outcome:** candle's Llama cannot be split from outside. The stages need a local
forward pass built from candle's public ops. Upstream is not patched.

## Questions from §5.2

1. **Can layers be invoked individually? No.** `Block` is a private struct
   (`llama.rs:427`) and `Llama.blocks` a private field (`:475`). The public entry
   points `forward` (`:503`) and `forward_input_embed` (`:486`) always run every layer.

2. **How are rotary embeddings computed and passed?** `Cache::new` (`:164`)
   precomputes cos/sin for all `max_position_embeddings` positions, shape
   `[positions, head_dim / 2]`, in private fields (`:150-151`).
   `apply_rotary_emb` (`:262`) takes the rows from `index_pos` and calls the public
   `candle_nn::rotary_emb::rope` (`candle-nn rotary_emb.rs:555`). That kernel
   rotates element `i` with `i + d/2` (`:352`), the Hugging Face weight layout.
   `rope_i` pairs adjacent elements and must not be used.

3. **How is the KV cache represented?** Per layer, as
   `Vec<Option<(Tensor, Tensor)>>` (`:149`). The caller owns the `Cache`, but the
   entries are private, so length and contents cannot be inspected. Each call
   concatenates onto the cached tensors (`:300-301`).

4. **Can the LM head be applied separately? No.** `ln_f` and `lm_head` are
   private (`:476-477`). With tied embeddings the head reuses the embedding tensor
   (`:517-518`). The norm runs on all positions, then the head on the last one
   only (`:509-511`); stage B must keep that order.

5. **RoPE scaling.** `llama3` scaling is supported (`:172-195`), in f32 arithmetic.
   The formula is applied to the inverse frequencies before the tables are built.
   Values confirmed from the model's own `config.json` (revision `4e20de36`):
   factor 32, low_freq_factor 1.0, high_freq_factor 4.0,
   original_max_position_embeddings 8192, rope_theta 500000. The file stores
   weights as bf16. `tests/smoke.rs` asserts the scaling values.

## Consequences for the implementation

- Use the same public ops in the same order as `llama.rs`: `Linear`, `RmsNorm`,
  `rope`, `softmax_last_dim`, `silu`. The local model can then be checked for
  bit equality against candle's `Llama` on a small random model, without weights.
- `rope_equivalence` cannot read candle's private tables. The reference table is
  the local unsplit model's; the comparison with candle's `Llama` covers the rest.
- `VarBuilder::from_mmaped_safetensors` is `unsafe` (`candle-nn var_builder.rs:642`),
  which §13 forbids. The safe alternative (`:652`) needs the whole file in memory.
  `load.rs` will instead read the safetensors header, then read and convert one
  tensor at a time. This also keeps peak memory low and loads only a stage's own tensors.

## Determinism (§6, §16)

- `RAYON_NUM_THREADS=1` exists and works. candle reads it for matmul
  (`candle-core utils.rs:404`, `cpu_backend/mod.rs:1482`), and rayon reads it for the
  softmax and rope kernels. `CANDLE_NUM_THREADS` (`utils.rs:412`) sizes a separate
  pool and falls back to `RAYON_NUM_THREADS`.
- It is set in `.cargo/config.toml` for anything run through cargo. A binary
  started directly needs it in its environment.
- Accelerate is an optional feature and is not enabled. Matmul uses the `gemm` crate.
- **Measured on this M2** with `tests/determinism.rs` (2 layers at full width,
  random weights, prefill of 5 then 8 decodes): 5 runs per process, 3 processes,
  all bit-identical, logits CRC32 `9f648ecb`. The result was also the same with 2, 4
  and 8 threads. That is an observation for this size, not a guarantee, so the
  equality tests stay single-threaded.
- Not established: that a prefill gives the same bits as decoding the same tokens one
  by one. Recovery does not rely on it, because replay repeats the call pattern (§8.4).

## Toolchain

`nexus` has no Cargo workspace, so `demo1` is a standalone crate. Rust 1.93.0 is
pinned in `rust-toolchain.toml`.
