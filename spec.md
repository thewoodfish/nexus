# Demo 1: Layer-Split Pipeline Inference with Stage Failover

Status: spec v1.0, for implementation by Claude Code.
Language: Rust (primary). Python used only to generate reference data.

---

## 1. Purpose

Demonstrate, on a small model, that:

1. A transformer split into two stages running in separate processes produces **exactly the same greedy token sequence** as the unsplit model.
2. When the stage holding the second half dies mid-generation, a replacement can rebuild its state from logged data and generation continues with **exactly the same output**.
3. Per-token latency and bytes transferred per hop can be measured as a function of network RTT.

This is a mechanism demo. It does not demonstrate capacity (a model too large for one GPU). That is Demo 2, out of scope here.

## 2. Non-goals

- No GPU support. CPU only.
- No batching, no continuous batching, no sampling (greedy only).
- No security, authentication, or encryption on the wire.
- No NAT traversal, discovery, or peer-to-peer networking. Addresses are given explicitly.
- No QUIC. TCP only.
- No durable retention. The driver holds retained state in memory.
- No Nosana integration.
- No optimisation for throughput. Correctness and measurability come first.

## 3. Glossary

- **Stage A**: process holding token embedding plus transformer layers 0..=7.
- **Stage B**: process holding transformer layers 8..=15, final RMSNorm, and the LM head (tied to the embedding matrix; see §5.3).
- **Driver**: process that owns the generation loop, relays all messages between stages, retains boundary data, and performs failover.
- **Session**: one generation run, identified by a 128-bit random `session_id` chosen by the driver.
- **Position**: zero-based index of a token in the full sequence (prompt tokens first, then generated tokens).
- **Token indexing (normative, used everywhere):** t0 is produced by the prefill from the logits at position P-1. For i ≥ 1, t_i is produced by processing position P+i-1 with input t_(i-1). A `--fail-at k` injects failure on the `DecodeHidden` call for position P+k (k ≥ 1). Recovery replays positions 0..P+k-1.
- **Gold**: reference outputs produced by the Python script in §9, committed to the repo.

## 4. Success criteria (all must pass)

| ID | Criterion | Test |
|---|---|---|
| S1 | Single-process Rust vs Python gold, 64 greedy steps. At every step: argmax equal, OR argmax differs and the gold top-2 logit gap is < 1e-3 (a near-tie flip, recorded and reported). Any other divergence fails. | `test_reference_rust` |
| S2 | Two stages in one process (direct call, no network) equal S1 exactly. | `test_inprocess` |
| S3 | Two stages in two processes on localhost equal S1 exactly. | `test_twoproc` |
| S4 | `--fail-at 20`: the call for position P+20 fails on stage B; respawn, replay, resume. Output equals S1 exactly. | `test_recovery` |
| S5 | Rust single-process vs gold, compared over the stored top-256 logits at every step (full-vocab comparison in local-only runs): max absolute difference < 1e-3. Argmax equal at every step, except near-ties as defined in S1. Reported in `RESULTS.md`. | `test_gold_tolerance` |
| S6 | Latency sweep at RTT ∈ {0, 50, 100, 200} ms produces the metrics in §12 for every point. | `bench/run_sweep.sh` |
| S7 | `cargo test`, `cargo clippy -- -D warnings`, `cargo fmt --check` all pass. | CI script `ci.sh` |

If any of S1–S4 fails, do not weaken the test. Report the failure with the first divergent position and the logit difference at that position (see §13.4).

## 5. Model and split

### 5.1 Model

- Model: `meta-llama/Llama-3.2-1B` (16 layers, hidden size 2048, 32 attention heads, 8 KV heads, tied word embeddings).
- Weights are gated on Hugging Face. The user accepts the licence and provides a token. **The token is read from the environment variable `HF_TOKEN` and is never written to the repo.**
- Weights are downloaded once to a cache directory set by `DEMO1_MODEL_DIR` (default `./models`). Git-ignored.
- Dtype: **f32 on CPU** for all reference and equivalence work. Do not use bf16 or f16 in any test that asserts equality.

### 5.2 Verify before coding

Before implementing, Claude Code must:

1. Check the latest candle release supporting Llama, record the exact crate version in `Cargo.toml` (pinned with `=`).
2. Read that version's Llama implementation and record in `docs/CANDLE_NOTES.md`:
   - whether layers can be invoked individually,
   - how rotary position embeddings are computed and passed,
   - how the KV cache is represented and whether it is per-layer and owned by the caller,
   - whether the LM head can be applied to a hidden state separately from the model,
   - RoPE scaling: Llama 3.2 uses `rope_type = "llama3"`, which rescales `inv_freq` even at short positions. Read the values from the `config.json` shipped with the weights (expected: factor 32, low_freq_factor 1.0, high_freq_factor 4.0, original_max_position_embeddings 8192) and record them in `CANDLE_NOTES.md`. Without this, S2–S4 can still pass, but S1 and S5 will fail.
3. If any of these is not available, implement the missing piece in this repo (e.g. a local `llama_stage.rs` reimplementing the forward pass using candle tensor ops, validated against gold). Do not patch upstream crates.

### 5.3 Split

- Stage A: `embed_tokens` + layers 0..=7.
- Stage B: layers 8..=15 + `norm` + LM head.
- **Tied embeddings**: Stage B needs the LM head weight, which equals the embedding matrix (vocab 128256 × 2048). Stage B loads the embedding weight tensor independently from the same safetensors file. This duplicates ~1 GB f32 in memory. Accepted for the demo. Document in `RESULTS.md`.
- Rotary embeddings: each stage computes the cos/sin tables for the positions it needs, from the same config, including the `llama3` scaling from §5.2. Both stages must produce identical tables for identical positions, and the tables must match the reference model's table. `rope.rs` must implement `llama3` scaling explicitly; the rope equivalence test covers it.
- Memory (f32, 4 bytes per parameter; 1.24B parameters): full model ≈ 5 GB. Stage A ≈ 3.0 GB. Stage B ≈ 3.0 GB, including the duplicated embedding (~1.05 GB). Both stages on one machine ≈ 6 GB. Gold generation in Python ≈ 5 GB plus overhead. KV cache is negligible at these lengths.

### 5.4 Argmax

Argmax is computed by Stage B on the last position's logits. Tie-break: **lowest token index**. Greedy only.

## 6. Determinism rules

These are required for S1–S4 to be achievable. Violating any of them makes equality tests unreliable.

- Single-threaded candle execution for all equality tests (`RAYON_NUM_THREADS=1` or candle's equivalent; verify the setting exists in the pinned version and record it in `CANDLE_NOTES.md`).
- f32 only. No fused kernels that differ between call shapes if avoidable; if unavoidable, document.
- Batch size 1 always.
- Greedy argmax, lowest-index tie-break.
- No randomness after model load. Session IDs are random but do not affect computation.
- **Prefill vs decode arithmetic**: the prompt is processed as one prefill call of length P. Each generated token is processed as one decode call of length 1. Recovery must replay history in the **same call pattern** as the original run (see §8.4). Batched replay of history is forbidden in S4; it may be added later as a separate, tolerance-tested variant.

## 7. Repository layout

Location: `nexus/demo1/`, a subfolder of the `nexus` repository. All paths in this section and elsewhere in the spec are relative to `nexus/demo1/`. Git-ignore `demo1/models/`, `demo1/gold/full_vocab_cache/`, and `demo1/bench/out/`. If `nexus` has its own Cargo workspace, `demo1` must be added as a member, or excluded with a note in `CANDLE_NOTES.md`.

```
demo1/
  Cargo.toml                 # single crate; [[bin]] for stage, driver, fetch_model; deps pinned
  rust-toolchain.toml        # pinned stable toolchain
  ci.sh                      # fmt, clippy, test
  README.md                  # how to run each demo
  RESULTS.md                 # generated by bench, human-edited summary
  docs/
    SPEC.md                  # this file
    CANDLE_NOTES.md          # §5.2 findings
  gold/
    README.md                # how gold was produced, versions
    prompt.json              # fixed prompt text and token IDs
    tokens.json              # 64 generated token IDs
    logits_top256.safetensors # per-step top-256 logits (f32) and ids (u32), shape [64, 256]; ~128KB
  py/
    gen_gold.py              # reference generation, pinned requirements
    requirements.txt
  src/
    lib.rs
    config.rs                # constants: split point, model paths, ports
    model/
      mod.rs
      load.rs                # safetensors loading, per-stage weight selection
      stage_a.rs
      stage_b.rs
      rope.rs                # cos/sin table construction
    wire/
      mod.rs                 # frame encode/decode
      msg.rs                 # message enum
    stage/
      server.rs              # TCP server, session state, KV cache
      main.rs                # binary: stage --role a|b --listen ADDR
    driver/
      generate.rs            # generation loop
      retain.rs              # retention log
      failover.rs            # recovery procedure
      main.rs                # binary: driver [flags]
    fault.rs                 # kill/respawn harness (used by tests and bench)
  src/bin/
    fetch_model.rs           # HF download helper; reads HF_TOKEN from env, never writes it
    metrics.rs               # JSON-lines metrics writer
  tests/
    reference.rs
    inprocess.rs
    twoproc.rs
    recovery.rs
    gold_tolerance.rs
    wire_roundtrip.rs        # property tests
    rope_equivalence.rs
  bench/
    netem.sh                 # tc netem setup/teardown, root required
    run_sweep.sh             # RTT sweep driver
```

## 8. Protocol and behaviour

### 8.1 Topology

Star through the driver. All messages go through the driver. This is slower than direct A→B but makes retention trivial and is the topology used for all demo measurements. **Latency measurements from this topology include an extra hop per boundary and are pessimistic relative to a direct A→B design.** State this in `RESULTS.md`.

```
Driver --TokenIds--> A --Hidden--> Driver --Hidden--> B --Token--> Driver
```

### 8.2 Wire framing

All integers little-endian. No pickle, no serde_json on the hot path.

```
Frame:
  magic      : [u8; 4]  = b"D1WF"
  version    : u8       = 1
  msg_type   : u8       (see 8.3)
  flags      : u16      = 0 (reserved)
  session_id : [u8; 16]
  request_id : u64      (monotonic per driver, echoed in reply)
  position   : u32      (start position of this chunk)
  dtype      : u8       (0 = none, for control messages; 1 = f32; 2 = u32)
  ndim       : u8       (0..=3)
  dims       : [u32; ndim]
  payload_len: u64
  payload    : [u8; payload_len]  (row-major, little-endian)
  crc32      : u32      (over all preceding bytes of the frame)
```

- Max payload: 64 MiB. Larger frames are rejected with `Error::FrameTooLarge`.
- Unknown `version` or `magic` closes the connection with an error.
- CRC mismatch is an error; the receiver closes the connection. The driver treats it as a stage failure.
- Property test: encode→decode is identity for random valid frames; decode of truncated or corrupted input returns an error and never panics.

### 8.3 Message types

| Code | Name | Direction | Payload | Meaning |
|---|---|---|---|---|
| 0x01 | `Hello` | any→any | none | Connection open; reply is `HelloAck`. |
| 0x02 | `HelloAck` | reply | u8 role (0xA or 0xB) | Stage identifies its role. |
| 0x10 | `Prefill` | D→A | u32 token IDs, shape [P] | Start session, prefill prompt through stage A. |
| 0x11 | `Decode` | D→A | u32 token ID, shape [1] | One decode step through stage A. |
| 0x12 | `PrefillHidden` | D→B | f32 hidden, shape [P, 2048] | Prefill prompt through stage B. |
| 0x13 | `DecodeHidden` | D→B | f32 hidden, shape [1, 2048] | One decode step through stage B. |
| 0x14 | `HiddenOut` | A→D | f32 hidden, shape [n, 2048] | Stage A output. |
| 0x15 | `TokenOut` | B→D | u32 token ID, shape [1] | Stage B output: argmax of last position. |
| 0x20 | `Reset` | D→any | none | Drop session state. |
| 0x21 | `ResetAck` | reply | none | Confirms drop. |
| 0x30 | `Status` | D→any | none | Query. |
| 0x31 | `StatusReply` | reply | u64 KV length, u8 role | Current cached length for the session. dtype = 0. |
| 0x7F | `Error` | reply | u16 code, u32 expected, u32 got, UTF-8 message | Codes: 1 OutOfOrder, 2 SessionBusy, 3 FrameTooLarge, 4 BadRole, 5 Internal. dtype = 0. |

### 8.4 Stage server behaviour

Each stage process holds, per session, a KV cache and a `cached_len: u32` (number of positions whose KV is stored).

- `Prefill` / `PrefillHidden` with `position` must equal `cached_len` (for a fresh session, 0). Otherwise reply with `Error::OutOfOrder { expected, got }`.
- `Decode` / `DecodeHidden` with `position` must equal `cached_len`, and the chunk length must be 1. Otherwise `OutOfOrder`.
- Each successful call increments `cached_len` by the chunk length.
- Stage server never accepts a position it has already cached. Duplicate requests are an error, not a no-op, so that bugs surface.
- Session state is created on first `Prefill`/`PrefillHidden` and destroyed on `Reset`.
- Stage servers are single-session in the demo. A second session id on the same process returns `Error::SessionBusy`.

**Recovery replay uses the same call pattern as the original run:**
- Replacement stage B' starts with `cached_len = 0`.
- Driver sends `PrefillHidden` with the retained prompt hidden states (positions 0..P) exactly as originally sent. 
- Then for each generated position p in P..t, driver sends `DecodeHidden` with the retained hidden state for p, one call at a time.
- Only after all replay calls succeed does the driver resume normal generation at position t.
- Replay uses retained hidden states, not recomputed ones. Stage A is not involved in recovery.

### 8.5 Driver generation loop

```
1. Tokenise prompt (tokenizer from model dir; fixed prompt string from gold/prompt.json).
2. Send Prefill(prompt_ids) to A. Receive HiddenOut(P × 2048). Retain it (prompt hidden).
3. Send PrefillHidden(hidden) to B. Receive TokenOut(t0). Record token t0.
4. For i in 1..64:
     Send Decode(token_{i-1}) to A. Receive HiddenOut(1 × 2048). Retain it.
     Send DecodeHidden(hidden) to B. Receive TokenOut(t_i). Record.
5. Output token list.
```

- Retention log: `Vec<RetainedChunk { position: u32, kind: Prompt|Decode, hidden: Tensor }>` in the driver's memory. Also retains the B-side inputs as sent (these are the hidden states sent to B, which is the same tensor as A's output relayed).
- Timeouts: per-message 30 s default, configurable. A timeout or connection error on stage X triggers failover for stage X.

### 8.6 Failover procedure (stage B)

1. Detect: connection error or timeout on a call to B.
2. Mark B as dead. Close connection.
3. Spawn replacement B' via `fault.rs` (or, in production mode, wait for an external respawn; the demo uses the harness).
4. Wait for B' `HelloAck` (timeout 10 s).
5. Replay per §8.4.
6. Resend the failed call (`DecodeHidden` for the current position). It will now be accepted because `cached_len` equals its position.
7. Log `failover` event with: stage, failed position, detection time, replay time, tokens reprocessed.

Failover of stage A is **not** implemented in Demo 1. If A dies, the run aborts with a clear error. State this in `RESULTS.md`.

Failover during failover (B' dies during replay): retry the whole procedure up to 3 times, then abort.

## 9. Gold generation (Python)

`py/gen_gold.py` produces `gold/` once, and must be re-runnable with identical outputs on the same machine.

- Pinned: `torch==<version>`, `transformers==<version>`, `safetensors==<version>`. Versions recorded in `gold/README.md`.
- CPU only, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, f32.
- Prompt: fixed string in `gold/prompt.json`, e.g. `"The quick brown fox"`. Tokenised with the model's tokenizer.
- Generation: 64 greedy tokens, using the **same prefill/decode call pattern** as §8.5 (one prefill of length P producing t0, then 63 single-token decode calls producing t1..t63). Using `model.generate` is not acceptable for gold, because its internal call pattern may differ.
- Save: `tokens.json` (token IDs), `logits_top256.safetensors` (per step: top-256 logits in f32 and their token ids in u32, shape [64, 256], sorted descending; row i produced token i). Full-vocab logits are kept in a local, git-ignored cache for local-only runs.
- Gold files are committed. Changing them requires a documented reason in `gold/README.md` and a new version number.

## 10. Configuration

Environment variables and CLI flags. CLI overrides env.

| Name | Default | Meaning |
|---|---|---|
| `DEMO1_MODEL_DIR` | `./models` | Directory with model weights and tokenizer. |
| `HF_TOKEN` | (none) | Used only by the download helper. Never logged. |
| `DEMO1_STAGE_A_ADDR` | `127.0.0.1:7001` | Stage A listen/connect address. |
| `DEMO1_STAGE_B_ADDR` | `127.0.0.1:7002` | Stage B listen/connect address. |
| `DEMO1_TIMEOUT_MS` | `30000` | Per-message timeout. |
| `DEMO1_METRICS_PATH` | `./metrics.jsonl` | JSON-lines metrics output. |
| `DEMO1_MAX_NEW_TOKENS` | `64` | Generation length. |

Driver flags: `--prompt-file`, `--fail-at <i>` (kill B at generated token index i; test only), `--no-fail`.

## 11. Testing

### 11.0 Test tiers

- **Tier 0 (no weights):** fmt, clippy, wire property tests, RoPE tests on synthetic configs. Always runs.
- **Tier 1 (weights):** all S-tests. Behind the cargo feature `model-tests`. Not `#[ignore]`.
- `ci.sh` runs Tier 0. `ci.sh --full` runs Tier 1. If Tier 1 is requested and `DEMO1_MODEL_DIR` is missing or `HF_TOKEN` is unset, it **fails** with a message. It never silently skips.
- The fresh-clone check (step 13) means `ci.sh --full` passes after `fetch_model` has been run with a token.

### 11.1 Unit

- `wire_roundtrip.rs`: property tests (proptest or quickcheck), 10k random frames; truncated and corrupted inputs return errors, never panic.
- `rope_equivalence.rs`: cos/sin tables from stage A and stage B for positions 0..256 are bitwise identical to the model's internal table.
- Loader test: stage A and stage B together load every tensor exactly once, except the embedding matrix, which is loaded by both (§5.3).

### 11.2 Integration

- `reference.rs` (S1): single process, unsplit model, 64 tokens, equals `gold/tokens.json`.
- `inprocess.rs` (S2): two stage objects in one process, driver logic calling them directly. Equals S1.
- `twoproc.rs` (S3): spawn two stage processes on localhost ephemeral ports. Equals S1.
- `recovery.rs` (S4): spawn A and B, run driver with `--fail-at 20`. The call for position P+20 fails on B (see §3 token indexing). Harness respawns B'. Output equals S1.
- `gold_tolerance.rs` (S5): logits per step within 1e-3; argmax equal at every step.

### 11.3 Bench

- `bench/run_sweep.sh`: for RTT in {0, 50, 100, 200} ms, run the two-process driver for 64 tokens, three repetitions each, record metrics. RTT is injected by one of two backends, chosen with `--backend`:
- `netem` (Linux, root): `tc netem` on `lo`, with classes and filters matching only the stage ports. Also runs inside a Linux VM or a container with `NET_ADMIN`.
- `dummynet` (macOS, sudo): `dnctl` pipes with a `pfctl` anchor matching only the stage ports.

Before each sweep point, the script measures the injected RTT with a probe. It aborts if the measured RTT is more than 10% off target. Without a real second machine, `RESULTS.md` must say the RTTs are emulated.
- Produces `bench/out/sweep.jsonl`. `RESULTS.md` table generated from it.

### 11.4 Failure reporting

When an equality test fails, the test output must include:
- the first divergent generated index,
- the top-5 logits at that index from both implementations,
- the absolute logit difference,
- the session ID and config.

## 12. Metrics

JSON lines, one object per event.

Per token:
```json
{"ev":"token","session":"...","i":5,"pos":17,"t_total_us":...,"t_a_us":...,"t_b_us":...,"t_net_us":...,"bytes_ad":...,"bytes_db":...}
```

Per failover:
```json
{"ev":"failover","session":"...","stage":"B","fail_pos":20,"detect_us":...,"replay_us":...,"reprocessed_tokens":20,"attempts":1}
```

Per run:
```json
{"ev":"run","session":"...","rtt_ms":100,"tokens":64,"tok_per_s":...,"p50_token_us":...,"p95_token_us":...,"correct":true}
```

`RESULTS.md` reports p50 and p95 per-token latency, tokens/s, and recovery time, per RTT.

## 13. Coding standards

- `cargo fmt`, `cargo clippy -- -D warnings`.
- No `unwrap()` / `expect()` outside tests and `main.rs`.
- Errors: `thiserror` for library error types, `anyhow` only in binaries.
- No `unsafe`. If required, stop and ask.
- No `pickle`. No dynamic code loading.
- All public functions documented with the invariant they assume.
- Tensor shapes are asserted at every stage boundary.
- Logs: `tracing` at `info` by default. Never log hidden-state contents or the HF token.

## 14. Workflow for Claude Code

Execute in this order. Each step has a done-check. Do not start a step until the previous step's done-check passes.

1. **Scaffold.** Repo layout from §7, `Cargo.toml` pinned, `ci.sh` runs fmt/clippy/test on empty tests. Done when `ci.sh` passes.
2. **Verify candle.** Complete §5.2, write `docs/CANDLE_NOTES.md`. Done when the notes answer all four questions with file/line references.
3. **Load model.** `model/load.rs`, tokenizer, weights. Done when a smoke test loads the model and runs one forward pass on a fixed token.
4. **Gold.** `py/gen_gold.py` produces `gold/`. Done when files exist and the script is re-run with identical output (checked by hash).
5. **Reference (S1).** Single-process Rust generation matches gold tokens. Done when `reference.rs` passes.
6. **RoPE and stage split (no network).** `stage_a.rs`, `stage_b.rs`, rope equivalence test. Done when `rope_equivalence.rs` passes.
7. **In-process split (S2).** Done when `inprocess.rs` passes.
8. **Wire.** `wire/`, roundtrip property tests. Done when `wire_roundtrip.rs` passes.
9. **Two processes (S3).** Stage server, driver, `twoproc.rs`. Done when it passes.
10. **Gold tolerance (S5).** Done when `gold_tolerance.rs` passes and the report is written.
11. **Recovery (S4).** Retention, failover, `recovery.rs`. Done when it passes three consecutive runs.
12. **Bench (S6).** `bench/`, metrics. Done when `sweep.jsonl` has all four RTT points, three reps each.
13. **Write-up.** `RESULTS.md`, `README.md`. Done when a fresh clone can run `ci.sh` and the bench script.

**If a step fails:** do not loosen a test, change gold, or remove an assertion to pass. Write the failure to `docs/FAILURES.md` with the reproduction command, the divergent position and logit difference, and stop to report. Diagnose first; propose a fix in the report.

## 15. Explicitly forbidden

- Modifying `gold/` to match Rust output.
- Using `model.generate` or any high-level generation API in the Rust path.
- Using bf16/f16 in equality tests.
- Batched replay in S4.
- Retrying a failed test until it passes without changing the code or diagnosing why.
- Committing `models/`, `.env`, or any token.
- Skipping, ignoring, or `#[ignore]`-ing a required test.

## 16. Open items (resolve before step 3)

- Machines: one Apple Silicon M2 Mac. Steps 9 and 12 run on this single host. RTT is emulated with dummynet (§11.3). `RESULTS.md` must state that the RTTs are emulated and the topology is single-host.
- RAM: confirm 8 GB or 16 GB. At 8 GB the model and two stages may not fit comfortably, so run gold generation and the stages sequentially, never concurrently.
- Apple Silicon determinism: candle's CPU path may use Accelerate BLAS. Step 2 must verify single-thread reproducibility on this machine (same input, repeated runs, bit-identical output) and record it in `CANDLE_NOTES.md`.
- Llama-3.2-1B licence accepted on the user's Hugging Face account, and `HF_TOKEN` set in the environment, not in files.
- Confirm the Python environment for gold generation is available and can be pinned.
- Bench backend: `dummynet`, decided. A Linux VM for `netem` is not used for Demo 1.

