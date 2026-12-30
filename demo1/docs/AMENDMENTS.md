# Amendments to SPEC.md

`SPEC.md` is a verbatim copy of the spec. These are the readings used where it
contradicts itself or leaves a gap.

1. **S1 and S5 feed gold tokens as input at every step.** After a tolerated
   near-tie flip, free-running output would diverge from gold for reasons
   unrelated to correctness. Each step is judged on its own.
2. **S2-S4 compare against the free-running single-process Rust output**, not
   against `gold/tokens.json`. The lines in §11.2 requiring exact gold equality
   and argmax equality at every step are superseded by the near-tie rule in §4.
3. **`metrics.rs` is `src/metrics.rs`**, a library module, not a binary.
4. **Tier 1 tests need the weights, not `HF_TOKEN`.** Only `fetch_model` uses the token.
5. **`fault.rs` owns the stage B process** (spawn, kill, respawn) on behalf of
   the driver or test that uses it.
6. **`fail_pos` in the failover metric is the generated-token index k**; the
   absolute position is P+k.
7. `HelloAck` has `dtype = 0`. "See §13.4" in §4 means §11.4. Step 2 has five
   questions to answer, not four.
