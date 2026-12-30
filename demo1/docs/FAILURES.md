# Failures

## 1. Step 3: loading the full f32 model crashed the machine (2026-12-30) - OPEN

**Command.** Do not repeat on 8 GB of RAM:
`cargo test --features model-tests --test smoke -- --test-threads=1`

**Result.** Kernel panic at 15:03:33, "watchdog timeout: no checkins from
watchdogd in 90 seconds". The panic report lists the smoke test at 4962 MB resident.
No forward pass result was recorded, so there is no divergence to report.

**Diagnosis.** Memory exhaustion. The f32 weights are about 5 GB, the machine has
8 GB, and 4 GB of swap was already in use when the test started. Two stage
processes would need about 6 GB (§5.3), so S3 and S4 would be worse.

**Passed separately.** Config values, and the assignment of tensors to stages.

**Proposed fix, needs approval because of §5.1 and §15.** Keep weights in memory in
the bf16 format they are published in, and widen each matrix to f32 just before
use. Widening is exact, so every kernel gets the same f32 inputs as before and
all arithmetic stays f32. Estimated weights in memory: 2.5 GB for the full
model, about 1.5 GB per stage, plus the matrix currently widened. The LM head would be
1 GB as f32, so it has to be widened in slices. The same is needed for the Python
gold script. Cost: extra time per token, not yet measured.
