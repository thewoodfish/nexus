# Demo 1: layer-split pipeline inference with stage failover

Llama-3.2-1B split across two processes, with recovery when the second one dies.
See `docs/SPEC.md` for the design and `docs/AMENDMENTS.md` for clarifications.

    ./ci.sh          # format, lint, tests that need no weights
    ./ci.sh --full   # also the model tests; needs weights in DEMO1_MODEL_DIR

Status: scaffold and candle verification done (steps 1-2). The binaries are not implemented yet.
