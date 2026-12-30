//! Layer-split pipeline inference with stage failover. See `docs/SPEC.md`.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod config;
pub mod fault;
pub mod metrics;
pub mod model;
pub mod wire;

/// Stage process: TCP server and per-session state (§8.4).
pub mod stage {
    pub mod server;
}

/// Driver process: generation loop, retention and failover (§8.5, §8.6).
pub mod driver {
    pub mod failover;
    pub mod generate;
    pub mod retain;
}
