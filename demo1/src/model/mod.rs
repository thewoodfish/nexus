//! Llama forward pass, whole and split into stages (§5).

pub mod load;
pub mod rope;
pub mod stage_a;
pub mod stage_b;
