//! Qwen3-Next from Alibaba: linear attention in most layers, and experts.
//!
//! Qwen3.5 and later models are built in the same way, from [`hybrid`].

pub(super) mod hybrid;

use super::ModelKind;
use crate::{Decoder, Result, chat::think, config::Settings, layers::Inputs, weights::Weights};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "qwen3_next",
    compared: &[],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    hybrid::build(settings, weights, Inputs::ByHead)
}
