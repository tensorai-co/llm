//! Param 1 from BharatGen, which has the same layers as Llama.

use super::{ModelKind, llama};
use crate::{Decoder, Result, chat::think, config::Settings, weights::Weights};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "parambharatgen",
    compared: &[
        "https://huggingface.co/arunmcops/Param-1-2.9B-Instruct-GGUF/blob/36bfaad11e8c494d982517f48e004de641def42f/Param-1-2.9B-Instruct-Q8_0.gguf",
    ],
    build,
    gguf: llama::MODEL.gguf,
    pictures: None,
    format: think,
};

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    // `intermediate_size` says the same.
    settings.ignore(&["custom_mlp_ratio"]);
    llama::build(settings, weights)
}
