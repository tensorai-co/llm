//! Motif from Motif Technologies, with attention that takes away what is only noise.

mod attention;
mod config;
mod poly_norm;

use self::{attention::Differential, config::Config, poly_norm::PolyGated};
use super::ModelKind;
use crate::{Decoder, Result, chat::think, config::Settings, weights::Weights};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "Motif",
    compared: &[
        "https://huggingface.co/Motif-Technologies/Motif-2-12.7B-Instruct/tree/110289b97f7e85311262608a0e454cdc5faf20fa",
        "https://huggingface.co/Motif-Technologies/Motif-2.6B/tree/5b901f07cdecaa3a3f55ad1a1a89ef78bf2beb4d",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Differential::open(weights, &attention, config.attention.clone(), index)?;
        let mlp = format!("{name}.mlp");
        let gated = PolyGated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
