//! LFM3 from Liquid AI. Some of its layers with attention see only the last positions.

use super::{ModelKind, lfm2};
use crate::{
    chat::think,
    config::Settings,
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "lfm3",
    compared: &[
        "https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5",
    ],
    build,
    gguf: Some(Names {
        arch: &["lfm3"],
        parts: super::lfm2::PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(mut settings: Settings, weights: &Weights) -> crate::Result<crate::Decoder> {
    // The file does not say these, because all models have them.
    settings.default("use_attention_gate", true);
    settings.default("use_sandwich_norm", true);
    lfm2::build(settings, weights)
}
