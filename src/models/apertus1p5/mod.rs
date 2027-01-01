//! Apertus 1.5 from the Swiss AI Initiative, which can also read pictures and sound.

use super::{ModelKind, apertus};
use crate::{Decoder, Result, config::Settings, weights::Weights};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "apertus1p5",
    compared: &[
        "https://huggingface.co/cpral/Apertus-V1.5-8B-ungated/tree/edf1139d1f62a4884604c1333f88e119544bf61a",
    ],
    build,
    gguf: Some(apertus::GGUF),
    pictures: None,
    format: apertus::reasoning,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    // For pictures and sound
    weights.ignore_parts(&["model.vision_tokenizer.", "model.audio_tokenizer."]);
    apertus::build(settings, weights)
}
