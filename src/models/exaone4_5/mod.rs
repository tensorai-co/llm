//! EXAONE 4.5 from LG, which can also read pictures.

mod vision;

use super::{ModelKind, exaone4};
use crate::{Decoder, Result, chat::think, config::Settings, weights::Weights};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "exaone4_5",
    compared: &[
        "https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B-FP8/tree/69570ad5d9a5159816ef267f2f4d37e36447f1be",
    ],
    build,
    gguf: Some(exaone4::GGUF),
    pictures: Some(vision::PICTURES),
    format: think,
};

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    // For pictures, and for a layer that guesses several tokens at once
    weights.ignore_parts(&["model.visual.", "mtp."]);
    settings.ignore(&["_num_mtp_layers", "num_nextn_predict_layers"]);
    settings.ignore_parts("mtp_");
    exaone4::build(settings, weights)
}
