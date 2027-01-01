//! Gemma 4 12B from Google, where pictures and sound go straight into the layers for text.
//! For text, it is the same as the others.

mod vision;

use super::{ModelKind, gemma4};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "gemma4_unified",
    compared: &[
        "https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d",
    ],
    build: gemma4::build,
    gguf: Some(gemma4::GGUF),
    pictures: Some(vision::PICTURES),
    format: gemma4::MODEL.format,
};
