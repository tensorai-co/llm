//! Gemma 4 12B from Google, where pictures and sound go straight into the layers for text.
//! For text, it is the same as the others.

use super::{ModelKind, gemma4};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "gemma4_unified",
    compared: &[],
    build: gemma4::build,
    gguf: None,
    format: gemma4::MODEL.format,
};
