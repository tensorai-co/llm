//! Raon 1 mini from KRAFTON: the layers of Raon 1 nano, with experts and without the second
//! embedding.
//!
//! How long it thinks depends on a vector that some layers add. Here, this is always the one for
//! the usual effort.

use super::{ModelKind, raon1_nano};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "raon1_mini",
    compared: &[
        "https://huggingface.co/KRAFTON/Raon-1-mini/tree/cbb5887d8e04eb8f24b587f23e4947abb8f9bb9c",
    ],
    build: raon1_nano::build,
    gguf: None,
    pictures: None,
    format: think,
};
