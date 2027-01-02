//! Bienenelfe 1 from Aleph Alpha, which has the same layers as the smaller Bienenelfe Mini.

use super::{ModelKind, bienenelfe1};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "kolibri1",
    compared: &[
        "https://huggingface.co/Aleph-Alpha/Bienenelfe-1/tree/7576af3f70ffc13a1c2e75e7b370ac709c16eb6d",
    ],
    build: bienenelfe1::build,
    gguf: None,
    pictures: None,
    format: think,
};
