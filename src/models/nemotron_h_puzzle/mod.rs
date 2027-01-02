//! Nemotron Puzzle from NVIDIA: a larger Nemotron with experts that lost the parts that each layer
//! needs least, so the experts of each layer have another size.

use super::{ModelKind, nemotron_h};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "nemotron_h_puzzle",
    compared: &[
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-FP8/tree/e437e1e77cfe2bcc4d1a9675de27816c1fa5c9d2",
    ],
    build: nemotron_h::build,
    gguf: None,
    pictures: None,
    format: think,
};
