//! LFM2 and LFM2.5 from Liquid AI, with experts.

use super::{ModelKind, lfm2};
use crate::chat::think;

use crate::weights::Names;
pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "lfm2_moe",
    compared: &[
        "https://huggingface.co/LiquidAI/LFM2-24B-A2B/tree/20052c41d2a7ccca3d5325331dd54de0c4d9021e",
        "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8/tree/f54bf39547fd5b7955abb9fe8d1b151e31fbbddb",
        "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/tree/dd83f5cb02aa2938b66bba9a9998d38d0517c1f3",
        "https://huggingface.co/LiquidAI/LFM2-8B-A1B/tree/7ed1404fdf502a5446c1b67d4fe1533158d6f2ad",
    ],
    build: lfm2::build,
    gguf: Some(Names {
        arch: &["lfm2moe"],
        parts: super::lfm2::PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};
