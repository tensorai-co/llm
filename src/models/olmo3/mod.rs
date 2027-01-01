//! Olmo 3 from Ai2. Most layers see only a part of the earlier positions.

use super::{ModelKind, olmo2};
use crate::chat::think;

use crate::weights::Names;
pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "olmo3",
    compared: &[
        "https://huggingface.co/allenai/Olmo-3.1-32B-Instruct/tree/ac0587e4a7744a551c059d8cd17ba220bc940dae",
        "https://huggingface.co/allenai/Olmo-3-7B-Instruct/tree/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
    ],
    build: olmo2::build,
    gguf: Some(Names {
        arch: &["olmo2", "olmo3"],
        parts: super::olmo2::PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};
