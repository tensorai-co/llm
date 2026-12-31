//! FlexOlmo from Ai2. Each position uses all experts, which were trained on their own.

use super::{ModelKind, olmo2};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "flex_olmo",
    compared: &[],
    build: olmo2::build,
    gguf: None,
    pictures: None,
    format: think,
};
