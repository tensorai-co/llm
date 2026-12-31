//! Granite Swash from IBM, where most layers see only the last positions.

use super::{ModelKind, granite};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "granite_swa",
    compared: &[
        "https://huggingface.co/ibm-granite/granite-swash-2b/tree/af1e3227100b61088eead48389ab5409b5d0e39c",
    ],
    build: |settings, weights| granite::build(settings, weights, true),
    gguf: None,
    pictures: None,
    format: think,
};
