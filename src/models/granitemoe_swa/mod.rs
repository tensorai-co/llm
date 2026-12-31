//! Granite Swash from IBM, with experts.

use super::{ModelKind, granite};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "granitemoe_swa",
    compared: &[
        "https://huggingface.co/ibm-granite/granite-swash-3b-a600m/tree/568a94fcfeff42a8cab9ee2ffea89fde12071282",
    ],
    build: |settings, weights| granite::build(settings, weights, true),
    gguf: None,
    pictures: None,
    format: think,
};
