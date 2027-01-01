//! EXAONE 4.0 from LG.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AFTER, Common},
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const GGUF: Names = Names {
    arch: &["exaone4"],
    parts: &[
        ("post_attention_norm", "post_attention_layernorm"),
        ("post_ffw_norm", "post_feedforward_layernorm"),
    ],
    is_turned: false,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "exaone4",
    compared: &[
        "https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B-FP8/tree/6a5e41ceba603b47b593cffa1dae8b70947bc819",
        "https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B/tree/3abf2810673c7c0778df64a73c2d52eab32d91c4",
    ],
    build,
    gguf: Some(GGUF),
    pictures: None,
    format: think,
};

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention[index].clone())?;
        let gated = Gated::open(weights, &format!("{name}.mlp"), sizes.hidden, config.inner)?;
        let parts = (Box::new(attention) as _, Box::new(gated) as _);
        Ok(Box::new(Common::open(weights, name, sizes, &AFTER, parts)?))
    })
}
