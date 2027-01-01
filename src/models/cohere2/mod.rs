//! Command A and Tiny Aya from Cohere. Most layers see only a part of the earlier positions.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Gated, SideBySide},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "cohere2",
    compared: &[
        "https://huggingface.co/1-800-LLMs/tiny-aya-global/tree/6ca951521be5148dec4e679f7cab4aca5362c523",
    ],
    build,
    gguf: Some(Names {
        arch: &["cohere2"],
        parts: &[],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let mlp = format!("{name}.mlp");
        Ok(Box::new(SideBySide {
            norm: weights.norm(&format!("{name}.input_layernorm"), sizes.hidden, sizes.norm)?,
            attention: Attention::open(weights, &format!("{name}.self_attn"), attention)?,
            feed_forward: Box::new(Gated::open(weights, &mlp, sizes.hidden, config.inner)?),
        }))
    })
}
