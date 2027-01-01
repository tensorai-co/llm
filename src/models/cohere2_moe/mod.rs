//! North and Command A+ from Cohere: the layers of Command A, with experts.

mod config;

use nn::{Tensor, add, affine};

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::between_with_text,
    config::Settings,
    decoder::FeedForward,
    layers::{Attention, Experts, Gated, SideBySide},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "cohere2_moe",
    compared: &[
        "https://huggingface.co/CohereLabs/North-Mini-Code-1.0-fp8/tree/736dde3c255d7726551e6e12af59967f08a20eb6",
    ],
    build,
    gguf: None,
    pictures: None,
    format: |tokenizer| {
        let think = ["<|START_THINKING|>", "<|END_THINKING|>"];
        between_with_text(tokenizer, think, ["<|START_TEXT|>", "<|END_TEXT|>"])
    },
};

/// Experts, and one that every position uses. Both count the same.
struct Average {
    experts: Experts,
    shared: Gated,
    factor: f32,
}

impl FeedForward for Average {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let both = add(&self.experts.forward(x)?, &self.shared.forward(x)?)?;
        affine(&both, self.factor, 0.0)
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let mlp = format!("{name}.mlp");
        let feed_forward: Box<dyn FeedForward> = match config.shared {
            _ if !config.has_experts[index] => {
                Box::new(Gated::open(weights, &mlp, sizes.hidden, config.inner)?)
            }
            None => Box::new(Experts::open(weights, &mlp, &config.experts)?),
            Some((inner, is_average)) => Box::new(Average {
                experts: Experts::open(weights, &mlp, &config.experts)?,
                shared: Gated::open(
                    weights,
                    &format!("{mlp}.shared_experts"),
                    sizes.hidden,
                    inner,
                )?,
                factor: if is_average { 0.5 } else { 1.0 },
            }),
        };
        Ok(Box::new(SideBySide {
            norm: weights.norm(&format!("{name}.input_layernorm"), sizes.hidden, sizes.norm)?,
            attention: Attention::open(weights, &format!("{name}.self_attn"), attention)?,
            feed_forward,
        }))
    })
}
