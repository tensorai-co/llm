//! MiniCPM4 from OpenBMB.

mod config;

pub(super) use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "minicpm",
    compared: &[
        "https://huggingface.co/openbmb/MiniCPM4.1-8B/tree/3a8dfed9c79a45e07dbff95bcd49d792343fa1a3",
        "https://huggingface.co/openbmb/MiniCPM4-8B/tree/bb2ae14cf59d4ca769c4e42ece54cc3b82a58ef7",
        "https://huggingface.co/openbmb/MiniCPM4-0.5B/tree/5253c7fcc5e29e1cf3eacb59a58adf1ba4df8630",
    ],
    build,
    gguf: Some(Names {
        arch: &["minicpm"],
        parts: &[],
        is_turned: true,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
