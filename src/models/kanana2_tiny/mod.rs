//! Kanana 2 from Kakao, in the smallest size. Most layers see only a part of the earlier
//! positions.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "kanana2_tiny",
    compared: &[
        "https://huggingface.co/kakaocorp/kanana-2-1.3b-instruct/tree/bf4786aa2a1908adce942d53976270132732f720",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention[index].clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
