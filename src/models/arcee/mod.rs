//! AFM from Arcee.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Between, Plain},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "arcee",
    compared: &[
        "https://huggingface.co/arcee-ai/AFM-4.5B/tree/e84d19711eca5817c1608cb344d931bf05c966dd",
    ],
    build,
    gguf: Some(Names {
        arch: &["arcee"],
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
        let sizes = [config.sizes.hidden, config.inner];
        let plain = Plain::open(weights, &format!("{name}.mlp"), sizes, Between::Squares)?;
        Ok((Box::new(attention), Box::new(plain)))
    })
}
