//! Llama 1 to 3 from Meta. Many other publishers use the same layout.

mod config;

use self::config::Config;
use crate::{
    Decoder, Result,
    config::Settings,
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |_, name| {
        // Old files have it, but it follows from the settings.
        weights.ignore(&format!("{name}.self_attn.rotary_emb.inv_freq"));
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
