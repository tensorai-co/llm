//! Apertus from the Swiss AI Initiative.

mod config;

use tokenizer::Tokenizer;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Error, Result,
    chat::{Format, between_first},
    config::Settings,
    layers::{Attention, Between, Plain},
    weights::{Names, Weights},
};

/// Weights here, and in the files
const NAMES: &[(&str, &str)] = &[
    (".input_layernorm.", ".attention_layernorm."),
    (".post_attention_layernorm.", ".feedforward_layernorm."),
];

pub(super) const GGUF: Names = Names {
    arch: &["apertus"],
    parts: &[
        ("xielu.alpha_p", "mlp.act_fn.alpha_p"),
        ("xielu.alpha_n", "mlp.act_fn.alpha_n"),
        ("xielu.beta", "mlp.act_fn.beta"),
    ],
    is_turned: false,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "apertus",
    compared: &[
        "https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509/tree/0f2767662a013c0fb631079cea883155252bc3b6",
        "https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509/tree/b946d40447b2b597999b9c86d44bee0b452c919f",
        "https://huggingface.co/swiss-ai/Apertus-v1.1-1.5B-Instruct/tree/9e9d01154446a645d30f04174cf1515a38058be7",
        "https://huggingface.co/swiss-ai/Apertus-v1.1-4B-Instruct/tree/0d004ae50a03fda815ff7a091a89ab0baec94f3d",
        "https://huggingface.co/swiss-ai/Apertus-v1.1-0.5B-Instruct/tree/a140fd61fb57422c36a26301caea17edee799874",
    ],
    build,
    gguf: Some(GGUF),
    pictures: None,
    format: reasoning,
};

/// Apertus 1.1 has no names for its tokens.
const THINK: &[[&str; 2]] = &[
    ["<|inner_prefix|>", "<|inner_suffix|>"],
    ["<SPECIAL_69>", "<SPECIAL_70>"],
];

pub(super) fn reasoning(tokenizer: &Tokenizer) -> Box<dyn Format> {
    between_first(tokenizer, THINK)
}

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(NAMES);
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let sizes = [config.sizes.hidden, config.inner];
        let plain = Plain::open(weights, &mlp, sizes, activation(weights, &mlp)?)?;
        Ok((Box::new(attention), Box::new(plain)))
    })
}

/// Each layer has learned how much its activation bends.
fn activation(weights: &Weights, mlp: &str) -> Result<Between> {
    const HALF: f32 = 0.5;
    let number = |part| weights.number(&format!("{mlp}.act_fn.{part}"));
    let softplus = |x: f32| x.max(0.0) + (-x.abs()).exp().ln_1p();
    if number("beta")? != HALF {
        let message = format!("`{mlp}.act_fn.beta` has to be {HALF}");
        return Err(Error::Weight(message));
    }
    // Only for exact calculations close to 0
    weights.ignore(&format!("{mlp}.act_fn.eps"));
    let negative = HALF + softplus(number("alpha_n")?);
    Ok(Between::Xielu(softplus(number("alpha_p")?), negative))
}
