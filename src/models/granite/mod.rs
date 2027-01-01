//! Granite 3 and 4 from IBM.

mod config;

use tokenizer::Tokenizer;

use self::config::{Config, Kind};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::{Format, some_tags, think},
    config::Settings,
    decoder::{FeedForward, Mixer},
    layers::{Attention, Experts, Gated, StateSpace},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "granite",
    compared: &[
        "https://huggingface.co/ibm-granite/granite-4.2-8b/tree/a7042144125ce5ae64f89610e8289647fc000b9a",
        "https://huggingface.co/ibm-granite/granite-4.2-3b/tree/4e9c275e232f10211ec88644d106a1f6a1b60e06",
        "https://huggingface.co/ibm-granite/granite-4.2-30b-fp8/tree/bee6d7463fd7064455f59ac480a3fcdcae5cb801",
        "https://huggingface.co/ibm-granite/granite-4.1-8b/tree/1504002f650e656a0a3789d99574df12e3e94ed0",
        "https://huggingface.co/ibm-granite/granite-4.1-3b/tree/c0650403e44e78ec0262dab1c90914c65b196c4e",
        "https://huggingface.co/ibm-granite/granite-4.1-30b-fp8/tree/aa99937ea2b8acf605601a0789ad2daea26b4c7e",
        "https://huggingface.co/ibm-granite/granite-3.3-8b-instruct/tree/51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
        "https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/tree/707f574c62054322f6b5b04b6d075f0a8f05e0f0",
        "https://huggingface.co/ibm-granite/granite-3.2-8b-instruct/tree/610d8c6ee9c84ce51f6dfd7bc5c0215d95d49695",
        "https://huggingface.co/ibm-granite/granite-3.2-2b-instruct/tree/641593c3b25bec0b1efe9f0f7d7a67f7243f86a3",
    ],
    build: |settings, weights| build(settings, weights, false),
    gguf: Some(Names {
        arch: &["granite"],
        parts: &[],
        is_turned: true,
    }),
    pictures: None,
    format: reasoning,
};

/// How Granite 3.2 and 3.3 write their reasoning. Later ones have tokens for it.
const THINK: &[[&str; 2]] = &[
    ["<think>", "</think>"],
    ["Here is my thought process:", "Here is my response:"],
];

fn reasoning(tokenizer: &Tokenizer) -> Box<dyn Format> {
    match tokenizer.token_to_id("<think>") {
        Some(_) => think(tokenizer),
        None => some_tags(THINK, ["<response>", "</response>"]),
    }
}

/// Builds any Granite model. With `sinks`, attention can also go nowhere.
pub(super) fn build(settings: Settings, weights: &Weights, sinks: bool) -> Result<Decoder> {
    let config = Config::read(settings, sinks, weights.device())?;
    let hidden = config.sizes.hidden;
    Decoder::build(&config.sizes, weights, |index, name| {
        let mixer: Box<dyn Mixer> = match (config.kinds[index], &config.state_space) {
            (Kind::StateSpace, Some(state_space)) => {
                let name = format!("{name}.mamba");
                Box::new(StateSpace::open(weights, &name, state_space.clone())?)
            }
            (kind, _) => {
                let mut attention = config.attention.clone();
                if let Kind::Attention(window) = kind {
                    attention.window = window;
                }
                if !config.has_rope[index] {
                    attention.rope = None;
                }
                let name = format!("{name}.self_attn");
                Box::new(Attention::open(weights, &name, attention)?)
            }
        };
        let part = if config.joined { "shared_mlp" } else { "mlp" };
        let part = format!("{name}.{part}");
        // GGUF files always have two matrices.
        let gated = if config.joined && !weights.is_gguf() {
            let names = [
                format!("{part}.input_linear"),
                format!("{part}.output_linear"),
            ];
            Gated::open_joined(
                weights,
                names.each_ref().map(|n| &**n),
                hidden,
                config.inner,
            )?
        } else {
            Gated::open(weights, &part, hidden, config.inner)?
        };
        let feed_forward: Box<dyn FeedForward> = match &config.experts {
            Some(experts) => {
                let name = format!("{name}.block_sparse_moe");
                Box::new(Experts::open_joined(weights, &name, experts, Some(gated))?)
            }
            None => Box::new(gated),
        };
        Ok((mixer, feed_forward))
    })
}
