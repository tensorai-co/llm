//! Qwen4 from Alibaba. Several streams go from layer to layer, most layers use linear
//! attention, and the others look only at the parts of a long text that an index finds. A large
//! table knows something about each group of tokens.

mod config;
mod index;
mod streams;
mod words;

use nn::{Tensor, add};

use self::{
    config::Config,
    index::Index,
    streams::Streams,
    words::{Tokens, Words},
};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Experts, GatedDelta},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "qwen4_moe",
    compared: &[
        "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e",
    ],
    build,
    gguf: None,
    pictures: Some(super::qwen3_5::vision::PICTURES),
    format: think,
};

enum Look {
    Linear(Box<GatedDelta>),
    /// At what the index finds
    Chosen(Box<(Attention, Index)>),
}

struct Qwen {
    look: Look,
    experts: Experts,
    /// For each part
    streams: [Streams; 2],
    words: Option<Words>,
    /// How many streams the first layer makes
    start: Option<usize>,
    /// The last layer puts them together.
    end: Option<Streams>,
}

impl Layer for Qwen {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let mut all = x.tensor()?;
        if let Some(count) = self.start {
            let &[rows, hidden] = all.shape() else {
                unreachable!("the embedding gives a row for each token");
            };
            let same = Tensor::zeros([1, count, 1], all.dtype(), all.device())?;
            all = add(&all.reshape([rows, 1, hidden])?, &same)?;
            all = all.reshape([rows, count * hidden])?;
        }
        let caches = &step.caches[index];
        if let (Some(words), Some(tokens), Some(cache)) = (&self.words, step.extra, caches.last()) {
            all = words.forward(&all, tokens, step.pages, cache)?;
        }
        let all = self.streams[0].run(&all, |x| match &self.look {
            Look::Linear(layer) => layer.forward(x, step.pages, &caches[0]),
            Look::Chosen(both) => {
                let (attention, index) = &**both;
                let chosen = index.choose(x, step.pages, &caches[1..])?;
                attention.forward_chosen(x, step.pages, &caches[0], chosen)
            }
        })?;
        let all = self.streams[1].run(&all, |x| self.experts.forward(x))?;
        Ok(match &self.end {
            Some(end) => end.together(&all)?,
            None => all,
        }
        .into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let mut caches = match &self.look {
            Look::Linear(layer) => vec![layer.cache(room)?],
            Look::Chosen(both) => {
                let mut caches = vec![both.0.cache(room)?];
                caches.extend(both.1.cache(room)?);
                caches
            }
        };
        let words = self.words.as_ref().map(|words| words.cache(room));
        caches.extend(words.transpose()?);
        Ok(caches)
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.ignore_parts(&["model.visual.", "mtp."]);
    weights.leave_in_files(".ngram_embedding.");
    let sizes = &config.sizes;
    let both = (sizes.hidden, sizes.norm);
    let decoder = Decoder::build_layers(sizes, weights, |index, layer| {
        let name = |part: &str| format!("{layer}.{part}");
        let look = if config.is_linear[index] {
            let linear = config.linear.clone();
            Look::Linear(Box::new(GatedDelta::open(
                weights,
                &name("linear_attn"),
                linear,
            )?))
        } else {
            let attention = config.attention.clone();
            let attention = Attention::open(weights, &name("self_attn"), attention)?;
            let index = name("self_attn.indexer");
            let index = Index::open(weights, &index, config.index, both, &config.rope)?;
            Look::Chosen(Box::new((attention, index)))
        };
        let streams = |part| Streams::open(weights, &name(part), config.streams, both, false);
        let end = || {
            let name = "model.hyper_connection_mixer";
            Streams::open(weights, name, config.streams, both, true)
        };
        let words = || {
            Words::open(
                weights,
                &name("ple"),
                config.words,
                config.streams.count,
                both,
            )
        };
        let has_words = config.with_words.contains(&index);
        Ok(Box::new(Qwen {
            look,
            experts: Experts::open(weights, &name("mlp"), &config.experts)?,
            streams: [
                streams("attn_hyper_connection")?,
                streams("mlp_hyper_connection")?,
            ],
            words: has_words.then(words).transpose()?,
            start: (index == 0).then_some(config.streams.count),
            end: (index + 1 == sizes.layers).then(end).transpose()?,
        }))
    })?;
    Ok(decoder.with_extra(Tokens))
}
