//! Raon 1 nano from KRAFTON. Most layers use linear attention, and several streams go from layer
//! to layer.

mod config;
mod streams;

use nn::{DType, RmsNorm, Tensor, add, affine, mean};

use self::{config::Config, streams::Streams};
use super::{
    ModelKind,
    gemma4::{AddExtra, PerLayer},
};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{DeltaAttention, Experts, Gated, LatentAttention},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "raon1_nano",
    compared: &[
        "https://huggingface.co/KRAFTON/Raon-1-nano/tree/b2ad9e4ba2e3462e903b9b60cb2068c5ecd63bbb",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

struct Raon {
    mixer: Box<dyn Mixer>,
    second: Box<dyn FeedForward>,
    /// Added to what the second part gives
    effort: Option<Tensor>,
    /// Before each part
    norms: [RmsNorm; 2],
    /// For each part
    streams: [Streams; 2],
    extra: Option<AddExtra>,
    /// How many streams the first layer makes
    start: Option<usize>,
    /// Whether this is the last layer, which puts them together
    is_last: bool,
}

/// The mean of all streams
fn together(all: &Tensor) -> nn::Result<Tensor> {
    mean(&all.cast(DType::F32)?, 1)?.cast(all.dtype())
}

impl Layer for Raon {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let mut all = x.tensor()?;
        if let Some(count) = self.start {
            let &[rows, hidden] = all.shape() else {
                unreachable!("the embedding gives a row for each token");
            };
            let same = Tensor::zeros([1, count, 1], all.dtype(), all.device())?;
            all = add(&all.reshape([rows, 1, hidden])?, &same)?;
        }
        let [before_mixer, before_second] = &self.norms;
        let cache = &step.caches[index][0];
        let all = self.streams[0].run(&all, |x| {
            self.mixer
                .forward(&before_mixer.forward(x)?, step.pages, cache)
        })?;
        let mut all = self.streams[1].run(&all, |x| {
            let y = self.second.forward(&before_second.forward(x)?)?;
            match &self.effort {
                Some(effort) => add(&y.cast(DType::F32)?, effort)?.cast(y.dtype()),
                None => Ok(y),
            }
        })?;
        if let (Some(add_extra), Some(extra)) = (&self.extra, step.extra) {
            let x = together(&all)?;
            let more = add_extra.of_layer(&x, index, extra)?;
            all = add(&all, &more.reshape([x.shape()[0], 1, x.shape()[1]])?)?;
        }
        Ok(if self.is_last { together(&all)? } else { all }.into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![self.mixer.cache(room)?])
    }
}

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings)?;
    weights.rename(&[
        (".phi_pre.weight", ".phi_pre"),
        (".phi_post.weight", ".phi_post"),
        (".phi_z.weight", ".phi_z"),
        (".w_proj.", ".rda_w_proj."),
        (".mlp.experts.", ".moe.experts."),
        (".mlp.shared_experts.", ".moe.shared_experts."),
        (".mlp.gate.", ".moe.gate."),
        ("embed_tokens_per_layer.weight", "per_layer_inputs.table"),
        (
            "per_layer_model_projection.weight",
            "per_layer_inputs.embedding_projection",
        ),
        (
            "per_layer_projection_norm.",
            "per_layer_inputs.projection_norm.",
        ),
        ("per_layer_input_gate.weight", "per_layer_input_gate.gate"),
        (
            "per_layer_projection.weight",
            "per_layer_input_gate.projection",
        ),
        (
            "post_per_layer_input_norm.",
            "per_layer_input_gate.output_norm.",
        ),
    ]);
    let sizes = &config.sizes;
    let hidden = sizes.hidden;
    let decoder = Decoder::build_layers(sizes, weights, |index, layer| {
        let name = |part: &str| format!("{layer}.{part}");
        let mixer: Box<dyn Mixer> = if config.is_linear[index] {
            Box::new(DeltaAttention::open(
                weights,
                &name("self_attn"),
                config.linear,
            )?)
        } else {
            let attention = config.attention.clone();
            Box::new(LatentAttention::open(
                weights,
                &name("self_attn"),
                attention,
            )?)
        };
        let norm = |part| weights.rms_norm(&name(part), hidden, sizes.norm);
        let streams = |part| Streams::open(weights, &name(part), config.streams, hidden);
        let experts = config.experts.as_ref();
        let second: Box<dyn FeedForward> = match experts.filter(|(_, first)| index >= *first) {
            Some((experts, _)) => {
                let experts = Experts::open(weights, &name("mlp"), experts)?;
                Box::new(experts.activation(config.activation))
            }
            None => {
                let gated = Gated::open(weights, &name("mlp"), hidden, config.inner)?;
                Box::new(gated.activation(config.activation))
            }
        };
        let effort = config.effort.as_ref();
        let effort = effort.filter(|(layers, _)| layers.contains(&index));
        let effort = effort.map(|(_, much)| -> Result<Tensor> {
            let name = name("moe.reasoning_effort_steering");
            let values = weights.tensor_as(&name, &[hidden], DType::F32)?;
            Ok(affine(&values, *much, 0.0)?)
        });
        let extra = config.extra;
        let extra = extra.map(|size| AddExtra::open(weights, layer, sizes, size));
        Ok(Box::new(Raon {
            mixer,
            second,
            effort: effort.transpose()?,
            norms: [norm("input_layernorm")?, norm("post_attention_layernorm")?],
            streams: [streams("self_attn_raon_mhc")?, streams("mlp_raon_mhc")?],
            extra: extra.transpose()?,
            start: (index == 0).then_some(config.streams.count),
            is_last: index + 1 == sizes.layers,
        }))
    })?;
    Ok(match config.extra {
        Some(size) => {
            let extra = PerLayer::open(weights, sizes, size)?;
            decoder.with_extra(extra.without_factor())
        }
        None => decoder,
    })
}
