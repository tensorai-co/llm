//! Xing 4.0 from China Telecom: the layers of DeepSeek V3, with several streams that go from
//! layer to layer.

mod streams;

use nn::{DType, RmsNorm, Tensor, add, mean};

use self::streams::{Streams, StreamsConfig};
use super::{ModelKind, deepseek_v3::Config};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Experts, LatentAttention},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "xing4_0",
    compared: &[
        "https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B-FP8/tree/163fe4905b568af69fc88c2537157e5072f64116",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

struct Xing {
    attention: LatentAttention,
    feed_forward: Box<dyn FeedForward>,
    /// Before each part
    norms: [RmsNorm; 2],
    /// For each part
    streams: [Streams; 2],
    /// How many streams the first layer makes
    start: Option<usize>,
    /// Whether this is the last layer, which puts them together
    is_last: bool,
}

impl Layer for Xing {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let mut all = x.tensor()?;
        if let Some(count) = self.start {
            let (rows, hidden) = (all.shape()[0], all.shape()[1]);
            let same = Tensor::zeros([1, count, 1], all.dtype(), all.device())?;
            all = add(&all.reshape([rows, 1, hidden])?, &same)?;
        }
        let [before_attention, before_feed_forward] = &self.norms;
        let cache = &step.caches[index][0];
        let all = self.streams[0].run(&all, |x| {
            let x = before_attention.forward(x)?;
            self.attention.forward(&x, step.pages, cache)
        })?;
        let all = self.streams[1].run(&all, |x| {
            self.feed_forward.forward(&before_feed_forward.forward(x)?)
        })?;
        Ok(if self.is_last {
            mean(&all.cast(DType::F32)?, 1)?.cast(all.dtype())?
        } else {
            all
        }
        .into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![self.attention.cache(room)?])
    }
}

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    let streams = StreamsConfig::read(&mut settings)?;
    let config = Config::read(settings, weights.device())?;
    config.ignore_guessing(weights);
    weights.rename(&[(".hc_fn.weight", ".hc_fn")]);
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, layer| {
        let name = |part: &str| format!("{layer}.{part}");
        let norm = |part| weights.rms_norm(&name(part), sizes.hidden, sizes.norm);
        let open = |part| Streams::open(weights, &name(part), streams, sizes);
        let attention = config.attention.clone();
        let (has_experts, inner) = (index >= config.first, config.inner);
        Ok(Box::new(Xing {
            attention: LatentAttention::open(weights, &name("self_attn"), attention)?,
            feed_forward: Experts::open_some(
                weights,
                &name("mlp"),
                has_experts,
                inner,
                &config.experts,
            )?,
            norms: [norm("input_layernorm")?, norm("post_attention_layernorm")?],
            streams: [open("attn_hc")?, open("ffn_hc")?],
            start: (index == 0).then_some(streams.count),
            is_last: index + 1 == sizes.layers,
        }))
    })
}
