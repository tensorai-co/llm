//! Nemotron Labs Dory from NVIDIA. Its layers in the middle run several times.

mod config;

use std::sync::Arc;

use nn::{DType, RmsNorm, Tensor, add, affine, mul, sub};

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "dory",
    compared: &[
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/ee517dd388a9b348890ae1e00dacc5eb4d0c750d",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

/// A layer where everything between the parts has the length 1. Each part says where to go,
/// and the layer goes a part of the way.
struct Dory {
    norm: RmsNorm,
    attention: Attention,
    feed_forward: Gated,
    /// How far each value goes, for both parts
    rates: [Tensor; 2],
}

impl Dory {
    fn open(weights: &Weights, index: usize, config: &Config) -> Result<Self> {
        // The files count both parts of a layer.
        let layers = [2 * index, 2 * index + 1].map(|n| format!("backbone.layers.{n}"));
        let [attention, feed_forward] = layers.each_ref().map(|layer| format!("{layer}.mixer"));
        let (sizes, inner) = (&config.sizes, config.inner);
        let results = sizes.heads * sizes.head_dim;
        let numbers = |name: &str, size, factor| -> Result<Tensor> {
            let values = weights.tensor_as(name, &[size], DType::F32)?;
            Ok(affine(&values, factor, 0.0)?)
        };

        let gate = numbers(&format!("{attention}.s_gate"), results, config.gate_factor)?;
        let gate = mul(&gate, &gate)?.to_vec::<f32>()?;
        weights.multiply_rows(&format!("{attention}.g_proj"), gate);
        for part in ["gate", "up"] {
            let factor = (sizes.hidden as f32).sqrt();
            let factors = numbers(&format!("{feed_forward}.suv_{part}"), inner, factor)?;
            let layer = format!("{feed_forward}.{part}_proj");
            weights.multiply_rows(&layer, factors.to_vec::<f32>()?);
        }
        let rate = |name: String| -> Result<Tensor> {
            let rate = numbers(&name, sizes.hidden, config.rate_factor)?;
            let rate: Vec<_> = rate.to_vec::<f32>()?.iter().map(|x| x.abs()).collect();
            let rate = Tensor::from_slice(&rate, [rate.len()], weights.device())?;
            Ok(rate.cast(weights.dtype())?)
        };
        let settings = config.attention[index].clone();
        let gated = Gated::open(weights, &feed_forward, sizes.hidden, inner)?;
        Ok(Self {
            norm: weights.rms_norm("", sizes.hidden, sizes.norm)?,
            attention: Attention::open(weights, &attention, settings)?,
            feed_forward: gated.norm(weights.rms_norm("", inner, sizes.norm)?),
            rates: [
                rate(format!("{}.attn_alpha", layers[0]))?,
                rate(format!("{}.mlp_alpha", layers[1]))?,
            ],
        })
    }

    /// Runs one part, and goes a part of the way to what it gives.
    fn go(
        &self,
        x: Sum,
        rate: &Tensor,
        part: impl Fn(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Sum> {
        let (_, x) = x.normalized(&self.norm)?;
        let y = self.norm.forward(&part(&x)?)?;
        let way = mul(&sub(&y, &x)?, rate)?;
        Ok(Sum::new(x, way))
    }
}

/// One time that a layer runs
struct Pass {
    layer: Arc<Dory>,
    /// Whether this is the start of the part that runs several times, and of the first time
    starts: Option<bool>,
}

impl Layer for Pass {
    fn forward(&self, mut x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let layer = &self.layer;
        if let Some(is_first) = self.starts {
            // Each time starts with what the first one started with.
            let (_, now) = x.normalized(&layer.norm)?;
            if is_first {
                step.left.replace(Some(now.clone()));
            }
            let start = step.left.borrow();
            x = match &*start {
                Some(start) => add(&now, start)?.into(),
                None => now.into(),
            };
        }
        let cache = &step.caches[index][0];
        let x = layer.go(x, &layer.rates[0], |x| {
            layer.attention.forward(x, step.pages, cache)
        })?;
        layer.go(x, &layer.rates[1], |x| layer.feed_forward.forward(x))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![self.layer.attention.cache(room)?])
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = Config::read(settings, weights.device())?;
    weights.rename(&[
        ("model.embed_tokens.", "backbone.embeddings."),
        (".q_factors", ".sqk"),
    ]);
    let vocabulary = config.sizes.vocabulary;
    let factors = weights.tensor_as("lm_head.logit_scale", &[vocabulary], DType::F32)?;
    let factors = affine(&factors, config.score_factor, 0.0)?;
    weights.multiply_rows("lm_head", factors.to_vec::<f32>()?);

    let layers = 0..config.sizes.layers;
    let open = |index| Dory::open(weights, index, &config).map(Arc::new);
    let layers: Vec<_> = layers.map(open).collect::<Result<_>>()?;
    let passes = config.passes();
    // Each pass needs a cache of its own.
    config.sizes.layers = passes.len();
    Decoder::build_layers(&config.sizes, weights, |index, _| {
        let (number, starts) = passes[index];
        let layer = layers[number].clone();
        Ok(Box::new(Pass { layer, starts }))
    })
}
