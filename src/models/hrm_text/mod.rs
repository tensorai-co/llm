//! HRM-Text from Sapient Intelligence. It has two stacks of layers, a slow and a fast one, which
//! run several times in turns.

mod config;

use std::sync::Arc;

use nn::{Tensor, add};

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AnyNorm, FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "hrm_text",
    compared: &[
        "https://huggingface.co/sapientinc/HRM-Text-1B/tree/22097cbcecdd1301afe30a19a3ee61b96a9863e5",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

struct Hrm {
    /// For both parts. It has no weights.
    norm: AnyNorm,
    attention: Attention,
    feed_forward: Gated,
}

impl Hrm {
    fn open(weights: &Weights, name: &str, config: &Config) -> Result<Self> {
        let hidden = config.sizes.hidden;
        let part = |part: &str| format!("{name}.mlp.{part}_proj");
        let gated = [&*part("gate_up"), &*part("down")];
        Ok(Self {
            norm: weights.norm("", hidden, config.sizes.norm)?,
            attention: Attention::open(weights, &format!("{name}.attn"), config.attention.clone())?,
            feed_forward: Gated::open_joined(weights, gated, hidden, config.inner)?,
        })
    }
}

/// What happens before the first layer of a stack
#[derive(Clone)]
enum Start {
    /// The fast stack begins with this, and with the embedding.
    First(Tensor),
    /// The same stack runs once more.
    Again,
    /// Now it is the turn of the other one.
    Other,
}

/// One time that a layer runs
struct Pass {
    layer: Arc<Hrm>,
    start: Option<Start>,
}

impl Layer for Pass {
    fn forward(&self, mut x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let layer = &self.layer;
        // A stack gets what both have given last. What the other one gave is in `left`.
        match &self.start {
            None => {}
            Some(Start::First(fast)) => {
                let now = x.tensor()?;
                x = add(&now, fast)?.into();
                step.left.replace(Some(now));
            }
            Some(start) => {
                let (_, now) = layer.norm.sum(x)?;
                let left = step.left.take();
                x = match &left {
                    Some(left) => add(&now, left)?.into(),
                    None => now.clone().into(),
                };
                let is_same = matches!(start, Start::Again);
                step.left.replace(if is_same { left } else { Some(now) });
            }
        }
        let cache = &step.caches[index][0];
        let (x, y) = layer.norm.sum(x)?;
        let attention = &layer.attention;
        let y = attention.forward_ahead(&y, step.pages, cache, step.ahead)?;
        let (x, y) = layer.norm.sum(Sum::new(x, y))?;
        Ok(Sum::new(x, layer.feed_forward.forward(&y)?))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![self.layer.attention.cache(room)?])
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = Config::read(settings, weights.device())?;
    let stack = |name: &str| -> Result<Vec<_>> {
        let name = |index| format!("model.{name}_module.layers.{index}");
        let open = |index| Hrm::open(weights, &name(index), &config).map(Arc::new);
        (0..config.stack).map(open).collect()
    };
    let (slow, fast) = (stack("H")?, stack("L")?);
    let first = weights.tensor("model.z_L_init", &[config.sizes.hidden])?;

    let [turns, times] = config.cycles;
    let mut passes = Vec::new();
    for turn in 0..turns {
        for time in 0..=times {
            let layers = if time < times { &fast } else { &slow };
            let start = match (turn, time) {
                (0, 0) => Start::First(first.clone()),
                (_, 0) => Start::Other,
                _ if time < times => Start::Again,
                _ => Start::Other,
            };
            let starts = std::iter::once(Some(start)).chain(std::iter::repeat(None));
            passes.extend(layers.iter().cloned().zip(starts));
        }
    }
    // Each pass needs a cache of its own.
    config.sizes.layers = passes.len();
    let decoder = Decoder::build_layers(&config.sizes, weights, |index, _| {
        let (layer, start) = passes[index].clone();
        Ok(Box::new(Pass { layer, start }))
    })?;
    Ok(match config.reads_ahead {
        true => decoder.that_reads_ahead(),
        false => decoder,
    })
}
