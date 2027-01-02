//! Nanbeige 4.2 and later. All layers run several times.

mod config;

use std::sync::Arc;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{AnyNorm, BEFORE, Common, Layer, LayerCache, Parts, Room, Step, Sum},
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "nanbeige",
    compared: &[
        "https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "https://huggingface.co/Nanbeige/Nanbeige4.2-3B/tree/b82e54bd609793562a75cbf9337970a93369eab5",
    ],
    build,
    gguf: Some(Names {
        arch: &["nanbeige"],
        parts: &[],
        is_turned: true,
    }),
    pictures: None,
    format: think,
};

/// One time that a layer runs
struct Pass {
    layer: Arc<Common>,
    /// The last norm of the model, if everything starts again with this layer
    norm: Option<Arc<AnyNorm>>,
}

impl Layer for Pass {
    fn forward(&self, mut x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        if let Some(norm) = &self.norm {
            x = norm.sum(x)?.1.into();
        }
        self.layer.forward(x, index, step)
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        self.layer.cache(room)
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    let count = sizes.layers;
    let places = weights.spread(count, None)?;
    let open = |index: usize| -> Result<_> {
        weights.go_to(places[index]);
        let name = format!("model.layers.{index}");
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let gated = Gated::open(weights, &format!("{name}.mlp"), sizes.hidden, config.inner)?;
        let parts: Parts = (Box::new(attention), Box::new(gated));
        Ok(Arc::new(Common::open(
            weights, &name, sizes, &BEFORE, parts,
        )?))
    };
    let layers: Vec<_> = (0..count).map(open).collect::<Result<_>>()?;
    // It comes before the first layer of each pass.
    weights.go_to(places[0]);
    let norm = Arc::new(weights.norm("model.norm", sizes.hidden, sizes.norm)?);
    // Each pass needs a cache of its own.
    config.sizes.layers = count * config.times;
    weights.go_to(0);
    Decoder::build_layers(&config.sizes, weights, |index, _| {
        weights.go_to(places[index % count]);
        let starts_again = index > 0 && index.is_multiple_of(count);
        Ok(Box::new(Pass {
            layer: layers[index % count].clone(),
            norm: starts_again.then(|| norm.clone()),
        }))
    })
}
