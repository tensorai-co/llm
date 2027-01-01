use nn::{DType, Pages, RmsNorm, Tensor, add, affine, mul};

use super::{
    config::{ATTENTION_EVERY, Config},
    route::{ROLES, Route, sources},
};
use crate::{
    Result,
    decoder::{FeedForward, LayerCache, Mixer, Room},
    layers::{Gated, GatedDelta, LatentAttention},
    weights::Weights,
};

enum First {
    Attention(Box<LatentAttention>),
    Delta(Box<GatedDelta>),
}

struct Layer {
    norm: RmsNorm,
    first: First,
    after_first: RmsNorm,
    second_norm: RmsNorm,
    second: Gated,
    after_second: RmsNorm,
    /// Makes the rows for the next layer
    route: Route,
    /// The same with results of other stacks
    others: Vec<Route>,
    /// For concepts that are added to all rows
    concept: Option<RmsNorm>,
}

impl Layer {
    fn open(
        weights: &Weights,
        stage: &str,
        index: usize,
        config: &Config,
        others: &[usize],
    ) -> Result<Self> {
        let (hidden, norm) = (config.sizes.hidden, config.norm);
        let name = |part: &str| format!("model.{stage}.layers.{index}.{part}");
        let open_norm = |part| weights.rms_norm(&name(part), hidden, norm);
        let first = if (index + 1).is_multiple_of(ATTENTION_EVERY) {
            let config = config.attention.clone();
            First::Attention(LatentAttention::open(weights, &name("attention"), config)?.into())
        } else {
            let config = config.gated_delta.clone();
            First::Delta(GatedDelta::open(weights, &name("attention"), config)?.into())
        };
        let is_last = layers_of(config, stage) == index + 1;
        let shape = [if is_last { 1 } else { ROLES }, 2 + index / config.block];
        let route = format!("model.mudd.routes.{stage}.{index}");
        let open_other = |(group, &count): (usize, &usize)| {
            let name = format!("model.{stage}.cross_route_groups.{group}.{index}");
            Route::open_cross(weights, &name, hidden, count, norm)
        };
        let concept = || -> Result<_> {
            let name = format!("model.{stage}.concept_routes.{index}");
            let exact =
                |part: &str| weights.tensor_as(&format!("{name}.{part}"), &[hidden], DType::F32);
            let norm = config.concept_norm;
            let scale = affine(&exact("norm.weight")?, 1.0, norm.offset)?;
            Ok(RmsNorm::new(mul(&scale, &exact("final_diag")?)?, norm.eps))
        };
        let gated = [&*name("fc1"), &*name("fc2")];
        Ok(Self {
            norm: open_norm("input_norm")?,
            first,
            after_first: open_norm("self_attn_output_norm")?,
            second_norm: open_norm("post_norm")?,
            second: Gated::open_joined(weights, gated, hidden, config.inner)?,
            after_second: open_norm("mlp_output_norm")?,
            route: Route::open(weights, &route, hidden, shape, norm)?,
            others: others
                .iter()
                .enumerate()
                .map(open_other)
                .collect::<Result<_>>()?,
            concept: (stage == "decoder").then(concept).transpose()?,
        })
    }

    /// `rows` is `[tokens, ROLES, hidden]`.
    fn forward(&self, rows: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let [tokens, _, hidden] = *rows.shape() else {
            unreachable!("there is a row for each role")
        };
        let inputs = self.norm.forward(&rows.slice(1, 0..ROLES - 1)?)?;
        let row = |x: &Tensor, role: usize| x.slice(1, role..role + 1)?.reshape([tokens, hidden]);
        let (q, k) = (row(&inputs, 0)?, row(&inputs, 1)?);
        let y = match &self.first {
            First::Attention(attention) => attention.forward_both(&q, &k, pages, cache)?,
            First::Delta(delta) => delta.forward_each([&q, &k, &row(&inputs, 2)?], pages, cache)?,
        };
        let x = add(&row(rows, ROLES - 1)?, &self.after_first.forward(&y)?)?;
        let y = self.second.forward(&self.second_norm.forward(&x)?)?;
        add(&x, &self.after_second.forward(&y)?)
    }
}

/// How many layers this stack has
fn layers_of(config: &Config, stage: &str) -> usize {
    let [first, second, third] = config.stacks;
    match stage {
        "encoder" => first,
        "predictor" => second,
        _ => third,
    }
}

/// Some layers, and how their results go to later ones
pub(super) struct Stack {
    layers: Vec<Layer>,
    block: usize,
    eps: f32,
}

impl Stack {
    /// `others` has the number of results that come from each of the other stacks.
    pub fn open(weights: &Weights, stage: &str, config: &Config, others: &[usize]) -> Result<Self> {
        let layers = 0..layers_of(config, stage);
        let open = |index| Layer::open(weights, stage, index, config, others);
        Ok(Self {
            layers: layers.map(open).collect::<Result<_>>()?,
            block: config.block,
            eps: config.norm.eps,
        })
    }

    /// Also returns what other stacks can read: what comes in, and the results of the last
    /// layer of each block. `others` is from [`sources`].
    pub fn forward(
        &self,
        x: &Tensor,
        others: &[&Tensor],
        concept: Option<&Tensor>,
        pages: &Pages,
        caches: &[LayerCache],
    ) -> nn::Result<(Tensor, Vec<Tensor>)> {
        let [tokens, hidden] = *x.shape() else {
            unreachable!("there is a row for each token")
        };
        let for_all = |x: &Tensor| x.reshape([tokens, 1, hidden]);
        let same = Tensor::zeros([1, ROLES, 1], x.dtype(), x.device())?;
        let mut rows = add(&for_all(x)?, &same)?;
        let mut kept = vec![x.clone()];
        for (index, (layer, cache)) in self.layers.iter().zip(caches).enumerate() {
            let x = layer.forward(&rows, pages, cache)?;
            kept.push(x.clone());
            rows = add(
                &for_all(&x)?,
                &layer.route.forward(&x, &sources(&kept, self.eps)?)?,
            )?;
            for (route, other) in layer.others.iter().zip(others) {
                rows = add(&rows, &route.forward(&x, other)?)?;
            }
            if let (Some(norm), Some(concept)) = (&layer.concept, concept) {
                rows = add(&rows, &for_all(&norm.forward(concept)?)?)?;
            }
            if !(index + 1).is_multiple_of(self.block) {
                kept.pop();
            }
        }
        // After the last layer, all rows can be the same.
        let roles = rows.shape()[1];
        let last = rows.slice(1, roles - 1..roles)?;
        Ok((last.reshape([tokens, hidden])?, kept))
    }

    pub fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let cache = |layer: &Layer| match &layer.first {
            First::Attention(attention) => attention.cache(room),
            First::Delta(delta) => delta.cache(room),
        };
        self.layers.iter().map(cache).collect()
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }
}
