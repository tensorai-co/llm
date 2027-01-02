use nn::{Linear, Tensor, add};

use super::config::ExpertsConfig;
use crate::{
    Error, Result,
    config::Norm,
    decoder::{AnyNorm, FeedForward},
    layers::{Between, Plain, Router, TwoLayers, limited_squares, share_out},
    weights::{BLOCK, Weights, four_bits},
};

/// Many experts that work with shorter rows, and one for every token. Both get a row of their
/// own.
pub(super) struct Experts {
    router: Router,
    /// To the size of the experts, and back
    outer: [Linear; 2],
    norm: AnyNorm,
    layers: TwoLayers,
    shared: Plain,
    limit: f32,
}

/// A layer of all experts
fn layer(weights: &Weights, name: &str, part: &str, sizes: [usize; 3]) -> Result<nn::Quantized> {
    let [count, out, r#in] = sizes;
    if !r#in.is_multiple_of(BLOCK) {
        let message = format!("the experts cannot be split into blocks of {BLOCK} values");
        return Err(Error::Config(message));
    }
    let names = |end: &str| -> Vec<_> {
        let name = |expert| format!("{name}.experts.{expert}.{part}.{end}");
        (0..count).map(name).collect()
    };
    let codes = weights.all_bytes(&names("weight"), &[out, r#in / 2])?;
    let scales = weights.all_bytes(&names("weight_scale"), &[out, r#in / BLOCK])?;
    four_bits([&codes, &scales], sizes, weights.device(), Ok)
}

impl Experts {
    pub fn open(
        weights: &Weights,
        name: &str,
        config: ExpertsConfig,
        (hidden, norm): (usize, Norm),
        limit: f32,
    ) -> Result<Self> {
        let ExpertsConfig {
            count,
            per_token,
            outer,
            inner,
            shared,
            router,
        } = config;
        let part = |part: &str| format!("{name}.{part}");
        let linear = |name, out, r#in| weights.linear(&part(name), out, r#in, false);
        let sizes = [count, hidden];
        Ok(Self {
            router: Router::open(weights, &part("gate"), sizes, per_token, router)?,
            outer: [
                linear("routed_expert_down_proj", outer, hidden)?,
                linear("routed_expert_up_proj", hidden, outer)?,
            ],
            norm: weights.norm(&part("routed_expert_norm"), outer, norm)?,
            layers: TwoLayers {
                first: layer(weights, name, "w1", [count, inner, outer])?.into(),
                second: layer(weights, name, "w2", [count, outer, inner])?.into(),
                biases: None,
            },
            shared: two_layers(weights, &part("shared_experts"), [hidden, shared], limit)?,
            limit,
        })
    }

    /// `early` is for the experts, and `x` for the one that every token uses.
    pub fn forward(&self, early: &Tensor, x: &Tensor) -> nn::Result<Tensor> {
        let (experts, shares) = self.router.forward(early)?;
        let [down, up] = &self.outer;
        let y = share_out(&down.forward(early)?, &experts, &shares, |x, experts| {
            let between = |x: &Tensor| limited_squares(x, self.limit);
            self.layers.forward(x, experts, between)
        })?;
        add(
            &up.forward(&self.norm.forward(&y)?)?,
            &self.shared.forward(x)?,
        )
    }
}

/// The layers `w1` and `w2`
pub(super) fn two_layers(
    weights: &Weights,
    name: &str,
    [hidden, inner]: [usize; 2],
    limit: f32,
) -> Result<Plain> {
    let up = weights.linear(&format!("{name}.w1"), inner, hidden, false)?;
    let down = weights.linear(&format!("{name}.w2"), hidden, inner, false)?;
    Ok(Plain::new(up, down, Between::LimitedSquares(limit)))
}
