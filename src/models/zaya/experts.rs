use std::cell::RefCell;

use nn::{DType, Linear, RmsNorm, Tensor, add, embedding, gather, gelu, mul, softmax, top_k};

use super::config::Config;
use crate::{
    Result,
    layers::{Activation, TwoLayers, share_out},
    weights::Weights,
};

/// Experts of which each position uses one, or none.
///
/// Several small layers choose it. What the first one gives also goes to the same place in the
/// next layer of the model.
pub(super) struct Experts {
    first: Linear,
    /// For what the layer before had here
    before: Option<Tensor>,
    norm: RmsNorm,
    middle: [Linear; 2],
    /// Scores for each expert, and for none
    scores: Linear,
    /// Added when the expert is chosen, but not to its share
    preference: Tensor,
    /// The number of each expert, and whether there is one, as `F32`
    numbers: Tensor,
    is_there: Tensor,
    layers: TwoLayers,
}

impl Experts {
    pub fn open(weights: &Weights, name: &str, has_before: bool, config: &Config) -> Result<Self> {
        let (hidden, inner) = (config.sizes.hidden, config.inner);
        let (count, size) = (config.experts, config.choice);
        let name = |part: &str| format!("{name}.{part}");
        // Close scores need all digits.
        let exact = |part: &str, shape: &[usize]| weights.tensor_as(&name(part), shape, DType::F32);
        let layer = |part: &str, shape: [usize; 2]| -> Result<_> {
            let weight = exact(&format!("{part}.weight"), &shape)?;
            Ok(Linear::new(
                weight,
                Some(exact(&format!("{part}.bias"), &shape[..1])?),
            ))
        };
        let before = || exact("gate.router_states_scale", &[size]);
        let norm = exact("gate.router_mlp.norm.weight", &[size])?;
        let scores = exact("gate.router_mlp.out_proj.weight", &[count + 1, size])?;
        // The last one stands for no expert. Any number is fine for it, because its share is 0.
        let table =
            |values: Vec<f32>| Tensor::from_slice(&values, [count + 1, 1], weights.device());
        let numbers = (0..count).map(|expert| expert as f32).chain([0.0]);
        let is_there = (0..count).map(|_| 1.0).chain([0.0]);
        let [gate_up, down] = ["experts.gate_up_proj", "experts.down_proj"].map(name);
        Ok(Self {
            first: layer("gate.down_proj", [size, hidden])?,
            before: has_before.then(before).transpose()?,
            norm: RmsNorm::new(norm, config.sizes.norm.eps),
            middle: [
                layer("gate.router_mlp.fc1", [size, size])?,
                layer("gate.router_mlp.fc2", [size, size])?,
            ],
            scores: Linear::new(scores, None),
            preference: exact("gate.balancing_biases", &[count + 1])?,
            numbers: table(numbers.collect())?,
            is_there: table(is_there.collect())?,
            layers: TwoLayers {
                first: weights.whole_stack(&gate_up, [count, 2 * inner, hidden])?,
                second: weights.whole_stack(&down, [count, hidden, inner])?,
                biases: None,
            },
        })
    }

    /// `left` is what the layer before has left, and gets what this one leaves.
    pub fn forward(&self, x: &Tensor, left: &RefCell<Option<Tensor>>) -> nn::Result<Tensor> {
        let mut y = self.first.forward(&x.cast(DType::F32)?)?;
        if let (Some(factors), Some(before)) = (&self.before, left.take()) {
            y = add(&y, &mul(&before, factors)?)?;
        }
        left.replace(Some(y.clone()));
        y = self.norm.forward(&y)?;
        for layer in &self.middle {
            y = gelu(&layer.forward(&y)?)?;
        }
        let all = softmax(&self.scores.forward(&y)?)?;
        let (_, chosen) = top_k(&add(&all, &self.preference)?, 1)?;
        let column = |table: &Tensor| embedding(&chosen, table)?.reshape([x.shape()[0], 1]);
        let shares = mul(&gather(&all, &chosen)?, &column(&self.is_there)?)?;
        let experts = column(&self.numbers)?.cast(DType::I32)?;
        share_out(x, &experts, &shares, |x, experts| {
            let activation = |both: &Tensor| Activation::Silu.forward(both);
            self.layers.forward(x, experts, activation)
        })
    }
}
