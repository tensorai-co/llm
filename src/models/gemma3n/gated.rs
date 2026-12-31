use nn::{Linear, Tensor, add, affine, gelu_tanh, mean, mul, relu, sub};

use super::streams::length;
use crate::{
    Result,
    decoder::FeedForward,
    layers::{Activation, Gated},
    weights::Weights,
};

/// The same as [`Gated`], but most gates are 0: only what is far above the mean of a row stays.
pub(super) struct SparseGated {
    gate_up: Linear,
    down: Linear,
    /// How far above the mean, in standard deviations
    distance: f32,
}

impl SparseGated {
    /// `zeros` is how large a part of the gates is 0 in a usual row.
    pub fn open(
        weights: &Weights,
        name: &str,
        [hidden, inner]: [usize; 2],
        zeros: f64,
    ) -> Result<Box<dyn FeedForward>> {
        if zeros <= 0.0 {
            let gated = Gated::open(weights, name, hidden, inner)?;
            return Ok(Box::new(gated.activation(Activation::GeluTanh)));
        }
        let part = |part| (format!("{name}.{part}"), inner);
        Ok(Box::new(Self {
            gate_up: weights.joined(&[part("gate_proj"), part("up_proj")], hidden, false)?,
            down: weights.linear(&format!("{name}.down_proj"), hidden, inner, false)?,
            distance: above(zeros) as f32,
        }))
    }
}

impl FeedForward for SparseGated {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let both = self.gate_up.forward(x)?;
        let (rows, inner) = (both.shape()[0], both.shape()[1] / 2);
        let gate = both.slice(1, 0..inner)?;
        let middle = mean(&gate, 1)?.reshape([rows, 1])?;
        let gate = sub(&gate, &middle)?;
        let limit = affine(&length(&gate)?, -self.distance, 0.0)?;
        let gate = gelu_tanh(&relu(&add(&gate, &limit)?)?)?;
        let up = both.slice(1, inner..2 * inner)?;
        self.down.forward(&mul(&gate, &up)?)
    }
}

/// Where this part of a normal distribution is below, in standard deviations.
fn above(part: f64) -> f64 {
    let (mut low, mut high) = (-10.0, 10.0);
    while high - low > 1e-9 {
        let middle = (low + high) / 2.0;
        if below(middle) < part {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

/// How large a part of a normal distribution is below `x`: the area under the curve.
fn below(x: f64) -> f64 {
    const STEPS: usize = 1000;
    let step = x / STEPS as f64;
    let curve = |i: usize| (-(i as f64 * step).powi(2) / 2.0).exp();
    // Simpson's rule
    let weight = |i| match i {
        0 | STEPS => 1.0,
        i if i % 2 == 1 => 4.0,
        _ => 2.0,
    };
    let sum: f64 = (0..=STEPS).map(|i| weight(i) * curve(i)).sum();
    0.5 + sum * step / 3.0 / (2.0 * std::f64::consts::PI).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_places_in_a_normal_distribution() {
        assert!((above(0.95) - 1.6448536).abs() < 1e-6);
        assert!((above(0.99) - 2.3263479).abs() < 1e-6);
        assert!(above(0.5).abs() < 1e-6);
    }
}
