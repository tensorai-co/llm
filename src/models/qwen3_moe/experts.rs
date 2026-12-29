use nn::{Linear, Tensor, Weight, grouped_linear, swiglu};

use super::config::Config;
use crate::{Result, decoder::FeedForward, layers::mixture, weights::Weights};

/// Many small [`Gated`](crate::layers::Gated) layers, of which each position
/// uses a few.
pub(super) struct Experts {
    router: Linear,
    per_token: usize,
    gate: Weight,
    up: Weight,
    down: Weight,
}

impl Experts {
    pub fn open(weights: &Weights, name: &str, config: &Config) -> Result<Self> {
        let (hidden, inner) = (config.sizes.hidden, config.expert_inner);
        let stack = |part, out, r#in| {
            let name = |expert| format!("{name}.experts.{expert}.{part}");
            let names: Vec<_> = (0..config.experts).map(name).collect();
            weights.stack(&names, out, r#in)
        };
        Ok(Self {
            router: weights.linear(&format!("{name}.gate"), config.experts, hidden, false)?,
            per_token: config.experts_per_token,
            gate: stack("gate_proj", inner, hidden)?,
            up: stack("up_proj", inner, hidden)?,
            down: stack("down_proj", hidden, inner)?,
        })
    }
}

impl FeedForward for Experts {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        mixture(x, &self.router, self.per_token, |x, experts| {
            let gate = grouped_linear(x, &self.gate, experts)?;
            let up = grouped_linear(x, &self.up, experts)?;
            grouped_linear(&swiglu(&gate, &up)?, &self.down, experts)
        })
    }
}
