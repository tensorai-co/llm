use nn::{Linear, Tensor, Weight, add, grouped_linear, mul, sigmoid, swiglu};

use super::{Gated, mixture};
use crate::{
    Result,
    config::{Settings, Sizes},
    decoder::FeedForward,
    weights::Weights,
};

/// What differs between models in [`Experts`].
#[derive(Clone)]
pub(crate) struct ExpertsConfig {
    pub hidden: usize,
    /// How many there are
    pub count: usize,
    pub per_token: usize,
    /// Values between the two layers of an expert
    pub inner: usize,
    /// The same for the expert that every position uses, if there is one
    pub shared: Option<usize>,
}

impl ExpertsConfig {
    pub fn read(settings: &mut Settings, sizes: &Sizes) -> Result<Self> {
        // The shares of the chosen experts add up to 1.
        settings.only("norm_topk_prob", true)?;
        // Transformers has changed the name.
        let count = match settings.optional("num_local_experts")? {
            Some(count) => count,
            None => settings.size("num_experts")?,
        };
        let shared = settings.optional("shared_expert_intermediate_size")?;
        Ok(Self {
            hidden: sizes.hidden,
            count,
            per_token: settings.size("num_experts_per_tok")?,
            inner: settings.size("moe_intermediate_size")?,
            shared: shared.filter(|&size| size > 0),
        })
    }
}

/// Many small [`Gated`] layers, of which each position uses a few.
pub(crate) struct Experts {
    router: Linear,
    per_token: usize,
    /// The gates of an expert, and below them the values they apply to
    gate_up: Weight,
    down: Weight,
    inner: usize,
    /// The expert for every position, and how much of it to keep
    shared: Option<(Gated, Linear)>,
}

impl Experts {
    pub fn open(weights: &Weights, name: &str, config: &ExpertsConfig) -> Result<Self> {
        let ExpertsConfig {
            hidden,
            count,
            inner,
            ..
        } = *config;
        let joined = format!("{name}.experts.gate_up_proj");
        let (gate_up, down) = if weights.has(&joined) {
            let down = format!("{name}.experts.down_proj");
            let gate_up = weights.tensor(&joined, &[count, 2 * inner, hidden])?;
            let down = weights.tensor(&down, &[count, hidden, inner])?;
            (gate_up.into(), down.into())
        } else {
            let part = |expert, part| format!("{name}.experts.{expert}.{part}");
            let both = |expert| [part(expert, "gate_proj"), part(expert, "up_proj")];
            let gate_up: Vec<_> = (0..count)
                .flat_map(both)
                .map(|name| (name, inner))
                .collect();
            let down: Vec<_> = (0..count).map(|expert| part(expert, "down_proj")).collect();
            (
                weights.stack_joined(&gate_up, count, hidden)?,
                weights.stack(&down, hidden, inner)?,
            )
        };
        let shared = |inner| -> Result<_> {
            let gate = format!("{name}.shared_expert_gate");
            Ok((
                Gated::open(weights, &format!("{name}.shared_expert"), hidden, inner)?,
                weights.linear(&gate, 1, hidden, false)?,
            ))
        };
        Ok(Self {
            router: weights.linear(&format!("{name}.gate"), count, hidden, false)?,
            per_token: config.per_token,
            gate_up,
            down,
            inner,
            shared: config.shared.map(shared).transpose()?,
        })
    }
}

impl FeedForward for Experts {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let y = mixture(x, &self.router, self.per_token, |x, experts| {
            let both = grouped_linear(x, &self.gate_up, experts)?;
            let gate = both.slice(1, 0..self.inner)?;
            let up = both.slice(1, self.inner..2 * self.inner)?;
            grouped_linear(&swiglu(&gate, &up)?, &self.down, experts)
        })?;
        let Some((shared, gate)) = &self.shared else {
            return Ok(y);
        };
        add(&y, &mul(&shared.forward(x)?, &sigmoid(&gate.forward(x)?)?)?)
    }
}
