use nn::{
    DType, Device, Linear, Pages, RmsNorm, Tensor, add, causal_conv1d_silu, exp, mul,
    selective_scan, softplus, swiglu,
};

use crate::{
    Result,
    decoder::{LayerCache, Mixer, Per, Room},
    layers::by_part,
    weights::Weights,
};

#[derive(Debug, Clone, Copy)]
pub(super) struct MambaConfig {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// How many values each head remembers for each of its values
    pub state: usize,
    /// How many positions the convolution sees
    pub window: usize,
    pub eps: f32,
}

/// A state space model as in Mamba-2. How it writes and reads its states depends on the
/// values after the convolution, and is normalized.
pub(super) struct Mamba {
    config: MambaConfig,
    /// Gates and values, next to each other
    input: Linear,
    /// `[window, channels]`
    mixing: Tensor,
    /// Gives how to write, how to read, and what the length of the steps depends on
    choice: Linear,
    /// For these three parts
    norms: [RmsNorm; 3],
    steps: Linear,
    step_bias: Tensor,
    /// How fast each head forgets, below 0
    forget_scale: Tensor,
    /// How much of its own value each position keeps, as `[heads, 1]`
    direct: Tensor,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl MambaConfig {
    fn values(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Sizes of the three parts of `choice`
    fn parts(&self) -> [usize; 3] {
        [self.state, self.state, (self.hidden / 16).max(64)]
    }
}

impl Mamba {
    pub fn open(weights: &Weights, name: &str, config: MambaConfig) -> Result<Self> {
        let MambaConfig { hidden, heads, .. } = config;
        let values = config.values();
        let parts = config.parts();
        let name = |part: &str| format!("{name}.{part}");
        // The file has everything for one head next to each other.
        let input = by_part(heads, &[values, values]);
        let norm = |part, size| -> Result<_> {
            Ok(RmsNorm::new(
                weights.tensor(&name(part), &[size])?,
                config.eps,
            ))
        };
        // These have to be exact, because small changes add up from step to step.
        let exact = |part| weights.tensor_as(&name(part), &[heads], DType::F32);
        Ok(Self {
            input: weights.reordered(&name("in_proj"), &input, hidden)?,
            mixing: weights.convolution(&[(name("conv1d"), values)], config.window)?,
            choice: weights.linear(&name("bcdt_proj"), parts.iter().sum(), values, false)?,
            norms: [
                norm("B_norm_weight", parts[0])?,
                norm("C_norm_weight", parts[1])?,
                norm("dt_norm_weight", parts[2])?,
            ],
            steps: weights.linear(&name("dt_proj"), heads, parts[2], false)?,
            step_bias: exact("dt_bias")?,
            forget_scale: weights.forget_scale(&name("A_log"), &[heads])?,
            direct: weights.tensor(&name("D"), &[heads])?.reshape([heads, 1])?,
            output: weights.linear(&name("out_proj"), hidden, values, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Mixer for Mamba {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let MambaConfig {
            heads,
            head_dim,
            state,
            ..
        } = self.config;
        let (length, values) = (x.shape()[0], self.config.values());
        let [recent, states] = &cache.parts;

        let all = self.input.forward(x)?;
        let gate = all.slice(1, 0..values)?;
        let mixed = all.slice(1, values..2 * values)?;
        let mixed = causal_conv1d_silu(&mixed, &self.mixing, recent, pages)?;

        let choice = self.choice.forward(&mixed)?;
        let mut start = 0;
        let parts = self.config.parts();
        let mut part = |index: usize| {
            let part = choice.slice(1, start..start + parts[index])?;
            start += parts[index];
            self.norms[index].forward(&part)
        };
        let (write, read, steps) = (part(0)?, part(1)?, part(2)?);
        let steps = self.steps.forward(&steps)?.cast(DType::F32)?;
        let steps = softplus(&add(&steps, &self.step_bias)?)?;
        let keep = exp(&mul(&steps, &self.forget_scale)?)?;

        // All heads write and read in the same way.
        let (write, read) = (
            write.reshape([length, 1, state])?,
            read.reshape([length, 1, state])?,
        );
        let v = mixed.reshape([length, heads, head_dim])?;
        let y = selective_scan(&read, &write, &v, &keep, &steps, states, pages)?;
        let y = add(&y, &mul(&v, &self.direct)?)?;
        self.output
            .forward(&swiglu(&gate, &y.reshape([length, values])?)?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let MambaConfig {
            heads,
            head_dim,
            state,
            window,
            ..
        } = self.config;
        let recent = [room.sequences, window - 1, self.config.values()];
        let states = [room.sequences, heads, state, head_dim];
        Ok(LayerCache {
            per: Per::Sequence,
            parts: [
                Tensor::zeros(recent, self.dtype, &self.device)?,
                Tensor::zeros(states, DType::F32, &self.device)?,
            ],
        })
    }
}
