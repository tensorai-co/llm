use nn::{
    DType, Device, Linear, Pages, RmsNorm, Tensor, add, causal_conv1d, linear, mul,
    selective_scan_each, silu, softplus, swiglu,
};

use crate::{
    Result,
    config::Norm,
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

#[derive(Clone)]
pub(super) struct StateSpaceConfig {
    pub hidden: usize,
    /// Each head has one value.
    pub heads: usize,
    /// Values in the state of each head
    pub state: usize,
    /// How many values the length of the steps is made from
    pub rank: usize,
    /// How many positions the convolution sees
    pub window: usize,
    pub window_bias: bool,
    pub norm: Norm,
}

/// A selective state space model, as in the first Mamba: many heads with one value each, and
/// a state that fades, as in [`selective_scan_each`]. Here, three norms were added to it.
pub(super) struct StateSpace {
    config: StateSpaceConfig,
    /// Values and gates, next to each other
    input: Linear,
    /// `[window, heads]`
    mixing: Tensor,
    mixing_bias: Option<Tensor>,
    /// Gives what the steps are made from, and how to write and read the states
    inner: Linear,
    norms: [RmsNorm; 3],
    /// `[heads, rank]`
    steps: Tensor,
    steps_bias: Tensor,
    /// How fast each value of a state fades, below 0, as `[heads, state]`
    speed: Tensor,
    /// How much of its own value each position keeps
    direct: Tensor,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl StateSpace {
    pub fn open(weights: &Weights, name: &str, config: StateSpaceConfig) -> Result<Self> {
        let StateSpaceConfig {
            hidden,
            heads,
            state,
            rank,
            window,
            ..
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let bias = || weights.tensor(&name("conv1d.bias"), &[heads]);
        let norm = |part, size| weights.rms_norm(&name(part), size, config.norm);
        Ok(Self {
            input: weights.linear(&name("in_proj"), 2 * heads, hidden, false)?,
            mixing: weights.convolution(&[(name("conv1d"), heads)], window)?,
            mixing_bias: config.window_bias.then(bias).transpose()?,
            inner: weights.linear(&name("x_proj"), rank + 2 * state, heads, false)?,
            norms: [
                norm("dt_layernorm", rank)?,
                norm("b_layernorm", state)?,
                norm("c_layernorm", state)?,
            ],
            steps: weights.tensor(&name("dt_proj.weight"), &[heads, rank])?,
            // These have to be exact, because small changes add up from step to step.
            steps_bias: weights.tensor_as(&name("dt_proj.bias"), &[heads], DType::F32)?,
            speed: weights.forget_scale(&name("A_log"), &[heads, state])?,
            direct: weights.tensor(&name("D"), &[heads])?,
            output: weights.linear(&name("out_proj"), hidden, heads, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Mixer for StateSpace {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let StateSpaceConfig {
            heads, state, rank, ..
        } = self.config;
        let [recent, states] = &cache.parts;

        let all = self.input.forward(x)?;
        let gate = all.slice(1, heads..2 * heads)?;
        let mut v = causal_conv1d(&all.slice(1, 0..heads)?, &self.mixing, recent, pages)?;
        if let Some(bias) = &self.mixing_bias {
            v = add(&v, bias)?;
        }
        let v = silu(&v)?;

        let inner = self.inner.forward(&v)?;
        let starts = [0, rank, rank + state, rank + 2 * state];
        let part = |i: usize| self.norms[i].forward(&inner.slice(1, starts[i]..starts[i + 1])?);
        let [steps, write, read] = [part(0)?, part(1)?, part(2)?];
        let steps = linear(&steps, &self.steps, None)?.cast(DType::F32)?;
        let steps = softplus(&add(&steps, &self.steps_bias)?)?;

        let y = selective_scan_each(&read, &write, &v, &self.speed, &steps, states, pages)?;
        let y = add(&y, &mul(&v, &self.direct)?)?;
        self.output.forward(&swiglu(&gate, &y)?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let config = &self.config;
        let recent = [room.sequences, config.window - 1, config.heads];
        let states = [room.sequences, config.heads, config.state];
        Ok(LayerCache {
            per: Per::Sequence,
            parts: [
                Tensor::zeros(recent, self.dtype, &self.device)?,
                Tensor::zeros(states, DType::F32, &self.device)?,
            ],
        })
    }
}
