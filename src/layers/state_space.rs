use nn::{
    DType, Device, Linear, Pages, Tensor, add, cat, causal_conv1d, exp, mul, rms_norm,
    selective_scan, silu, softplus, swiglu,
};

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// What differs between models in [`StateSpace`].
#[derive(Clone)]
pub(crate) struct StateSpaceConfig {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Values that the state has for each value of a head
    pub state: usize,
    /// Heads of the same group share how they read and write their states.
    pub groups: usize,
    /// How many positions the convolution sees
    pub window: usize,
    pub window_bias: bool,
    /// Into how many parts the results are split, with each one normalized on its own.
    /// Without it, they stay as they are.
    pub norm_groups: Option<usize>,
    /// Fixed numbers that some models multiply gates, values, what is read and written,
    /// and the length of the steps with
    pub factors: Option<[f32; 5]>,
    pub eps: f32,
}

impl StateSpaceConfig {
    pub fn read(settings: &mut Settings, sizes: &Sizes) -> Result<Self> {
        settings.only("mamba_proj_bias", false)?;
        Self::no_limit(settings)?;
        // How the work is split up, which does not change the result
        settings.ignore(&["mamba_chunk_size"]);
        let config = Self {
            hidden: sizes.hidden,
            heads: settings.size("mamba_n_heads")?,
            head_dim: settings.size("mamba_d_head")?,
            state: settings.size("mamba_d_state")?,
            groups: settings.size("mamba_n_groups")?,
            window: settings.size("mamba_d_conv")?,
            window_bias: settings.required("mamba_conv_bias")?,
            norm_groups: Some(1),
            factors: None,
            eps: sizes.norm.eps,
        };
        let expand: f64 = settings.required("mamba_expand")?;
        let values = match settings.optional("mamba_d_ssm")? {
            Some(values) => values,
            None => (expand * sizes.hidden as f64) as usize,
        };
        if values != config.values() {
            let message = "the size of the states does not fit `mamba_n_heads` and `mamba_d_head`";
            return Err(Error::Config(message.into()));
        }
        if !config.heads.is_multiple_of(config.groups) {
            let message = "`mamba_n_groups` does not divide `mamba_n_heads`";
            return Err(Error::Config(message.into()));
        }
        Ok(config)
    }

    /// Fails if the length of a step has a limit.
    pub fn no_limit(settings: &mut Settings) -> Result<()> {
        let endless = serde_json::json!([0.0, {"__float__": "Infinity"}]);
        settings.only("time_step_limit", endless)
    }

    /// The values of all heads
    fn values(&self) -> usize {
        self.heads * self.head_dim
    }

    /// What goes through the convolution: values, and how to write and read the states
    fn channels(&self) -> usize {
        self.values() + 2 * self.groups * self.state
    }
}

/// A selective state space model, as in Mamba-2: linear attention where each head has a
/// state that fades, as in [`selective_scan`].
pub(crate) struct StateSpace {
    config: StateSpaceConfig,
    /// Gates, everything for the convolution, and the length of the steps, next to each
    /// other
    input: Linear,
    /// `[window, channels]`
    mixing: Tensor,
    mixing_bias: Option<Tensor>,
    /// Added before the sizes below are applied
    step_bias: Tensor,
    /// How fast each head forgets, below 0
    forget_scale: Tensor,
    /// How much of its own value each position keeps, as `[heads, 1]`
    direct: Tensor,
    /// With the number of parts that are normalized on their own
    norm: Option<(usize, Tensor)>,
    /// One for each result of `input`
    factors: Option<Tensor>,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl StateSpace {
    pub fn open(weights: &Weights, name: &str, config: StateSpaceConfig) -> Result<Self> {
        let StateSpaceConfig {
            hidden,
            heads,
            window,
            ..
        } = config;
        let (values, channels) = (config.values(), config.channels());
        let name = |part: &str| format!("{name}.{part}");
        // Some files have a matrix for each part of the input, and the same for the
        // convolution.
        let states = config.groups * config.state;
        let mixed = [("x", values), ("B", states), ("C", states)];
        let of = |layer: &str, part: &str| name(&format!("{layer}.{part}"));
        let is_split = weights.has(&format!("{}.weight", of("in_proj", "z")));
        let (input, mixing) = if is_split {
            let all = [("z", values)]
                .into_iter()
                .chain(mixed)
                .chain([("dt", heads)]);
            let all: Vec<_> = all
                .map(|(part, size)| (of("in_proj", part), size))
                .collect();
            let mixed = mixed.map(|(part, size)| (of("conv1d", part), size));
            (all, mixed.to_vec())
        } else {
            let all = vec![(name("in_proj"), values + channels + heads)];
            (all, vec![(name("conv1d"), channels)])
        };
        let bias = || -> Result<_> {
            let part =
                |(name, size): &(String, usize)| weights.tensor(&format!("{name}.bias"), &[*size]);
            let parts: Vec<_> = mixing.iter().map(part).collect::<Result<_>>()?;
            Ok(cat(&parts.iter().collect::<Vec<_>>(), 0)?)
        };
        // These have to be exact, because small changes add up from step to step.
        let exact = |part| weights.tensor_as(&name(part), &[heads], DType::F32);
        let norm = |groups| -> Result<_> {
            Ok((groups, weights.tensor(&name("norm.weight"), &[values])?))
        };
        let factors = |factors: [f32; 5]| -> Result<_> {
            let states = config.groups * config.state;
            let sizes = [values, values, states, states, heads];
            let all = factors.iter().zip(sizes);
            let all: Vec<_> = all.flat_map(|(&factor, size)| vec![factor; size]).collect();
            let all = Tensor::from_slice(&all, [all.len()], weights.device())?;
            Ok(all.cast(weights.dtype())?)
        };
        Ok(Self {
            input: weights.joined(&input, hidden, false)?,
            mixing: weights.convolution(&mixing, window)?,
            mixing_bias: config.window_bias.then(bias).transpose()?,
            step_bias: exact("dt_bias")?,
            forget_scale: weights.forget_scale(&name("A_log"), &[heads])?,
            direct: weights.tensor(&name("D"), &[heads])?.reshape([heads, 1])?,
            norm: config.norm_groups.map(norm).transpose()?,
            factors: config.factors.map(factors).transpose()?,
            output: weights.linear(&name("out_proj"), hidden, values, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Mixer for StateSpace {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let StateSpaceConfig {
            heads,
            head_dim,
            state,
            groups,
            ..
        } = self.config;
        let length = x.shape()[0];
        let (values, channels) = (self.config.values(), self.config.channels());
        let [recent, states] = &cache.parts;

        let mut all = self.input.forward(x)?;
        if let Some(factors) = &self.factors {
            all = mul(&all, factors)?;
        }
        let part = |start, size| all.slice(1, start..start + size);
        let gate = part(0, values)?;
        let mut mixed = causal_conv1d(&part(values, channels)?, &self.mixing, recent, pages)?;
        if let Some(bias) = &self.mixing_bias {
            mixed = add(&mixed, bias)?;
        }
        let mixed = silu(&mixed)?;
        let v = mixed.slice(1, 0..values)?;
        let v = v.reshape([length, heads, head_dim])?;
        let of_groups = |start| {
            let part = mixed.slice(1, start..start + groups * state)?;
            part.reshape([length, groups, state])
        };
        let write = of_groups(values)?;
        let read = of_groups(values + groups * state)?;

        let steps = part(values + channels, heads)?.cast(DType::F32)?;
        let steps = softplus(&add(&steps, &self.step_bias)?)?;
        let keep = exp(&mul(&steps, &self.forget_scale)?)?;
        let y = selective_scan(&read, &write, &v, &keep, &steps, states, pages)?;
        let y = add(&y, &mul(&v, &self.direct)?)?;
        let y = swiglu(&gate, &y.reshape([length, values])?)?;
        let y = match &self.norm {
            None => y,
            Some((1, weight)) => rms_norm(&y, Some(weight), self.config.eps)?,
            Some((groups, weight)) => {
                let y = y.reshape([length, *groups, values / groups])?;
                let y = rms_norm(&y, None, self.config.eps)?;
                mul(&y.reshape([length, values])?, weight)?
            }
        };
        self.output.forward(&y)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let StateSpaceConfig {
            heads,
            head_dim,
            state,
            window,
            ..
        } = self.config;
        let recent = [room.sequences, window - 1, self.config.channels()];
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
