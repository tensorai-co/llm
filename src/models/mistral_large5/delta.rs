use nn::{
    DType, Device, Linear, Pages, Sequence, Tensor, affine, cat, causal_conv1d_silu, gated_delta,
    gated_delta_rates, sigmoid, swiglu,
};

use super::config::DeltaConfig;
use crate::{
    Result,
    config::Norm,
    decoder::{AnyNorm, LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// Linear attention as in [`gated_delta`], where each token changes the tables several times
/// before it reads them.
pub(super) struct Delta {
    config: DeltaConfig,
    /// Queries, keys, values and gates, next to each other. Keys and values have all steps of
    /// the first head, then those of the second, and so on.
    input: Linear,
    /// How fast each head forgets, and how fast it learns in each step
    rates: Linear,
    /// `[window, channels]`, for queries, keys and values
    mixing: Tensor,
    forget_bias: Tensor,
    forget_scale: Tensor,
    norm: AnyNorm,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl DeltaConfig {
    /// The parts of the input layer: queries, keys, values and gates.
    fn sizes(&self) -> [usize; 4] {
        let (keys, values) = (self.heads * self.key_dim, self.heads * self.value_dim);
        [keys, self.steps * keys, self.steps * values, values]
    }
}

impl Delta {
    pub fn open(
        weights: &Weights,
        name: &str,
        config: DeltaConfig,
        (hidden, norm): (usize, Norm),
    ) -> Result<Self> {
        let name = |part: &str| format!("{name}.{part}");
        let [queries, keys, values, gates] = config.sizes();
        let heads = config.heads;
        let input = [
            ("wq", queries),
            ("wk", keys),
            ("wv", values),
            ("wo_gate", gates),
        ];
        let input = input.map(|(part, out)| (name(part), out));
        let rates = [
            (name("w_decay"), heads),
            (name("w_beta"), config.steps * heads),
        ];
        let mixing = [
            ("q_conv1d", queries),
            ("k_conv1d", keys),
            ("v_conv1d", values),
        ];
        let mixing = mixing.map(|(part, channels)| (name(part), channels));
        // Each head has a norm with weights of its own.
        let norm = Norm {
            groups: heads,
            ..norm
        };
        Ok(Self {
            input: weights.joined(&input, hidden, false)?,
            rates: weights.joined(&rates, hidden, false)?,
            mixing: weights.convolution(&mixing, config.window)?,
            forget_bias: weights.tensor_as(&name("decay.dt_bias"), &[heads], DType::F32)?,
            forget_scale: weights.forget_scale(&name("decay.A_log"), &[heads])?,
            norm: weights.norm(&name("o_norm"), gates, norm)?,
            output: weights.linear(&name("wo"), hidden, gates, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    /// The same sequences with a position for each step.
    fn steps(&self, pages: &Pages) -> nn::Result<Pages> {
        let steps = self.config.steps;
        let longer = |sequence: &Sequence| Sequence {
            cached: steps * sequence.cached,
            new: steps * sequence.new,
            ..sequence.clone()
        };
        let sequences: Vec<_> = pages.sequences().iter().map(longer).collect();
        Pages::new(steps * pages.page_length(), &sequences, &self.device)
    }
}

impl Mixer for Delta {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let DeltaConfig {
            heads,
            key_dim,
            value_dim,
            steps,
            ..
        } = self.config;
        let [queries, keys, values, gates] = self.config.sizes();
        let length = x.shape()[0];
        let [recent, tables] = &cache.parts;

        let all = self.input.forward(x)?;
        let channels = queries + keys + values;
        let gate = all.slice(1, channels..channels + gates)?;
        let all = causal_conv1d_silu(&all.slice(1, 0..channels)?, &self.mixing, recent, pages)?;
        // Each step gets a row. Only the last one needs the query, but the others may have it.
        let q = all.slice(1, 0..queries)?;
        let q = q.reshape([length, 1, queries])?;
        let q = cat(&vec![&q; steps], 1)?.reshape([steps * length, heads, key_dim])?;
        let in_steps = |start, dim| {
            let part = all.slice(1, start..start + heads * steps * dim)?;
            let part = part.reshape([length, heads, steps, dim])?.transpose(1, 2)?;
            part.reshape([steps * length, heads, dim])
        };
        let (k, v) = (
            in_steps(queries, key_dim)?,
            in_steps(queries + keys, value_dim)?,
        );

        let rates = self.rates.forward(x)?;
        let forget = rates.slice(1, 0..heads)?;
        let (bias, scale) = (&self.forget_bias, &self.forget_scale);
        let (keep, _) = gated_delta_rates(&forget, &forget, bias, scale)?;
        // The tables fade only once for each token.
        let later = Tensor::zeros([length, (steps - 1) * heads], DType::F32, &self.device)?;
        let keep = cat(&[&keep, &affine(&later, 0.0, 1.0)?], 1)?;
        let keep = keep.reshape([steps * length, heads])?;
        let learn = rates.slice(1, heads..heads + heads * steps)?;
        let learn = learn.reshape([length, heads, steps])?.transpose(1, 2)?;
        let learn = learn.reshape([steps * length, heads])?;
        // In `BF16`, all rates close to 1 would become 1.
        let learn = sigmoid(&learn.cast(DType::F32)?)?;

        let y = gated_delta(&q, &k, &v, &keep, &learn, tables, &self.steps(pages)?)?;
        let y = y.reshape([length, steps, gates])?;
        let y = y.slice(1, steps - 1..steps)?.reshape([length, gates])?;
        // The gates come before the norm.
        self.output
            .forward(&self.norm.forward(&swiglu(&gate, &y)?)?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let DeltaConfig {
            heads,
            key_dim,
            value_dim,
            window,
            ..
        } = self.config;
        let [queries, keys, values, _] = self.config.sizes();
        let recent = [room.sequences, window - 1, queries + keys + values];
        // As in `GatedDelta`
        let exact = self.dtype == DType::F32;
        let tables_dtype = if exact { DType::F32 } else { DType::F16 };
        let tables = [room.sequences, heads, key_dim, value_dim];
        Ok(LayerCache {
            per: Per::Sequence,
            parts: [
                Tensor::zeros(recent, self.dtype, &self.device)?,
                Tensor::zeros(tables, tables_dtype, &self.device)?,
            ],
        })
    }
}
