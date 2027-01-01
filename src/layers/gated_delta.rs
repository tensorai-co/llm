use std::ops::Range;

use nn::{
    DType, Device, Linear, Pages, RmsNorm, Tensor, cat, causal_conv1d_silu, gated_delta,
    gated_delta_rates, gated_rms_norm, glu,
};

use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes},
    decoder::{LayerCache, Mixer, Per, Room, times},
    weights::Weights,
};

/// How the weights are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Inputs {
    /// In four layers: queries, keys and values; gates; rates; and fading
    Separate,
    /// In two layers, where everything for one key head is next to each other
    ByHead,
    /// Each part in a layer of its own
    Single,
    /// In one layer. Queries, keys and values can come from rows of their own.
    Streams,
}

/// What differs between models in [`GatedDelta`].
#[derive(Clone)]
pub(crate) struct GatedDeltaConfig {
    pub hidden: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// How many positions the convolution sees
    pub window: usize,
    /// For the results
    pub norm: Norm,
    pub inputs: Inputs,
    /// The fastest that a head can learn. Above 1, new values can turn old ones around.
    pub fastest: f32,
    /// If the gates use `sigmoid` and not `silu`, what the result is multiplied with
    pub sigmoid: Option<f32>,
}

impl GatedDeltaConfig {
    pub fn read(settings: &mut Settings, sizes: &Sizes, inputs: Inputs) -> Result<Self> {
        let config = Self {
            hidden: sizes.hidden,
            heads: settings.size("linear_num_value_heads")?,
            key_heads: settings.size("linear_num_key_heads")?,
            key_dim: settings.size("linear_key_head_dim")?,
            value_dim: settings.size("linear_value_head_dim")?,
            window: settings.size("linear_conv_kernel_dim")?,
            // Also in models where the other norms have only the difference to 1
            norm: Norm {
                offset: 0.0,
                ..sizes.norm
            },
            inputs,
            fastest: 1.0,
            sigmoid: None,
        };
        if !config.heads.is_multiple_of(config.key_heads) {
            let message = "`linear_num_key_heads` does not divide `linear_num_value_heads`";
            return Err(Error::Config(message.into()));
        }
        Ok(config)
    }

    /// The parts of the input layer: queries, keys, values and gates.
    fn sizes(&self) -> [usize; 4] {
        let (keys, values) = (self.key_heads * self.key_dim, self.heads * self.value_dim);
        [keys, keys, values, values]
    }
}

/// Where each part is, if every key head has a piece of each of them. First comes the
/// first part of all heads.
pub(crate) fn by_part(heads: usize, parts: &[usize]) -> Vec<Range<usize>> {
    let pieces: Vec<_> = parts.iter().map(|part| part / heads).collect();
    let step: usize = pieces.iter().sum();
    let mut order = Vec::new();
    let mut before = 0;
    for piece in pieces {
        let start = |head: usize| head * step + before;
        order.extend((0..heads).map(|head| start(head)..start(head) + piece));
        before += piece;
    }
    order
}

enum Input {
    One {
        /// Queries, keys, values and gates, next to each other
        all: Box<Linear>,
        /// How fast each head learns, and how fast it forgets
        rates: Box<Linear>,
    },
    Streams {
        /// Queries, gates and rates, next to each other
        queries: Box<Linear>,
        keys: Box<Linear>,
        values: Box<Linear>,
    },
}

/// Linear attention that remembers a table of a fixed size for each head, as in
/// [`gated_delta`].
pub(crate) struct GatedDelta {
    config: GatedDeltaConfig,
    input: Input,
    /// `[window, channels]`, for queries, keys and values
    mixing: Tensor,
    /// Added before the sizes below are applied
    forget_bias: Tensor,
    /// How fast each head forgets, below 0
    forget_scale: Tensor,
    norm: RmsNorm,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl GatedDelta {
    pub fn open(weights: &Weights, name: &str, config: GatedDeltaConfig) -> Result<Self> {
        let GatedDeltaConfig {
            hidden,
            heads,
            key_heads,
            ..
        } = config;
        let sizes = config.sizes();
        let [keys, _, values, _] = sizes;
        let channels = 2 * keys + values;
        let name = |part: &str| format!("{name}.{part}");
        let mut mixing = vec![(name("conv1d"), channels)];
        if heads != key_heads {
            // GGUF files have the first value head of all key heads, then the second, and
            // so on.
            let of_heads = |before, size| {
                let place =
                    |head| head % (heads / key_heads) * key_heads + head / (heads / key_heads);
                let start = |head| before + place(head) * size;
                let ranges = (0..heads).map(|head| start(head)..start(head) + size);
                ranges.collect::<Vec<_>>()
            };
            let mut after_keys = of_heads(2 * keys, config.value_dim);
            after_keys.insert(0, 0..2 * keys);
            for part in ["in_proj_qkv", "conv1d"] {
                weights.order_rows(&name(&format!("{part}.weight")), &after_keys);
            }
            let gates = of_heads(0, config.value_dim);
            weights.order_rows(&name("in_proj_z.weight"), &gates);
            weights.order_columns(&name("out_proj.weight"), &gates);
            for part in ["in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"] {
                weights.order_rows(&name(part), &of_heads(0, 1));
            }
        }
        let (input, rates) = match config.inputs {
            Inputs::Streams => {
                let all = [2 * keys + 2 * values + 2 * heads, hidden];
                let all = weights.tensor(&name("in_proj.weight"), &all)?;
                let (queries, after) = (all.slice(0, 0..keys)?, 2 * keys + values);
                let gates = all.slice(0, after..after + values + 2 * heads)?;
                let first = keys + values + 2 * heads;
                // Next to each other, they need the memory only once.
                let all = cat(&[&queries, &gates, &all.slice(0, keys..after)?], 0)?;
                let part = |rows| -> Result<_> { Ok(Linear::new(all.slice(0, rows)?, None)) };
                let input = Input::Streams {
                    queries: part(0..first)?.into(),
                    keys: part(first..first + keys)?.into(),
                    values: part(first + keys..first + keys + values)?.into(),
                };
                return Self::with(weights, name, config, input, &mixing);
            }
            Inputs::Single => {
                let input = [("q", keys), ("k", keys), ("v", values), ("g", values)];
                let input = input.map(|(part, out)| (name(&format!("{part}_proj")), out));
                let rates = [(name("b_proj"), heads), (name("a_proj"), heads)];
                let parts = [("q", keys), ("k", keys), ("v", values)];
                let parts = parts.map(|(part, out)| (name(&format!("{part}_conv1d")), out));
                mixing = parts.to_vec();
                (
                    weights.joined(&input, hidden, false)?,
                    weights.joined(&rates, hidden, false)?,
                )
            }
            Inputs::Separate => {
                let input = [(name("in_proj_qkv"), channels), (name("in_proj_z"), values)];
                let rates = [(name("in_proj_b"), heads), (name("in_proj_a"), heads)];
                (
                    weights.joined(&input, hidden, false)?,
                    weights.joined(&rates, hidden, false)?,
                )
            }
            Inputs::ByHead => {
                let input = by_part(key_heads, &sizes);
                let rates = by_part(key_heads, &[heads, heads]);
                (
                    weights.reordered(&name("in_proj_qkvz"), &input, hidden)?,
                    weights.reordered(&name("in_proj_ba"), &rates, hidden)?,
                )
            }
        };
        let input = Input::One {
            all: input.into(),
            rates: rates.into(),
        };
        Self::with(weights, name, config, input, &mixing)
    }

    /// Opens everything after the first layer.
    fn with(
        weights: &Weights,
        name: impl Fn(&str) -> String,
        config: GatedDeltaConfig,
        input: Input,
        mixing: &[(String, usize)],
    ) -> Result<Self> {
        let GatedDeltaConfig {
            hidden,
            heads,
            window,
            ..
        } = config;
        let [_, _, values, _] = config.sizes();
        // These have to be exact, because small changes add up from step to step.
        let exact = |part| weights.tensor_as(&name(part), &[heads], DType::F32);
        let norm = weights.rms_norm(&name("norm"), config.value_dim, config.norm)?;
        Ok(Self {
            input,
            mixing: weights.convolution(mixing, window)?,
            forget_bias: exact("dt_bias")?,
            forget_scale: weights.forget_scale(&name("A_log"), &[heads])?,
            norm,
            output: weights.linear(&name("out_proj"), hidden, values, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl GatedDelta {
    /// The same as [`Mixer::forward`], with a row of its own for the queries, the keys and the
    /// values. That needs [`Inputs::Streams`].
    pub fn forward_each(
        &self,
        [q, k, v]: [&Tensor; 3],
        pages: &Pages,
        cache: &LayerCache,
    ) -> nn::Result<Tensor> {
        let GatedDeltaConfig {
            heads,
            key_heads,
            key_dim,
            value_dim,
            ..
        } = self.config;
        let length = q.shape()[0];
        let [keys, _, values, _] = self.config.sizes();
        let channels = 2 * keys + values;
        let [recent, tables] = &cache.parts;

        let (qkv, gate, rates) = match &self.input {
            Input::One { all, rates } => {
                let all = all.forward(q)?;
                let gate = all.slice(1, channels..channels + values)?;
                (all.slice(1, 0..channels)?, gate, rates.forward(q)?)
            }
            Input::Streams {
                queries,
                keys: of_keys,
                values: of_values,
            } => {
                let all = queries.forward(q)?;
                let (k, v) = (of_keys.forward(k)?, of_values.forward(v)?);
                let rates = all.slice(1, keys + values..keys + values + 2 * heads)?;
                let gate = all.slice(1, keys..keys + values)?;
                (cat(&[&all.slice(1, 0..keys)?, &k, &v], 1)?, gate, rates)
            }
        };
        let qkv = causal_conv1d_silu(&qkv, &self.mixing, recent, pages)?;
        let part = |start, heads, dim| {
            let part = qkv.slice(1, start..start + heads * dim)?;
            part.reshape([length, heads, dim])
        };
        let q = part(0, key_heads, key_dim)?;
        let k = part(keys, key_heads, key_dim)?;
        let v = part(2 * keys, heads, value_dim)?;

        let (learn, forget) = (rates.slice(1, 0..heads)?, rates.slice(1, heads..2 * heads)?);
        let (keep, learn) =
            gated_delta_rates(&learn, &forget, &self.forget_bias, &self.forget_scale)?;
        let learn = times(learn, self.config.fastest)?;

        let y = gated_delta(&q, &k, &v, &keep, &learn, tables, pages)?;
        let gate = gate.reshape([length, heads, value_dim])?;
        let y = match self.config.sigmoid {
            Some(factor) => times(glu(&self.norm.forward(&y)?, &gate)?, factor)?,
            None => gated_rms_norm(&gate, &y, &self.norm)?,
        };
        self.output.forward(&y.reshape([length, values])?)
    }
}

impl Mixer for GatedDelta {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        self.forward_each([x; 3], pages, cache)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let GatedDeltaConfig {
            heads,
            key_dim,
            value_dim,
            window,
            ..
        } = self.config;
        let [keys, _, values, _] = self.config.sizes();
        let recent = [room.sequences, window - 1, 2 * keys + values];
        // Models that round anyway get tables of half the size, because short steps spend
        // most of their time on reading and writing them.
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

#[cfg(test)]
mod tests {
    use super::by_part;

    #[test]
    fn collects_the_parts_of_all_heads() {
        let order: Vec<_> = by_part(2, &[2, 4]).into_iter().flatten().collect();
        assert_eq!(order, [0, 3, 1, 2, 4, 5]);
    }
}
