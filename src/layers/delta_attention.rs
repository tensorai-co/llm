use nn::{
    DType, Device, Linear, Pages, RmsNorm, Tensor, add, affine, causal_conv1d_silu, exp,
    gated_delta, glu, mul, sigmoid, softplus, sub,
};

use crate::{
    Result,
    config::Norm,
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// How much is left of a value after one position.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Fading {
    /// At least a part of it. This is the logarithm of what is left if it fades as fast as
    /// possible.
    Limited(f32),
    /// Any part of it. How fast each head fades can only make that faster or slower.
    Open,
}

#[derive(Clone, Copy)]
pub(crate) struct DeltaConfig {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// How many positions the convolution sees
    pub window: usize,
    pub fading: Fading,
    /// If how fast each value fades comes from two layers: how many values are between them
    pub between: Option<usize>,
    /// The same for how much each value of the result counts
    pub gates_between: Option<usize>,
    /// Whether each head has a second number, for how much of a new value it writes. Without
    /// it, that is as much as it forgets of the old one.
    pub writes: bool,
    /// For the results
    pub eps: f32,
}

/// Kimi Delta Attention: linear attention as in [`gated_delta`], where each value of a key
/// fades at its own speed.
pub(crate) struct DeltaAttention {
    config: DeltaConfig,
    /// Queries, keys, values, gates, how fast each value fades, how fast each head learns, and
    /// how much it writes, next to each other
    input: Linear,
    /// How fast each head learns, if it is not a part of `input`
    learning: Option<Linear>,
    /// The second layer for how fast each value fades
    fading: Option<Linear>,
    /// The second layer for the gates
    gates: Option<Linear>,
    /// `[window, channels]`, for queries, keys and values
    mixing: Tensor,
    /// Added to how fast each value fades
    bias: Tensor,
    /// Multiplied with that, for each head
    scale: Tensor,
    norm: RmsNorm,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl DeltaAttention {
    pub fn open(weights: &Weights, name: &str, config: DeltaConfig) -> Result<Self> {
        let DeltaConfig {
            hidden,
            heads,
            head_dim,
            ..
        } = config;
        let all = heads * head_dim;
        let name = |part: &str| format!("{name}.{part}");
        let layer = |part: &str, out| (name(&format!("{part}_proj")), out);
        let fade = match config.between {
            Some(between) => layer("f_a", between),
            None => layer("f", all),
        };
        let gate = match config.gates_between {
            Some(between) => layer("g_a", between),
            None => layer("g", all),
        };
        let mut input = vec![
            layer("q", all),
            layer("k", all),
            layer("v", all),
            gate,
            fade,
            layer("b", heads),
        ];
        input.extend(config.writes.then(|| layer("w", heads)));
        let second = |part, between| weights.linear(&name(part), all, between, false);
        let fading = config.between.map(|between| second("f_b_proj", between));
        let gates = config
            .gates_between
            .map(|between| second("g_b_proj", between));
        // FP8 files have plain values only for the last one.
        let (input, learning) = if weights.can_join(&input) {
            (weights.joined(&input, hidden, false)?, None)
        } else {
            let learning = weights.joined(&input[5..], hidden, false)?;
            (weights.joined(&input[..5], hidden, false)?, Some(learning))
        };
        let mixing = ["q", "k", "v"].map(|part| (name(&format!("{part}_conv1d")), all));
        // Small changes add up from step to step, so these are exact.
        let exact = |part, count| weights.tensor_as(&name(part), &[count], DType::F32);
        let bias = exact("dt_bias", all)?.reshape([1, heads, head_dim])?;
        // Kimi Linear has more dimensions here, which are all 1.
        let scale = match config.fading {
            _ if weights.has(&name("a_log_bias")) => exact("a_log_bias", heads)?, // AliceAI
            Fading::Limited(_) => exact("A_log", heads)?,
            Fading::Open => {
                let shape = [1, 1, heads, 1];
                weights.tensor_as(&name("A_log"), &shape, DType::F32)?
            }
        };
        // GGUF files have the scale itself.
        let scale = if weights.is_gguf() {
            scale
        } else {
            exp(&scale)?
        };
        let scale = scale.reshape([1, heads, 1])?;
        let norm = Norm::rms(config.eps);
        Ok(Self {
            input,
            learning,
            fading: fading.transpose()?,
            gates: gates.transpose()?,
            mixing: weights.convolution(&mixing, config.window)?,
            bias,
            scale,
            norm: weights.rms_norm(&name("o_norm"), head_dim, norm)?,
            output: weights.linear(&name("o_proj"), hidden, all, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Mixer for DeltaAttention {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let DeltaConfig {
            heads, head_dim, ..
        } = self.config;
        let (length, all) = (x.shape()[0], heads * head_dim);
        let [recent, tables] = &cache.parts;

        let parts = self.input.forward(x)?;
        let by_head = |x: &Tensor, part: usize| {
            let part = x.slice(1, part * all..(part + 1) * all)?;
            part.reshape([length, heads, head_dim])
        };
        let qkv = parts.slice(1, 0..3 * all)?;
        let qkv = causal_conv1d_silu(&qkv, &self.mixing, recent, pages)?;
        let (q, k, v) = (by_head(&qkv, 0)?, by_head(&qkv, 1)?, by_head(&qkv, 2)?);

        // What starts here, and a second layer for it, if there is one
        let from = |start: usize, between: Option<usize>, second: &Option<Linear>| {
            let end = start + between.unwrap_or(all);
            let part = parts.slice(1, start..end)?;
            let part = match second {
                Some(layer) => layer.forward(&part)?,
                None => part,
            };
            Ok::<_, nn::Error>((part.reshape([length, heads, head_dim])?, end))
        };
        let (gates, rest) = from(3 * all, self.config.gates_between, &self.gates)?;
        let (fade, rest) = from(rest, self.config.between, &self.fading)?;
        let fade = add(&fade.cast(DType::F32)?, &self.bias)?;
        let keep = match self.config.fading {
            Fading::Limited(fastest) => {
                let fade = sigmoid(&mul(&fade, &self.scale)?)?;
                exp(&affine(&fade, fastest, 0.0)?)?
            }
            Fading::Open => {
                let fade = mul(&softplus(&fade)?, &self.scale)?;
                exp(&affine(&fade, -1.0, 0.0)?)?
            }
        };
        let learn = match &self.learning {
            Some(learning) => learning.forward(x)?,
            None => parts.slice(1, rest..rest + heads)?,
        };
        let learn = learn.cast(DType::F32)?;
        let mut v = v;
        if self.config.writes {
            // `gated_delta` has one number for both, so the values have to make up for it: they
            // are multiplied with `sigmoid(learn + more) / sigmoid(learn)`.
            let more = parts.slice(1, rest + heads..rest + 2 * heads)?;
            let write = add(&learn, &more.cast(DType::F32)?)?;
            let low = |x: &Tensor| softplus(&affine(x, -1.0, 0.0)?);
            let times = exp(&sub(&low(&learn)?, &low(&write)?)?)?;
            let times = times.reshape([length, heads, 1])?;
            v = mul(&v.cast(DType::F32)?, &times)?.cast(self.dtype)?;
        }
        let learn = sigmoid(&learn)?;

        let y = gated_delta(&q, &k, &v, &keep, &learn, tables, pages)?;
        let y = glu(&self.norm.forward(&y)?, &gates)?;
        self.output.forward(&y.reshape([length, all])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let DeltaConfig {
            heads,
            head_dim,
            window,
            ..
        } = self.config;
        let recent = [room.sequences, window - 1, 3 * heads * head_dim];
        let tables = [room.sequences, heads, head_dim, head_dim];
        // Half the size, for models that round anyway
        let exact = self.dtype == DType::F32;
        let tables_dtype = if exact { DType::F32 } else { DType::F16 };
        Ok(LayerCache {
            per: Per::Sequence,
            parts: [
                Tensor::zeros(recent, self.dtype, &self.device)?,
                Tensor::zeros(tables, tables_dtype, &self.device)?,
            ],
        })
    }
}
