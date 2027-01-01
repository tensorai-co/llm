use nn::{
    AttentionOptions, DType, Linear, Pages, Tensor, add, affine, attention, cat, causal_conv1d,
    clamp, div, glu, mul, rms_norm, sum,
};

use super::config::Config;
use crate::{
    Result,
    decoder::{LayerCache, Per, Room},
    weights::Weights,
};

/// Mixes each position with the few before it. The result also has the position itself.
enum Short {
    /// With the same weights everywhere, as `[positions, channels]`
    Same(Tensor),
    /// Each position has weights of its own for each head, which are added to those of its
    /// channels.
    Own {
        /// Puts the last positions next to each other.
        last: Tensor,
        /// `[1, positions, heads, head_dim]`, the newest position first
        weights: Tensor,
    },
}

/// The weights of a convolution whose result is added to what goes in, and made smaller again
pub(super) fn convolution(
    weights: &Weights,
    parts: &[(String, usize)],
    size: usize,
) -> Result<Tensor> {
    let one = |(name, channels): &(String, usize)| -> Result<Tensor> {
        let name = format!("{name}.weight");
        let all = weights.tensor_as(&name, &[*channels, 1, size], DType::F32)?;
        Ok(all.reshape([*channels, size])?.transpose(0, 1)?)
    };
    let all: Vec<_> = parts.iter().map(one).collect::<Result<_>>()?;
    let all = cat(&all.iter().collect::<Vec<_>>(), 1)?;
    // The last row is for the position itself.
    let mut itself = vec![0.0; size];
    itself[size - 1] = 1.0;
    let itself = Tensor::from_slice(&itself, [size, 1], weights.device())?;
    let factor = ((size + 1) as f32).sqrt().recip();
    Ok(affine(&add(&all, &itself)?, factor, 0.0)?)
}

/// Attention that learns how much each distance counts. Keys and values also have something
/// of the positions before them.
pub(super) struct Attention {
    /// Queries, gates, sinks, and what says how much each distance counts
    queries: Linear,
    /// Keys and values, each with the weights of [`Short::Own`] after them
    keys: [Linear; 2],
    short: Short,
    output: Linear,
    /// Factors for each value of the queries and of the next ones, as `[1, heads, size]`
    factors: [Tensor; 2],
    /// How long queries and keys, and what comes next, can be
    longest: [Tensor; 2],
    /// `[distances, places]`
    distances: Linear,
    window: Option<usize>,
    /// From which position on queries get longer, and how fast
    grows: Option<(usize, f32)>,
    heads: usize,
    key_heads: usize,
    size: usize,
    places: usize,
    /// How many positions the convolution sees
    positions: usize,
    eps: f32,
    dtype: DType,
}

/// Makes vectors shorter if they are longer than `most`. They are in `F32`.
fn shorter(x: &Tensor, most: &Tensor) -> nn::Result<Tensor> {
    let size = x.shape()[2];
    // The product with itself, divided by its length, and by the root of its size
    let length = sum(&mul(x, &rms_norm(x, None, 1e-20)?)?, 2)?;
    let length = affine(&length, (size as f32).sqrt().recip(), 1e-6)?;
    let factor = clamp(&div(most, &length)?, 0.0, 1.0)?;
    let [rows, heads] = [x.shape()[0], x.shape()[1]];
    mul(x, &factor.reshape([rows, heads, 1])?)
}

impl Attention {
    pub fn open(weights: &Weights, name: &str, index: usize, config: &Config) -> Result<Self> {
        let sizes = &config.sizes;
        let (hidden, size, short) = (sizes.hidden, sizes.head_dim, config.short);
        let (heads, key_heads, places) = (sizes.heads, sizes.key_heads, config.places);
        let (results, width) = (heads * size, key_heads * size);
        let window = config.windows[index];
        let (device, name) = (weights.device(), |part: &str| format!("{name}.{part}"));
        let exact = |part, shape: &[usize]| weights.tensor_as(&name(part), shape, DType::F32);

        let queries = [
            (name("wq_du"), results),
            (name("gate_attn"), results),
            (name("attn_sink_proj"), heads),
            (name("wr_du"), heads * places),
        ];
        let is_near = window.is_some();
        let keys = |part, convolution: &str| {
            let mut parts = vec![(name(part), width)];
            if !is_near {
                let own = name(&format!("{convolution}.weight_proj"));
                parts.push((own, key_heads * short));
            }
            weights.joined(&parts, hidden, false)
        };
        let short = if is_near {
            let parts = [(name("k_sconv"), width), (name("v_sconv"), width)];
            Short::Same(convolution(weights, &parts, short)?)
        } else {
            let both = [
                exact("k_sconv.static_w", &[short, width])?,
                exact("v_sconv.static_w", &[short, width])?,
            ];
            let both = cat(&[&both[0], &both[1]], 1)?;
            // The first row is for the position itself.
            let mut itself = vec![0.0; short];
            itself[0] = 1.0;
            let itself = Tensor::from_slice(&itself, [short, 1], device)?;
            let all = add(&both, &itself)?;
            let channels = 2 * width;
            let mut last = vec![0.0; short * short * channels];
            for age in 0..short {
                let row = (short - 1 - age) * short * channels;
                last[row + age * channels..][..channels].fill(1.0);
            }
            Short::Own {
                last: Tensor::from_slice(&last, [short, short * channels], device)?,
                weights: all.reshape([1, short, 2 * key_heads, size])?,
            }
        };
        let most = |most: f32| Tensor::from_slice(&[most], [1, 1], device);
        let distances = window.unwrap_or(config.distances);
        let table = weights.tensor(&name("rel_logits_proj.proj"), &[places, distances])?;
        let turned = Tensor::zeros([distances, places], weights.dtype(), device)?;
        turned.copy_from(&table.transpose(0, 1)?)?;
        let factors = |part, size| -> Result<_> {
            Ok(exact(part, &[heads, size])?.reshape([1, heads, size])?)
        };
        Ok(Self {
            queries: weights.joined(&queries, hidden, false)?,
            keys: [keys("wk_dv", "k_sconv")?, keys("wv_dv", "v_sconv")?],
            short,
            output: weights.linear(&name("wo_ud"), hidden, results, false)?,
            factors: [
                factors("q_l2_clip.scale", size)?,
                factors("rel_l2_clip.scale", places)?,
            ],
            longest: [most(config.longest)?, most(config.longest_places)?],
            distances: Linear::new(turned, None),
            window,
            grows: (!is_near).then_some(config.grows),
            heads,
            key_heads,
            size,
            places,
            positions: config.short,
            eps: sizes.norm.eps,
            dtype: weights.dtype(),
        })
    }

    /// A factor for each new token, if there is another one than 1
    fn growth(&self, pages: &Pages) -> nn::Result<Option<Tensor>> {
        let Some((floor, speed)) = self.grows else {
            return Ok(None);
        };
        let sequences = pages.sequences().iter();
        let positions = sequences.flat_map(|one| one.cached..one.cached + one.new);
        let factor = |position: usize| {
            let times = (position + 1) as f32 / floor as f32;
            1.0 + speed * times.max(1.0).ln()
        };
        let factors: Vec<_> = positions.map(factor).collect();
        if factors.iter().all(|&factor| factor == 1.0) {
            return Ok(None);
        }
        let device = pages.positions().device();
        Tensor::from_slice(&factors, [factors.len(), 1, 1], device).map(Some)
    }

    /// Keys and values with something of the positions before them, as
    /// `[rows, 2 * key_heads, size]`
    fn short(&self, inputs: [&Tensor; 2], pages: &Pages, state: &Tensor) -> nn::Result<Tensor> {
        let (rows, heads) = (inputs[0].shape()[0], 2 * self.key_heads);
        let width = self.key_heads * self.size;
        let both = [
            self.keys[0].forward(inputs[0])?,
            self.keys[1].forward(inputs[1])?,
        ];
        let join = |from: usize, to: usize| {
            cat(
                &[&both[0].slice(1, from..to)?, &both[1].slice(1, from..to)?],
                1,
            )?
            .cast(DType::F32)
        };
        let x = join(0, width)?;
        let y = match &self.short {
            Short::Same(weight) => causal_conv1d(&x, weight, state, pages)?,
            Short::Own { last, weights } => {
                let count = self.positions;
                let own = join(width, width + self.key_heads * count)?;
                let own = own.reshape([rows, heads, count])?.transpose(1, 2)?;
                let weights = add(weights, &own.reshape([rows, count, heads, 1])?)?;
                let all = cat(&vec![&x; count], 1)?;
                let all = causal_conv1d(&all, last, state, pages)?;
                let all = mul(&all.reshape([rows, count, heads, self.size])?, &weights)?;
                let factor = ((2 * count + 1) as f32).sqrt().recip();
                affine(&sum(&all, 1)?, factor, 0.0)?
            }
        };
        y.reshape([rows, heads, self.size])
    }

    /// `inputs` are for queries, keys and values. The first cache has keys and values, and
    /// `state` the last ones before the convolution.
    pub fn forward(
        &self,
        [for_queries, for_keys, for_values]: [&Tensor; 3],
        pages: &Pages,
        cache: &LayerCache,
        state: &Tensor,
    ) -> nn::Result<Tensor> {
        let (rows, heads, size) = (for_queries.shape()[0], self.heads, self.size);
        let results = heads * size;
        let all = self.queries.forward(for_queries)?;
        let part = |start, count| all.slice(1, start..start + count);
        let growth = self.growth(pages)?;
        let vectors = |x: Tensor, kind: usize| {
            let x = x.reshape([rows, heads, x.shape()[1] / heads])?;
            let x = mul(&x.cast(DType::F32)?, &self.factors[kind])?;
            let mut x = shorter(&x, &self.longest[kind])?;
            if let Some(growth) = &growth {
                x = mul(&x, growth)?;
            }
            x.cast(self.dtype)?.transpose(0, 1)
        };
        let q = vectors(part(0, results)?, 0)?;
        let gate = part(results, results)?;
        let sink = part(2 * results, heads)?.transpose(0, 1)?;
        let places = vectors(part(2 * results + heads, heads * self.places)?, 1)?;
        let bias = self.distances.forward(&places)?;

        let both = self.short([for_keys, for_values], pages, state)?;
        let keys = shorter(&both.slice(1, 0..self.key_heads)?, &self.longest[0])?;
        let values = both.slice(1, self.key_heads..2 * self.key_heads)?;
        let values = rms_norm(&values, None, self.eps)?;
        for (new, all) in [(keys, &cache.parts[0]), (values, &cache.parts[1])] {
            let new = new.cast(self.dtype)?.transpose(0, 1)?;
            let new = new.reshape([1, self.key_heads, rows, size])?;
            all.index_copy(2, pages.slots(), &new)?;
        }

        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        options.window = self.window;
        let distances = bias.shape()[2];
        options = options
            .sink(sink.reshape([1, heads, rows])?)
            .bias(bias.reshape([1, heads, rows, distances])?);
        let q = q.reshape([1, heads, rows, size])?;
        let y = attention(&q, &cache.parts[0], &cache.parts[1], &options)?;
        let y = y.transpose(1, 2)?.reshape([rows, results])?;
        self.output.forward(&glu(&y, &gate)?)
    }

    pub fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let device = self.longest[0].device();
        let shape = [1, self.key_heads, room.positions, self.size];
        let empty = || Tensor::zeros(shape, self.dtype, device);
        Ok(LayerCache {
            per: Per::Position,
            parts: [empty()?, empty()?],
        })
    }

    /// What `forward` takes as `state`
    pub fn state(&self, room: Room) -> nn::Result<Tensor> {
        let mut channels = 2 * self.key_heads * self.size;
        if let Short::Own { .. } = self.short {
            channels *= self.positions;
        }
        let shape = [room.sequences, self.positions - 1, channels];
        Tensor::zeros(shape, DType::F32, self.longest[0].device())
    }
}
