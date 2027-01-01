use nn::{
    DType, Device, Linear, RmsNorm, Tensor, add, affine, cat, causal_conv1d, clamp, exp, matmul,
    mul, selective_scan, sigmoid, silu, softplus, sub, sum, tanh,
};

use super::config::StateSpaceConfig;
use crate::{
    Result,
    decoder::{LayerCache, Per, Room, Step},
    layers::{by_part, cos_sin},
    weights::Weights,
};

/// How slowly a state can fade
const SLOWEST: f32 = 1e-4;

/// The state space models of Mamba-3.
///
/// Each token writes several pairs of a key and a value to the table of each head, and reads
/// it with as many queries. It writes the pairs of the last token again, before the table
/// fades. Queries and keys turn as the text goes on, by angles that the tokens choose.
///
/// [`selective_scan`] has one pair and one query for each position, so each token is several
/// positions here. They write only the pairs of the last token. What a query cannot see of
/// those, and the pairs of its own token, are added afterwards.
pub(super) struct StateSpace {
    config: StateSpaceConfig,
    /// Values, gates, and three numbers of each head, see `forward`
    each: Linear,
    /// Keys, queries and angles, which all heads share
    shared: Linear,
    /// For keys, and for queries
    norms: [RmsNorm; 2],
    /// Added to the keys and queries of each head, as `[1, heads, 2 * many, dim]`
    bias: Tensor,
    /// Added to how fast each head goes
    speed: Tensor,
    /// How each pair gets its value from that of the head, and the same for the gates and the
    /// results. As `[1, heads, many, size]`
    values: Tensor,
    gates: Tensor,
    results: Tensor,
    /// How much of a value goes around the table
    around: Tensor,
    /// 1 where a query cannot see a pair of the last token yet, as `[1, 1, many, many]`
    unseen: Tensor,
    /// Gives the last position, for keys, and for values with one more number
    last: [Tensor; 2],
    device: Device,
    dtype: DType,
}

impl StateSpaceConfig {
    /// How many pairs of values of a key turn
    fn turning(&self) -> usize {
        self.dim / 4
    }
}

impl StateSpace {
    pub fn open(weights: &Weights, name: &str, config: StateSpaceConfig) -> Result<Self> {
        let StateSpaceConfig {
            hidden,
            heads,
            size,
            dim,
            many,
            norm,
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let exact = |part, shape: &[usize]| weights.tensor_as(&name(part), shape, DType::F32);
        let norm = |part| weights.rms_norm(&name(part), dim, norm);
        let bias = |part| -> Result<_> {
            Ok(exact(part, &[heads, many, dim])?.reshape([1, heads, many, dim])?)
        };
        let by_pair = |part| -> Result<_> {
            Ok(exact(part, &[heads, many, size])?.reshape([1, heads, many, size])?)
        };
        let parts = [size, size, 1, 1, 1].map(|part| part * heads);
        let device = weights.device();
        let unseen = |query: usize, pair: usize| if pair > query { 1.0_f32 } else { 0.0 };
        let unseen: Vec<_> = (0..many * many)
            .map(|i| unseen(i / many, i % many))
            .collect();
        let last = |channels: usize| {
            let rows = [vec![1.0_f32; channels], vec![0.0; channels]].concat();
            Tensor::from_slice(&rows, [2, channels], device)
        };
        let numbers = 2 * many * dim + config.turning();
        Ok(Self {
            each: weights.reordered(&name("in_proj"), &by_part(heads, &parts), hidden)?,
            shared: weights.linear(&name("in_proj_dyn"), numbers, hidden, false)?,
            norms: [norm("B_norm.norm")?, norm("C_norm.norm")?],
            bias: cat(&[&bias("B_bias")?, &bias("C_bias")?], 2)?,
            speed: exact("dt_bias", &[heads])?,
            values: by_pair("in_proj_mimo_x")?,
            gates: by_pair("in_proj_mimo_z")?,
            results: by_pair("out_proj_mimo")?,
            around: exact("D", &[heads])?.reshape([1, heads, 1, 1])?,
            unseen: Tensor::from_slice(&unseen, [1, 1, many, many], device)?,
            last: [last(heads * many * dim)?, last(heads * size + heads)?],
            device: device.clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    /// The keys and queries of each head, as `[length, heads, 2 * many, dim]`
    fn turned(
        &self,
        shared: &Tensor,
        speed: &Tensor,
        step: &Step,
        sums: &Tensor,
    ) -> nn::Result<Tensor> {
        let StateSpaceConfig {
            heads, dim, many, ..
        } = self.config;
        let (length, turning, half) = (shared.shape()[0], self.config.turning(), dim / 2);
        let part = |which: usize| {
            let part = shared.slice(1, which * many * dim..(which + 1) * many * dim)?;
            self.norms[which].forward(&part.reshape([length, many, dim])?)
        };
        let both = cat(&[&part(0)?, &part(1)?], 1)?.cast(DType::F32)?;
        let both = add(&both.reshape([length, 1, 2 * many, dim])?, &self.bias)?;

        // All angles until now are added up, in full turns.
        let turns = shared.slice(1, 2 * many * dim..shared.shape()[1])?;
        let turns = tanh(&turns.cast(DType::F32)?)?.reshape([length, 1, turning])?;
        let speed = affine(&speed.reshape([length, heads, 1])?, 0.5, 0.0)?;
        let turns = mul(&turns, &speed)?;
        let ones =
            |shape: &[usize]| affine(&Tensor::zeros(shape, DType::F32, &self.device)?, 1.0, 1.0);
        let (one, rate) = (ones(&[length, 1, 1])?, ones(&[length, heads])?);
        let turns = selective_scan(&one, &one, &turns, &rate, &rate, sums, step.pages)?;
        let [cos, sin] = cos_sin(&turns.reshape([length, heads, 1, turning])?)?;

        let (a, b) = (
            both.slice(3, 0..turning)?,
            both.slice(3, half..half + turning)?,
        );
        let first = sub(&mul(&a, &cos)?, &mul(&b, &sin)?)?;
        let second = add(&mul(&a, &sin)?, &mul(&b, &cos)?)?;
        let rest = both.slice(3, turning..half)?;
        cat(
            &[&first, &rest, &second, &both.slice(3, half + turning..dim)?],
            3,
        )
    }

    pub fn forward(&self, x: &Tensor, step: &Step, caches: &[LayerCache]) -> nn::Result<Tensor> {
        let StateSpaceConfig {
            heads,
            size,
            dim,
            many,
            ..
        } = self.config;
        let (length, wide) = (x.shape()[0], heads * size);
        let [last_keys, last_values] = &caches[0].parts;
        let [sums, tables] = &caches[1].parts;

        let each = self.each.forward(x)?.cast(DType::F32)?;
        let gates = each.slice(1, 0..wide)?.reshape([length, heads, 1, size])?;
        let value = each.slice(1, wide..2 * wide)?;
        let number =
            |which: usize| each.slice(1, 2 * wide + which * heads..2 * wide + (which + 1) * heads);
        let speed = softplus(&add(&number(0)?, &self.speed)?)?;
        let fade = clamp(&softplus(&number(1)?)?, SLOWEST, f32::INFINITY)?;
        let keep = exp(&affine(&mul(&fade, &speed)?, -1.0, 0.0)?)?;
        // How much of its pairs a token writes at once, and how much of the last ones
        let now = mul(&sigmoid(&number(2)?)?, &speed)?;
        let again = sub(&speed, &now)?;

        let both = self.turned(&self.shared.forward(x)?, &speed, step, sums)?;
        let (k, q) = (both.slice(2, 0..many)?, both.slice(2, many..2 * many)?);
        let pairs = |value: &Tensor| mul(&value.reshape([length, heads, 1, size])?, &self.values);
        let v = pairs(&value)?;

        // The same of the token before
        let shape = [length, heads * many * dim];
        let old_k = causal_conv1d(&k.reshape(shape)?, &self.last[0], last_keys, step.pages)?;
        let old_k = old_k.reshape([length, heads, many, dim])?;
        let kept = cat(&[&value, &now], 1)?;
        let old = causal_conv1d(&kept, &self.last[1], last_values, step.pages)?;
        let old_v = pairs(&old.slice(1, 0..wide)?)?;
        let written = add(&old.slice(1, wide..wide + heads)?, &again)?;
        let written = mul(&written, &keep)?;

        // Each token is `many` positions, and the table fades at the first one.
        let positions = |x: &Tensor| {
            let last = x.shape()[3];
            x.transpose(1, 2)?.reshape([length * many, heads, last])
        };
        let ones = Tensor::zeros([length, many - 1, heads], DType::F32, &self.device)?;
        let first = keep.reshape([length, 1, heads])?;
        let decay = cat(&[&first, &affine(&ones, 1.0, 1.0)?], 1)?;
        let same = Tensor::zeros([1, many, 1], DType::F32, &self.device)?;
        let rate = add(&written.reshape([length, 1, heads])?, &same)?;
        let shape = [length * many, heads];
        let y = selective_scan(
            &positions(&q)?,
            &positions(&old_k)?,
            &positions(&old_v)?,
            &decay.reshape(shape)?,
            &rate.reshape(shape)?,
            tables,
            step.several(many)?,
        )?;
        let y = y.reshape([length, many, heads, size])?.transpose(1, 2)?;

        let by_query = |k: &Tensor, rate: &Tensor| {
            let scores = matmul(&q, &k.transpose(2, 3)?)?;
            mul(&scores, &rate.reshape([length, heads, 1, 1])?)
        };
        let scores = mul(&by_query(&old_k, &written)?, &self.unseen)?;
        let y = add(&y, &matmul(&scores, &old_v)?)?;
        let y = add(&y, &matmul(&by_query(&k, &now)?, &v)?)?;
        let y = add(&y, &mul(&v, &self.around)?)?;
        let y = mul(&y, &silu(&mul(&gates, &self.gates)?)?)?;
        let y = sum(&mul(&y, &self.results)?, 2)?;
        y.reshape([length, wide])?.cast(self.dtype)
    }

    pub fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let StateSpaceConfig {
            heads,
            size,
            dim,
            many,
            ..
        } = self.config;
        let slots = room.sequences;
        // The values in the tables are too large for `F16`, and fade too slowly for `BF16`.
        let empty = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &self.device);
        Ok(vec![
            LayerCache {
                per: Per::Sequence,
                parts: [
                    empty(&[slots, 1, heads * many * dim])?,
                    empty(&[slots, 1, heads * size + heads])?,
                ],
            },
            LayerCache {
                per: Per::Sequence,
                parts: [
                    empty(&[slots, heads, 1, self.config.turning()])?,
                    empty(&[slots, heads, dim, size])?,
                ],
            },
        ])
    }
}
