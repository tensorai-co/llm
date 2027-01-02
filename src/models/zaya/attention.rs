use nn::{
    AttentionOptions, DType, Device, Linear, Pages, Tensor, add, affine, attention, cat,
    causal_conv1d, matmul, mean, mul, rms_norm,
};

use super::config::AttentionConfig;
use crate::{
    Result,
    decoder::{LayerCache, Per, Room},
    weights::Weights,
};

/// Attention where queries, keys and values also depend on the positions just before.
///
/// The paper calls it compressed convolutional attention.
pub(super) struct Attention {
    config: AttentionConfig,
    /// Queries, keys, the first and the second half of the values, next to each other
    input: Linear,
    /// For the last position and this one, a weight for each query and key. After them, the
    /// second half of the values takes everything from the last position.
    mixing: Tensor,
    /// Everything from the last position
    delay: Tensor,
    /// For each head, a matrix for the last position and one for this one, below each other
    joining: Tensor,
    /// `[heads, 1, head_dim]`
    offset: Tensor,
    /// A factor for each key head
    key_factors: Tensor,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl Attention {
    pub fn open(weights: &Weights, name: &str, mut config: AttentionConfig) -> Result<Self> {
        config.rope = config.rope.to_device(weights.device())?;
        let AttentionConfig {
            hidden,
            heads,
            key_heads,
            head_dim,
            ..
        } = config;
        let (all, half) = (heads + key_heads, key_heads * head_dim / 2);
        let channels = all * head_dim;
        let name = |part: &str| format!("{name}.{part}");
        let device = weights.device();
        let input = [
            ("q_proj", heads * head_dim),
            ("k_proj", key_heads * head_dim),
            ("v_proj_current", half),
            ("v_proj_delayed", half),
        ];
        let input = input.map(|(part, out)| (name(&format!("qkv_proj.{part}")), out));

        let depthwise = name("qkv_proj.conv_qk_depthwise");
        let weight = weights.convolution(&[(depthwise.clone(), channels)], 2)?;
        let rows = |first: f32, second: f32, count| {
            let values = [vec![first; count], vec![second; count]].concat();
            Tensor::from_slice(&values, [2, count], device)?.cast(weights.dtype())
        };

        // `[channels, head_dim, 2]`, where the last position comes first
        let grouped = name("qkv_proj.conv_qk_grouped");
        let exact = |name: String, shape: &[usize]| weights.tensor_as(&name, shape, DType::F32);
        let joining = exact(format!("{grouped}.weight"), &[channels, head_dim, 2])?;
        let joining = joining.reshape([all, head_dim, head_dim, 2])?;
        // `[heads, 2, inputs, outputs]`
        let joining = joining.transpose(1, 3)?;
        let joining = joining.reshape([all, 2 * head_dim, head_dim])?;

        // What the first bias turns into. It also applies before the first position.
        let bias = exact(format!("{depthwise}.bias"), &[channels])?;
        let bias = bias.reshape([all, 1, head_dim])?;
        let bias = matmul(&cat(&[&bias, &bias], 2)?, &joining)?;
        let own = exact(format!("{grouped}.bias"), &[channels])?;
        let offset = add(&bias, &own.reshape([all, 1, head_dim])?)?;

        let factors = weights.tensor(&name("qk_norm.temp"), &[key_heads])?;
        Ok(Self {
            input: weights.joined(&input, hidden, false)?,
            mixing: cat(&[&weight, &rows(1.0, 0.0, half)?], 1)?,
            delay: rows(1.0, 0.0, channels)?,
            joining: joining.cast(weights.dtype())?,
            offset: offset.cast(weights.dtype())?,
            key_factors: factors.reshape([key_heads, 1, 1])?,
            output: weights.linear(&name("o_proj"), hidden, heads * head_dim, false)?,
            device: device.clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    pub fn forward(&self, x: &Tensor, pages: &Pages, caches: &[LayerCache]) -> nn::Result<Tensor> {
        let AttentionConfig {
            heads,
            key_heads,
            head_dim,
            ref rope,
            ..
        } = self.config;
        let [positions, states] = caches else {
            unreachable!("`cache` makes two");
        };
        let length = x.shape()[0];
        let (all, half) = (heads + key_heads, key_heads * head_dim / 2);
        let channels = all * head_dim;
        let new = self.input.forward(x)?;
        let part = |start, size| new.slice(1, start..start + size);

        // Every head gets the mean of a query and its key directly.
        let each = heads / key_heads;
        let q = part(0, heads * head_dim)?.reshape([length, key_heads, each, head_dim])?;
        let k = part(heads * head_dim, key_heads * head_dim)?;
        let k = k.reshape([length, key_heads, 1, head_dim])?;
        let q = affine(&add(&q, &k)?, 0.5, 0.0)?;
        let k = mean(&q, 2)?;
        let direct = cat(&[&q.reshape([length, heads, head_dim])?, &k], 1)?;

        // The rest depends on this position and on the two before it.
        let [recent, mixed] = &states.parts;
        let last = part(channels + half, half)?;
        let moving = cat(&[&part(0, channels)?, &last], 1)?;
        let moved = causal_conv1d(&moving, &self.mixing, recent, pages)?;
        let now = moved.slice(1, 0..channels)?;
        let before = causal_conv1d(&now, &self.delay, mixed, pages)?;
        let of_heads = |x: &Tensor| x.reshape([length, all, head_dim]);
        let both = cat(&[&of_heads(&before)?, &of_heads(&now)?], 2)?;
        let both = both.transpose(0, 1)?;
        let joined = add(&matmul(&both, &self.joining)?, &self.offset)?;
        let heads_first = add(&joined, &direct.transpose(0, 1)?)?;

        let even = rms_norm(&heads_first, None, f32::MIN_POSITIVE)?;
        let q = even.slice(0, 0..heads)?;
        let k = mul(&even.slice(0, heads..all)?, &self.key_factors)?;
        let whole = |x: &Tensor| x.reshape([1, x.shape()[0], length, head_dim]);
        let (q, k) = (whole(&q)?, whole(&k)?);

        let delayed = moved.slice(1, channels..channels + half)?;
        let v = cat(&[&part(channels, half)?, &delayed], 1)?;
        let v = v
            .reshape([1, length, key_heads, head_dim])?
            .transpose(1, 2)?;

        let place = pages.positions();
        let (q, k) = (rope.turn_queries(&q, place)?, rope.turn(&k, place)?);
        let [keys, values] = &positions.parts;
        keys.index_copy(2, pages.slots(), &k)?;
        values.index_copy(2, pages.slots(), &v)?;
        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        options.window = self.config.window;
        let y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        self.output.forward(&y.reshape([length, heads * head_dim])?)
    }

    /// For keys and values, and for what the next position needs from the last ones
    pub fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let AttentionConfig {
            heads,
            key_heads,
            head_dim,
            ..
        } = self.config;
        let empty = |shape: &[usize]| Tensor::zeros(shape, self.dtype, &self.device);
        let positions = [1, key_heads, room.positions, head_dim];
        let channels = (heads + key_heads) * head_dim;
        let state = |channels| empty(&[room.sequences, 1, channels]);
        let states = [
            state(channels + key_heads * head_dim / 2)?,
            state(channels)?,
        ];
        Ok(vec![
            LayerCache {
                per: Per::Position,
                parts: [empty(&positions)?, empty(&positions)?],
            },
            LayerCache {
                per: Per::Sequence,
                parts: states,
            },
        ])
    }
}
