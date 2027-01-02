use nn::{
    AttentionOptions, DType, Device, Linear, NewHeads, Pages, RmsNorm, Tensor, Weight, affine,
    attention, glu, grouped_linear, mul, rms_norm, silu, softplus, store_heads, weighted_sum,
};

use super::{Rope, Router, RouterConfig};
use crate::{
    Result,
    config::{Norm, Settings, Sizes, unknown_layer},
    decoder::{LayerCache, Mixer, Per, Room, times},
    weights::Weights,
};

/// How each position decides how much of each result to keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gates {
    /// The gates of each head come after its query, from the same layer.
    Queries,
    /// The same number of gates, from a layer of their own
    Values,
    /// One for each head, from a layer of their own
    Heads,
}

/// Settings of attention where each position chooses a few layers that give its values.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ValueExpertsConfig {
    pub count: usize,
    pub per_token: usize,
    pub router: RouterConfig,
}

/// The layers for the values, as one weight, and what chooses them
struct ValueExperts {
    router: Router,
    layers: Weight,
}

impl ValueExperts {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let (experts, shares) = self.router.forward(x)?;
        let y = silu(&grouped_linear(x, &self.layers, None, &experts)?)?;
        weighted_sum(&y, &shares)
    }
}

/// What differs between models in [`Attention`].
#[derive(Clone)]
pub(crate) struct AttentionConfig {
    pub hidden: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub head_dim: usize,
    /// Without it, the layer does not know where each position is.
    pub rope: Option<Rope>,
    /// Whether queries, keys and values have a bias
    pub bias: bool,
    /// Whether the last layer has a bias
    pub output_bias: bool,
    /// For normalized queries and keys
    pub norm: Option<Norm>,
    /// Whether they turn before that, and not after it
    pub norm_after_rope: bool,
    /// Whether that is over all heads together, and not over each one
    pub joint_norm: bool,
    /// Whether each head has weights of its own there
    pub head_weights: bool,
    pub gates: Option<Gates>,
    /// If gates go through `softplus`, which can also make results larger, and not through
    /// `sigmoid`: how sharply it bends
    pub open_gates: Option<f32>,
    /// How many of the last positions each one sees; the default is all of them
    pub window: Option<usize>,
    /// Multiplies the product of queries and keys. The default depends on the size of
    /// a head.
    pub scale: Option<f32>,
    /// Whether attention can also go nowhere, with a learned score for each head
    pub sinks: bool,
    /// For what goes into the last layer
    pub output_norm: Option<Norm>,
    /// If the values are from experts
    pub value_experts: Option<ValueExpertsConfig>,
    /// If each value of a query has a learned factor for after it has turned: the file has
    /// the root of it, which still has to be multiplied with this number.
    pub query_factors: Option<f32>,
}

impl AttentionConfig {
    /// The settings of each layer, for models where some layers see only the last positions.
    /// Both kinds have their own `rope`, and `change` does the rest for both.
    ///
    /// Without `layer_types`, each layer with a number that `sliding_window_pattern` divides
    /// sees all of them.
    pub fn of_layers(
        settings: &mut Settings,
        sizes: &Sizes,
        device: &Device,
        change: impl Fn(Self) -> Self,
    ) -> Result<Vec<Self>> {
        // `layer_types` says the same.
        settings.ignore(&["max_window_layers", "use_sliding_window"]);
        let [full, near] = Rope::read_both(settings, sizes, device)?;
        let full = change(Self::new(sizes, full));
        let near = Self {
            window: settings.optional("sliding_window")?,
            ..change(Self::new(sizes, near))
        };
        let mut every: Option<usize> = None;
        for name in ["sliding_window_pattern", "_sliding_window_pattern"] {
            every = settings.optional(name)?.or(every);
        }
        let Some(types) = settings.layer_types(sizes.layers)? else {
            let is_full = |index: usize| every.is_none_or(|every| index.is_multiple_of(every));
            let kind = |index| if is_full(index) { &full } else { &near };
            return Ok((1..=sizes.layers).map(kind).cloned().collect());
        };
        let kinds = types.iter().map(|kind| match kind.as_str() {
            "full_attention" => Ok(full.clone()),
            "sliding_attention" => Ok(near.clone()),
            other => Err(unknown_layer(other)),
        });
        kinds.collect()
    }

    pub fn new(sizes: &Sizes, rope: impl Into<Option<Rope>>) -> Self {
        Self {
            hidden: sizes.hidden,
            heads: sizes.heads,
            key_heads: sizes.key_heads,
            head_dim: sizes.head_dim,
            rope: rope.into(),
            bias: false,
            output_bias: false,
            norm: None,
            norm_after_rope: false,
            joint_norm: false,
            head_weights: false,
            gates: None,
            open_gates: None,
            value_experts: None,
            window: None,
            scale: None,
            sinks: false,
            output_norm: None,
            query_factors: None,
        }
    }
}

/// Attention to earlier positions, with rotary position embeddings.
pub(crate) struct Attention {
    config: AttentionConfig,
    /// Queries, keys, values and gates, next to each other
    input: Linear,
    /// The gates for each head, if they are not in `input`
    gate: Option<Linear>,
    value_experts: Option<ValueExperts>,
    output: Linear,
    output_norm: Option<RmsNorm>,
    /// For queries and keys
    norms: Option<(RmsNorm, RmsNorm)>,
    /// The same if each head has weights of its own, as `[heads, head_dim]`, and the small
    /// number of these norms
    head_norms: Option<([Tensor; 2], f32)>,
    sinks: Option<Tensor>,
    /// `[heads, 1, head_dim]`
    query_factors: Option<Tensor>,
    device: Device,
    dtype: DType,
}

impl Attention {
    pub fn open(weights: &Weights, name: &str, mut config: AttentionConfig) -> Result<Self> {
        let rope = config.rope.take();
        let rope = rope.map(|rope| rope.to_device(weights.device()));
        config.rope = rope.transpose()?;
        let AttentionConfig {
            hidden, head_dim, ..
        } = config;
        let results = config.heads * head_dim;
        let keys = config.key_heads * head_dim;
        let after_queries = config.gates == Some(Gates::Queries);
        let queries = results * if after_queries { 2 } else { 1 };
        let name = |part: &str| format!("{name}.{part}");
        // Some files already have queries, keys and values as one matrix.
        let mut inputs = if weights.has(&name("qkv_proj.weight")) {
            vec![("qkv_proj", queries + 2 * keys)]
        } else if config.value_experts.is_some() {
            vec![("q_proj", queries), ("k_proj", keys)]
        } else {
            vec![("q_proj", queries), ("k_proj", keys), ("v_proj", keys)]
        };
        let own_gates = match config.gates {
            Some(Gates::Heads) => Some(config.heads),
            Some(Gates::Values) => Some(results),
            Some(Gates::Queries) | None => None,
        };
        inputs.extend(own_gates.map(|gates| ("g_proj", gates)));
        let inputs: Vec<_> = inputs
            .iter()
            .map(|&(part, out)| (name(part), out))
            .collect();
        // The gates are small, so they may have more bits than the rest.
        let mut joined = &inputs[..];
        let mut gate = None;
        if let (true, Some((last, others))) = (own_gates.is_some(), inputs.split_last())
            && !weights.can_join(&inputs)
        {
            joined = others;
            gate = Some(weights.linear(&last.0, last.1, hidden, config.bias)?);
        }
        let one = |part, heads, norm| {
            let heads = if config.joint_norm { heads } else { 1 };
            weights.rms_norm(&name(part), heads * head_dim, norm)
        };
        // Some files have the gates as well, before the rest.
        let all = name("gqkv_proj");
        let has_all = weights.has(&format!("{all}.weight"));
        let all = (has_all && !config.bias).then(|| {
            let order = [results..2 * results + 2 * keys, 0..results];
            weights.reordered(&all, &order, hidden)
        });
        let norms = |norm| -> Result<_> {
            let q = one("q_norm", config.heads, norm)?;
            Ok((q, one("k_norm", config.key_heads, norm)?))
        };
        let head_norms = |norm: Norm| -> Result<_> {
            let one = |part, heads| weights.tensor(&name(part), &[heads, head_dim]);
            let both = [
                one("q_weight", config.heads)?,
                one("k_weight", config.key_heads)?,
            ];
            Ok((both, norm.eps))
        };
        let own = config.norm.filter(|_| config.head_weights);
        let shared = config.norm.filter(|_| !config.head_weights);
        weights.turn_heads(&name("q_proj"), config.heads, head_dim);
        weights.turn_heads(&name("k_proj"), config.key_heads, head_dim);
        let output_norm = |norm| weights.rms_norm(&name("output_norm"), results, norm);
        let sinks = || weights.tensor(&name("sinks"), &[config.heads]);
        let query_factors = |factor| -> Result<_> {
            let roots = weights.tensor_as(&name("q_factors"), &[results], DType::F32)?;
            let factors = affine(&mul(&roots, &roots)?, factor * factor, 0.0)?;
            let factors = factors.reshape([config.heads, 1, head_dim])?;
            Ok(factors.cast(weights.dtype())?)
        };
        let value_experts = |config: ValueExpertsConfig| -> Result<_> {
            let layer = |index| name(&format!("v_experts.{index}"));
            let layers: Vec<_> = (0..config.count).map(layer).collect();
            let sizes = [config.count, hidden];
            let router = name("v_router");
            Ok(ValueExperts {
                router: Router::open(weights, &router, sizes, config.per_token, config.router)?,
                layers: weights.stack(&layers, keys, hidden)?,
            })
        };
        Ok(Self {
            value_experts: config.value_experts.map(value_experts).transpose()?,
            input: match all {
                Some(all) => all?,
                None => weights.joined(joined, hidden, config.bias)?,
            },
            gate,
            output: weights.linear(&name("o_proj"), hidden, results, config.output_bias)?,
            output_norm: config.output_norm.map(output_norm).transpose()?,
            norms: shared.map(norms).transpose()?,
            head_norms: own.map(head_norms).transpose()?,
            sinks: config.sinks.then(sinks).transpose()?,
            query_factors: config.query_factors.map(query_factors).transpose()?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Attention {
    /// The same as [`Mixer::forward`]. With `ahead`, each position also sees the later ones of
    /// the same step.
    pub fn forward_ahead(
        &self,
        x: &Tensor,
        pages: &Pages,
        cache: &LayerCache,
        ahead: bool,
    ) -> nn::Result<Tensor> {
        self.run(x, pages, cache, ahead, None)
    }

    /// The same as [`Mixer::forward`], where each position sees only some blocks of earlier ones.
    /// See [`AttentionOptions::chosen`].
    pub fn forward_chosen(
        &self,
        x: &Tensor,
        pages: &Pages,
        cache: &LayerCache,
        chosen: Option<(Tensor, usize)>,
    ) -> nn::Result<Tensor> {
        self.run(x, pages, cache, false, chosen)
    }

    fn run(
        &self,
        x: &Tensor,
        pages: &Pages,
        cache: &LayerCache,
        ahead: bool,
        chosen: Option<(Tensor, usize)>,
    ) -> nn::Result<Tensor> {
        let AttentionConfig {
            heads,
            key_heads,
            head_dim,
            gates,
            ..
        } = self.config;
        let length = x.shape()[0];
        let after_queries = gates == Some(Gates::Queries);
        let queries = heads * if after_queries { 2 } else { 1 };
        // How many heads have values in `input`
        let value_heads = match self.value_experts {
            Some(_) => 0,
            None => key_heads,
        };
        let parts = queries + key_heads + value_heads;
        let mut all = self.input.forward(x)?;
        let mut gate = None;
        if let Some(kind @ (Gates::Heads | Gates::Values)) = gates {
            let size = parts * head_dim;
            let each = if kind == Gates::Heads { 1 } else { head_dim };
            let gates = match &self.gate {
                Some(layer) => layer.forward(x)?,
                None => all.slice(1, size..size + heads * each)?,
            };
            gate = Some(gates.reshape([1, length, heads, each])?);
            all = all.slice(1, 0..size)?;
        }
        let all = all.reshape([1, length, parts, head_dim])?;
        let part = |start, count| all.slice(2, start..start + count);

        let mut q = part(0, queries)?;
        if after_queries {
            let both = q.reshape([1, length, heads, 2 * head_dim])?;
            q = both.slice(3, 0..head_dim)?;
            gate = Some(both.slice(3, head_dim..2 * head_dim)?);
        }
        let mut k = part(queries, key_heads)?;
        let v = match &self.value_experts {
            Some(experts) => experts
                .forward(x)?
                .reshape([1, length, key_heads, head_dim])?,
            None => part(queries + key_heads, key_heads)?,
        };
        let v = v.transpose(1, 2)?;
        let mut norms = self.norms.as_ref();
        if self.config.joint_norm
            && let Some((q_norm, k_norm)) = norms.take()
        {
            let run = |norm: &RmsNorm, x: &Tensor, heads| {
                let all = norm.forward(&x.reshape([1, length, heads * head_dim])?)?;
                all.reshape([1, length, heads, head_dim])
            };
            (q, k) = (run(q_norm, &q, heads)?, run(k_norm, &k, key_heads)?);
        }
        if let Some(([q_weight, k_weight], eps)) = &self.head_norms {
            q = mul(&rms_norm(&q, None, *eps)?, q_weight)?;
            k = mul(&rms_norm(&k, None, *eps)?, k_weight)?;
        }
        (q, k) = (q.transpose(1, 2)?, k.transpose(1, 2)?);

        let [keys, values] = &cache.parts;
        let (rope, positions) = (self.config.rope.as_ref(), pages.positions());
        let is_usual = !self.config.norm_after_rope;
        if let Some(frequencies) = rope
            .and_then(|rope| rope.plain(positions))
            .filter(|_| is_usual)
        {
            let new = NewHeads {
                query: &q,
                key: &k,
                value: &v,
                norms: norms.map(|(q_norm, k_norm)| (q_norm, k_norm)),
                positions,
                frequencies,
                slots: pages.slots(),
            };
            q = store_heads(new, keys, values)?;
        } else {
            let turn = |q: Tensor, k: Tensor| match rope {
                Some(rope) => {
                    nn::Result::Ok((rope.turn_queries(&q, positions)?, rope.turn(&k, positions)?))
                }
                None => Ok((q, k)),
            };
            if !is_usual {
                (q, k) = turn(q, k)?;
            }
            if let Some((q_norm, k_norm)) = norms {
                (q, k) = (q_norm.forward(&q)?, k_norm.forward(&k)?);
            }
            if is_usual {
                (q, k) = turn(q, k)?;
            }
            keys.index_copy(2, pages.slots(), &k)?;
            values.index_copy(2, pages.slots(), &v)?;
        }
        if let Some(factors) = &self.query_factors {
            q = mul(&q, factors)?;
        }
        let mut scale = self.config.scale;
        // Scaling the products takes no extra time.
        if let Some(rope) = rope.filter(|rope| rope.scale() != 1.0) {
            let before = scale.unwrap_or(1.0 / (head_dim as f32).sqrt());
            scale = Some(before * rope.scale() * rope.scale());
        }
        let mut options = AttentionOptions::new().causal(!ahead).pages(pages.clone());
        options.window = self.config.window;
        options.scale = scale;
        options.sink = self.sinks.clone();
        options.chosen = chosen;
        let mut y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        if let Some(gate) = gate {
            y = if let Some(bend) = self.config.open_gates {
                let gate = softplus(&times(gate.cast(DType::F32)?, bend)?)?;
                mul(&y, &times(gate, bend.recip())?.cast(self.dtype)?)?
            } else {
                glu(&y, &gate)?
            };
        }
        let mut y = y.reshape([length, heads * head_dim])?;
        if let Some(norm) = &self.output_norm {
            y = norm.forward(&y)?;
        }
        self.output.forward(&y)
    }
}

impl Mixer for Attention {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        self.forward_ahead(x, pages, cache, false)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let AttentionConfig {
            key_heads,
            head_dim,
            ..
        } = self.config;
        let shape = [1, key_heads, room.positions, head_dim];
        let empty = || Tensor::zeros(shape, self.dtype, &self.device);
        Ok(LayerCache {
            per: Per::Position,
            parts: [empty()?, empty()?],
        })
    }
}
