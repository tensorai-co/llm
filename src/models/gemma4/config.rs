use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::Rope,
};

/// What the attention of a layer looks like.
#[derive(Clone)]
pub(in crate::models) struct Attention {
    pub heads: usize,
    pub key_heads: usize,
    pub head_dim: usize,
    pub rope: Rope,
    /// How many of the last positions each one sees, if not all of them
    pub window: Option<usize>,
    /// Whether the values are the keys, before they are normalized
    pub values_are_keys: bool,
}

pub(super) struct ExpertsConfig {
    pub count: usize,
    pub per_token: usize,
    pub inner: usize,
}

/// Which attention a layer has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::models) enum Kind {
    /// To the last positions
    Sliding,
    Full,
}

/// The settings of all Gemma 4 models.
pub(super) struct Config {
    pub sizes: Sizes,
    pub kinds: Vec<Kind>,
    pub sliding: Attention,
    pub full: Attention,
    /// The layers from this one on use the keys and values of an earlier one.
    pub first_shared: usize,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    /// The same for layers that use the keys of others
    pub inner_shared: usize,
    pub experts: Option<ExpertsConfig>,
    /// How many values each layer gets for each token, besides the result of the layer
    /// before
    pub extra: Option<usize>,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.factors.embedding = (sizes.hidden as f32).sqrt();
        sizes.factors.limit = settings.optional("final_logit_softcapping")?;
        settings.only("hidden_activation", "gelu_pytorch_tanh")?;
        settings.only("attention_bias", false)?;
        // Only the tokens of a picture see later ones.
        if settings.has("use_bidirectional_attention") {
            let kind: Option<String> = settings.optional("use_bidirectional_attention")?;
            if let Some(kind) = kind.filter(|kind| kind != "vision") {
                let message = format!("attention in both directions (\"{kind}\") is not supported");
                return Err(Error::Config(message));
            }
        }

        let (kinds, first_shared) = read_kinds(&mut settings, sizes.layers)?;
        let sources = (first_shared..sizes.layers).map(|index| source(&kinds, first_shared, index));
        sizes.together = sources.min().map(|first| first..sizes.layers);

        let mut ropes = settings
            .required("rope_parameters")
            .map(Settings::from_map)?;
        let mut rope = |name, head_dim| -> Result<_> {
            let missing = || Error::Config(format!("`rope_parameters` has no `{name}`"));
            Rope::of_layers(ropes.group(name)?.ok_or_else(missing)?, head_dim, device)
        };
        let sliding = Attention {
            heads: sizes.heads,
            key_heads: sizes.key_heads,
            head_dim: sizes.head_dim,
            rope: rope("sliding_attention", sizes.head_dim)?,
            window: Some(settings.size("sliding_window")?),
            values_are_keys: false,
        };
        let head_dim = settings.optional("global_head_dim")?.unwrap_or(512);
        let key_heads = settings.optional("num_global_key_value_heads")?;
        let values_are_keys = settings.optional("attention_k_eq_v")?.unwrap_or(false);
        let full = Attention {
            key_heads: key_heads
                .filter(|_| values_are_keys)
                .unwrap_or(sizes.key_heads),
            head_dim,
            rope: rope("full_attention", head_dim)?,
            window: None,
            values_are_keys,
            ..sliding.clone()
        };
        ropes.finish()?;

        let inner = settings.size("intermediate_size")?;
        let is_wide: bool = settings.optional("use_double_wide_mlp")?.unwrap_or(false);

        let has_experts: bool = settings.optional("enable_moe_block")?.unwrap_or(false);
        let experts = if has_experts {
            Some(ExpertsConfig {
                count: settings.size("num_experts")?,
                per_token: settings.size("top_k_experts")?,
                inner: settings.size("moe_intermediate_size")?,
            })
        } else {
            None
        };
        let extra = settings.optional("hidden_size_per_layer_input")?;
        let extra = extra.filter(|&size| size > 0);
        let vocabulary = settings.optional("vocab_size_per_layer_input")?;
        if extra.is_some() && vocabulary.is_some_and(|size: usize| size != sizes.vocabulary) {
            let message = "`vocab_size_per_layer_input` has to be `vocab_size`";
            return Err(Error::Config(message.into()));
        }
        settings.finish()?;
        Ok(Self {
            sizes,
            kinds,
            sliding,
            full,
            first_shared,
            inner,
            inner_shared: inner * if is_wide { 2 } else { 1 },
            experts,
            extra,
        })
    }

    /// See [`source`].
    pub fn source(&self, index: usize) -> usize {
        source(&self.kinds, self.first_shared, index)
    }
}

/// The layer whose keys and values this one uses. Without sharing, it is the same one.
pub(in crate::models) fn source(kinds: &[Kind], first_shared: usize, index: usize) -> usize {
    if index < first_shared {
        return index;
    }
    let mut earlier = kinds[..first_shared].iter();
    let same = earlier.rposition(|kind| *kind == kinds[index]);
    same.expect("the settings were checked")
}

/// What each layer is, and how many of them have their own keys and values
pub(in crate::models) fn read_kinds(
    settings: &mut Settings,
    layers: usize,
) -> Result<(Vec<Kind>, usize)> {
    let types = settings.layer_types(layers)?;
    let types = types.ok_or_else(|| Error::Config("`layer_types` is missing".into()))?;
    let kinds = types.iter().map(|kind| match kind.as_str() {
        "sliding_attention" => Ok(Kind::Sliding),
        "full_attention" => Ok(Kind::Full),
        other => Err(unknown_layer(other)),
    });
    let kinds: Vec<_> = kinds.collect::<Result<_>>()?;
    let shared = settings.optional("num_kv_shared_layers")?.unwrap_or(0);
    let first_shared = layers.saturating_sub(shared);
    let is_missing = |kind| !kinds[..first_shared].contains(kind);
    if kinds[first_shared..].iter().any(is_missing) {
        let message = "`num_kv_shared_layers` leaves no layer to share from";
        return Err(Error::Config(message.into()));
    }
    Ok((kinds, first_shared))
}
