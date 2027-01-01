use nn::Device;
use serde_json::Value;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, Gates, Rope, RouterConfig, Shares, Total},
};

/// How a layer looks at other positions.
pub(super) enum Kind {
    Attention(Box<AttentionConfig>),
    Convolution,
}

/// The settings of all LFM models.
pub(super) struct Config {
    pub sizes: Sizes,
    pub kinds: Vec<Kind>,
    /// How many positions the convolution sees
    pub window: usize,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    /// With the number of the first layer that has them
    pub experts: Option<(usize, ExpertsConfig)>,
    /// Whether the result of each part is normalized, too
    pub norm_both: bool,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let eps: Value = settings.required("norm_eps")?;
        settings.default("rms_norm_eps", eps);
        let tied = settings.optional("tie_embedding")?.unwrap_or(true);
        settings.default("tie_word_embeddings", tied);
        let sizes = Sizes::read(&mut settings)?;
        settings.only("conv_bias", false)?;
        settings.only("attention_bias", false)?;
        settings.only("block_use_swiglu", true)?;
        settings.only("use_pos_enc", true)?;

        let kinds = kinds(&mut settings, &sizes, device)?;
        let norm_both = settings.optional("use_sandwich_norm")?.unwrap_or(false);
        let window = settings.size("conv_L_cache")?;
        let inner = inner(&mut settings)?;
        let experts = if settings.has("num_experts") {
            settings.only("use_expert_bias", true)?;
            settings.only("norm_topk_prob", true)?;
            let first = settings.required("num_dense_layers")?;
            let router = RouterConfig {
                total: Some(Total {
                    sum: settings.required("routed_scaling_factor")?,
                    eps: 1e-6,
                }),
                together: false,
                prefers_early: false,
                groups: None,
            };
            let experts = ExpertsConfig {
                shares: Shares::Router(router),
                ..ExpertsConfig::read(&mut settings, &sizes)?
            };
            Some((first, experts))
        } else {
            None
        };
        // Other names for the same numbers, and settings that are only for training
        settings.ignore(&["num_heads", "theta"]);
        for start in ["block_", "conv_", "ffn_", "sequence_parallel_"] {
            settings.ignore_parts(start);
        }
        settings.finish()?;
        Ok(Self {
            sizes,
            kinds,
            window,
            inner,
            experts,
            norm_both,
        })
    }
}

fn kinds(settings: &mut Settings, sizes: &Sizes, device: &Device) -> Result<Vec<Kind>> {
    let indices: Option<Vec<usize>> = settings.optional("full_attn_idxs")?;
    let types = match (settings.layer_types(sizes.layers)?, indices) {
        (Some(types), _) => types,
        (None, Some(indices)) => {
            let kind = |index| match indices.contains(&index) {
                true => "full_attention".to_owned(),
                false => "conv".to_owned(),
            };
            (0..sizes.layers).map(kind).collect()
        }
        (None, None) => return Err(Error::Config("`layer_types` is missing".into())),
    };

    let gated_heads = settings.optional("use_attention_gate")?;
    let attention = |rope, window| AttentionConfig {
        norm: Some(sizes.norm),
        gates: gated_heads.unwrap_or(false).then_some(Gates::Heads),
        window,
        ..AttentionConfig::new(sizes, rope)
    };
    let (full, near) = match settings.optional("sliding_window")? {
        None => (Rope::read(settings, sizes, device)?, None),
        Some(window) => {
            let [full, near] = ropes(settings, sizes, device)?;
            (full, Some(attention(near, Some(window))))
        }
    };
    let full = attention(full, None);
    let kinds = types.iter().map(|kind| match (kind.as_str(), &near) {
        ("conv", _) => Ok(Kind::Convolution),
        ("full_attention", _) => Ok(Kind::Attention(Box::new(full.clone()))),
        ("sliding_attention", Some(near)) => Ok(Kind::Attention(Box::new(near.clone()))),
        (other, _) => Err(unknown_layer(other)),
    });
    kinds.collect()
}

/// For layers that see all positions, and for the others
fn ropes(settings: &mut Settings, sizes: &Sizes, device: &Device) -> Result<[Rope; 2]> {
    let missing = || Error::Config("`rope_parameters` is missing".into());
    let mut groups = settings.group("rope_parameters")?.ok_or_else(missing)?;
    let mut rope = |kind| {
        let mut group = groups.group(kind)?.ok_or_else(missing)?;
        // Only a part of each query and key can turn. The rest stays as it is in Liquid
        // AI's own code, which has another name elsewhere.
        group.only("rope_type", "default")?;
        group.default("rope_type", "proportional");
        Rope::of_layers(group, sizes.head_dim, device)
    };
    Ok([rope("full_attention")?, rope("sliding_attention")?])
}

fn inner(settings: &mut Settings) -> Result<usize> {
    let inner = match settings.optional("block_ff_dim")? {
        Some(inner) => {
            settings.ignore(&["intermediate_size"]);
            inner
        }
        None => settings.size("intermediate_size")?,
    };
    if !settings
        .optional("block_auto_adjust_ff_dim")?
        .unwrap_or(false)
    {
        return Ok(inner);
    }
    // The setting is for layers without gates, which have a third fewer weights.
    let factor: f64 = settings.required("block_ffn_dim_multiplier")?;
    let step = settings.size("block_multiple_of")?;
    let inner = (factor * (2 * inner / 3) as f64) as usize;
    Ok(inner.next_multiple_of(step))
}
