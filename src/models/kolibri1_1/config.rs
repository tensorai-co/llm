use nn::Device;

use super::index::IndexConfig;
use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, Rope, RouterConfig, Shares},
};

/// What a layer does with other positions
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Look {
    /// At the last ones
    Near,
    /// At the ones that the index finds
    Indexed {
        /// The layer whose keys and values it uses
        source: usize,
        /// Whether it chooses the groups that later layers look at, too
        chooses_groups: bool,
        /// Whether a layer that does so uses the keys of this one
        keeps_groups: bool,
    },
}

pub(super) struct Config {
    pub sizes: Sizes,
    /// For layers that see the last positions
    pub near: AttentionConfig,
    pub index: IndexConfig,
    /// For each layer
    pub looks: Vec<Look>,
    /// The layers without experts, and the values between the two layers there
    pub plain: (Vec<usize>, usize),
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("norm_topk_prob", false)?;
        // Without it, the keys and values that the index finds would not be rounded.
        settings.only("kv_cache_qat", true)?;
        // `layer_types` says the same.
        settings.ignore(&["use_sliding_window"]);
        // The scores have the type of the model, as in Transformers.
        settings.ignore(&["head_dtype", "output_router_logits"]);

        let index = IndexConfig {
            heads: settings.size("index_num_heads")?,
            first: settings.required("index_num_sink_tokens")?,
            last: settings.size("index_num_local_tokens")?,
            most: settings.size("index_topk")?,
            pool: settings.size("index_pool_size")?,
            size: settings.size("index_compression")?,
        };
        let wrong = |message: &str| Err(Error::Config(message.into()));
        if sizes.head_dim % 16 != 0 {
            return wrong("`head_dim` has to be a multiple of 16");
        }
        if index.heads * sizes.key_heads > sizes.heads {
            return wrong("`index_num_heads` is more than what shares the first key");
        }
        // Otherwise, there could be less to choose from than what a token sees.
        if !index.pool.is_multiple_of(index.size) || index.pool < index.seen() + index.size {
            return wrong("`index_pool_size` does not fit the other settings of the index");
        }

        let types = settings.layer_types(sizes.layers)?.unwrap_or_default();
        let sources: Vec<usize> = settings.required("kv_source_layers")?;
        let choosers: Vec<usize> = settings.required("index_layers")?;
        if types.len() != sizes.layers || sources.len() != sizes.layers {
            return wrong("`layer_types` or `kv_source_layers` has another number of layers");
        }
        let looks = types.iter().zip(&sources).enumerate().map(|(layer, both)| {
            let (kind, &source) = both;
            let is_source = source <= layer && sources[source] == source && types[source] == *kind;
            match kind.as_str() {
                "sliding_attention" if source == layer => Ok(Look::Near),
                "indexed_attention" if is_source => Ok(Look::Indexed {
                    source,
                    chooses_groups: choosers.contains(&layer),
                    keeps_groups: choosers
                        .iter()
                        .any(|&other| sources.get(other) == Some(&layer)),
                }),
                "sliding_attention" | "indexed_attention" => {
                    let message = format!("layer {layer} cannot use the keys of layer {source}");
                    Err(Error::Config(message))
                }
                other => Err(unknown_layer(other)),
            }
        });
        let looks: Vec<_> = looks.collect::<Result<_>>()?;
        let first = types.iter().position(|kind| kind == "indexed_attention");
        if first.is_some_and(|first| !choosers.contains(&first)) {
            return wrong("the first layer with an index has to be one of `index_layers`");
        }
        let shared = sources.iter().enumerate();
        let shared = shared.filter(|(layer, source)| layer != *source);
        let first = shared.map(|(_, &source)| source).min();
        sizes.together = first.map(|first| first..sizes.layers);

        let config = Self {
            near: AttentionConfig {
                norm: Some(sizes.norm),
                window: Some(settings.size("sliding_window")?),
                ..AttentionConfig::new(&sizes, rope)
            },
            index,
            looks,
            plain: (
                settings.optional("mlp_only_layers")?.unwrap_or_default(),
                settings.size("mlp_only_intermediate_size")?,
            ),
            experts: ExpertsConfig {
                shares: Shares::Router(RouterConfig {
                    total: None,
                    together: false,
                    prefers_early: true,
                    groups: None,
                }),
                ..ExpertsConfig::read(&mut settings, &sizes)?
            },
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
