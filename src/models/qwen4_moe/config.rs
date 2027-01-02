use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, GatedDeltaConfig, Gates, Inputs, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    pub rope: Rope,
    pub index: IndexConfig,
    pub linear: GatedDeltaConfig,
    /// Which layers use linear attention
    pub is_linear: Vec<bool>,
    pub experts: ExpertsConfig,
    pub streams: StreamsConfig,
    pub words: WordsConfig,
    /// The numbers of the layers that have [`Words`](super::words::Words)
    pub with_words: Vec<usize>,
}

/// See [`Streams`](super::streams::Streams).
#[derive(Clone, Copy)]
pub(super) struct StreamsConfig {
    pub count: usize,
    /// Values between its two small layers
    pub inner: usize,
}

/// See [`Index`](super::index::Index).
#[derive(Clone, Copy)]
pub(super) struct IndexConfig {
    pub heads: usize,
    pub dim: usize,
    /// How many tokens are in a group
    pub size: usize,
    /// How many groups a token can see, besides the one it is in
    pub most: usize,
}

/// See [`Words`](super::words::Words).
#[derive(Clone, Copy)]
pub(super) struct WordsConfig {
    /// Values for each token, from all rows together
    pub size: usize,
    /// The most tokens in a group. The shortest groups have two.
    pub longest: usize,
    /// Rows for each length
    pub each: usize,
    /// The number of rows in the table is a multiple of this.
    pub multiple: usize,
    /// In how many parts the files have the table
    pub parts: usize,
    /// Tokens that the convolution sees. They are as far apart as a group is long.
    pub window: usize,
    /// The token that ends a text
    pub end: i32,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm.offset = 1.0;
        sizes.has_last_norm = false;
        settings.default("partial_rotary_factor", 0.25);
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("mamba_ssm_dtype", "float32")?;
        settings.only("output_gate_type", "sigmoid")?;
        settings.only("indexer_kv_heads", 1)?;
        // More layers can guess the tokens after the next one. They are not used.
        settings.ignore_parts("mtp");
        settings.ignore(&["num_mtp_layers"]);
        // The files have the numbers that were made from it.
        settings.ignore(&["seed"]);
        // Transformers counts here what it has to remember.
        settings.ignore(&["number_of_conv_states"]);

        let interval = settings.optional("full_attention_interval")?.unwrap_or(4);
        let is_linear = match settings.layer_types(sizes.layers)? {
            Some(types) => {
                let is_linear = types.iter().map(|kind| match kind.as_str() {
                    "linear_attention" => Ok(true),
                    "full_attention" | "indexed_attention" => Ok(false),
                    other => Err(unknown_layer(other)),
                });
                is_linear.collect::<Result<_>>()?
            }
            None => (1..=sizes.layers)
                .map(|number| !number.is_multiple_of(interval))
                .collect(),
        };
        let size = settings.size("indexer_compress_ratio")?;
        let index = IndexConfig {
            heads: settings.size("indexer_n_heads")?,
            dim: settings.size("indexer_head_dim")?,
            size,
            most: settings.size("indexer_budget")? / size.max(1),
        };

        let numbers: Vec<usize> = settings.optional("ple_layer_ids")?.unwrap_or_default();
        let end: serde_json::Value = settings.optional("eos_token_id")?.unwrap_or_default();
        let end = end.get(0).unwrap_or(&end).as_i64();
        let words = WordsConfig {
            size: settings.optional("ple_embed_dim")?.unwrap_or(sizes.hidden),
            longest: settings.size("ngram_size")?,
            each: settings.size("heads_per_ngram")?,
            multiple: settings.size("make_ngram_vocab_size_divisible_by")?,
            parts: settings.size("split_ngram_parts")?,
            window: settings.size("ple_conv_kernel_size")?,
            end: end.and_then(|end| i32::try_from(end).ok()).unwrap_or(-1),
        };
        // The files have the sizes that were made from it.
        settings.ignore(&["ngram_vocab_size_base"]);
        let rows = words.longest.saturating_sub(1) * words.each;
        let does_fit = rows > 0 && words.size.is_multiple_of(rows) && words.window > 0;
        let is_there = |number: &usize| (1..=sizes.layers).contains(number);
        if !does_fit || words.multiple == 0 || !numbers.iter().all(is_there) {
            let message = "the settings for groups of tokens do not fit together";
            return Err(Error::Config(message.into()));
        }
        if !numbers.is_empty() && words.end < 0 {
            return Err(Error::Config("`eos_token_id` is missing".into()));
        }
        if index.size == 0 || index.most == 0 || index.heads == 0 {
            let message = "the settings that start with `indexer_` cannot be 0";
            return Err(Error::Config(message.into()));
        }
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                norm: Some(sizes.norm),
                gates: Some(Gates::Queries),
                ..AttentionConfig::new(&sizes, rope.clone())
            },
            rope,
            index,
            linear: GatedDeltaConfig {
                sigmoid: Some(1.0),
                ..GatedDeltaConfig::read(&mut settings, &sizes, Inputs::Separate)?
            },
            is_linear,
            experts: ExpertsConfig::read(&mut settings, &sizes)?,
            streams: StreamsConfig {
                count: settings.size("hc_count")?,
                inner: settings.size("hc_lowrank")?,
            },
            words,
            with_words: numbers.iter().map(|number| number - 1).collect(),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
