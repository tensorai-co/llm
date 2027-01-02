use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes},
    layers::{AttentionConfig, RouterConfig, Total},
};

/// What a layer looks at other tokens with
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Look {
    Linear,
    /// At the tokens that an index finds
    Chosen,
}

/// What comes after that, with the number of its weights in the files
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Next {
    Nothing,
    Plain(usize),
    Experts(usize),
}

/// One layer
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Block {
    pub look: Look,
    /// The number of its weights in the files
    pub number: usize,
    pub next: Next,
}

pub(super) struct Config {
    pub sizes: Sizes,
    pub blocks: Vec<Block>,
    /// Which block has the weights of each number in the files
    pub numbers: Vec<usize>,
    pub attention: AttentionConfig,
    pub index: IndexConfig,
    pub delta: DeltaConfig,
    pub experts: ExpertsConfig,
    pub streams: StreamsConfig,
    /// Values between the two layers of a part without experts
    pub inner: usize,
    /// See [`limited_squares`](crate::layers::limited_squares).
    pub limit: f32,
}

/// See [`Streams`](super::streams::Streams).
#[derive(Debug, Clone, Copy)]
pub(super) struct StreamsConfig {
    pub count: usize,
    /// The most that a stream can lose at once
    pub forget: f32,
}

/// See [`Index`](super::index::Index).
#[derive(Debug, Clone, Copy)]
pub(super) struct IndexConfig {
    pub heads: usize,
    pub dim: usize,
    /// How many tokens each one can see
    pub most: usize,
    pub norm: Norm,
}

/// See [`Delta`](super::delta::Delta).
#[derive(Debug, Clone, Copy)]
pub(super) struct DeltaConfig {
    pub heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub window: usize,
    /// How often each token changes the tables
    pub steps: usize,
}

/// See [`Experts`](super::experts::Experts).
#[derive(Debug, Clone, Copy)]
pub(super) struct ExpertsConfig {
    pub count: usize,
    pub per_token: usize,
    /// What goes into an expert, and comes out of it
    pub outer: usize,
    /// Values between its two layers
    pub inner: usize,
    /// The same for the part that every token uses
    pub shared: usize,
    pub router: RouterConfig,
}

/// Reads a text such as `M-M*E`, where each part of a layer has a letter. The files count these
/// letters, but experts have the number of the part before them.
fn blocks(pattern: &str) -> Option<Vec<Block>> {
    let mut blocks: Vec<Block> = Vec::new();
    for (number, letter) in pattern.chars().enumerate() {
        let look = match letter {
            'M' => Look::Linear,
            '*' => Look::Chosen,
            _ => {
                let last = blocks.last_mut()?;
                last.next = match (letter, last.next) {
                    ('-', Next::Nothing) => Next::Plain(number),
                    ('E', Next::Nothing) => Next::Experts(last.number),
                    _ => return None,
                };
                continue;
            }
        };
        blocks.push(Block {
            look,
            number,
            next: Next::Nothing,
        });
    }
    (!blocks.is_empty()).then_some(blocks)
}

fn part(settings: &mut Settings, name: &str) -> Result<Settings> {
    let missing = || Error::Config(format!("`{name}` is missing"));
    settings.group(name)?.ok_or_else(missing)
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        for (from, to) in [
            ("dim", "hidden_size"),
            ("n_layers", "num_hidden_layers"),
            ("n_heads", "num_attention_heads"),
            ("n_kv_heads", "num_key_value_heads"),
            ("norm_eps", "rms_norm_eps"),
            ("tied_embeddings", "tie_word_embeddings"),
        ] {
            settings.rename(from, to);
        }
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.has_last_norm = false;
        // Nothing knows its position, so there is nothing to turn.
        settings.only("nope", "nope")?;
        settings.ignore(&["rope_theta"]);
        settings.only("ssmax_scaling", false)?;
        settings.only("lerope", false)?;
        settings.only("layer_naming_convention", "megatron")?;
        settings.only("ffn_type", "squared_relu")?;
        // The pictures, more layers that guess later tokens, and how to round
        settings.ignore(&[
            "vision_encoder",
            "mtp",
            "quantization",
            "unemb_logits_in_fp32",
        ]);

        let parts = sizes.layers;
        let pattern: String = settings.required("hybrid_layer_pattern")?;
        let blocks = blocks(&pattern).filter(|_| pattern.len() == parts);
        let blocks = blocks.ok_or_else(|| {
            let message = format!("`hybrid_layer_pattern` is {pattern}, which is not supported");
            Error::Config(message)
        })?;
        sizes.layers = blocks.len();
        let numbers = (0..parts).map(|number| {
            let before = blocks.iter().take_while(|block| block.number <= number);
            before.count() - 1
        });

        let mut dsa = part(&mut settings, "dsa")?;
        let sharing: String = dsa.required("sharing")?;
        let has_index = |number| {
            let is_it = |block: &Block| block.number == number && block.look == Look::Chosen;
            blocks.iter().any(is_it)
        };
        let expected = (0..parts).map(|number| if has_index(number) { "full" } else { "off" });
        if !sharing.split(',').eq(expected) {
            let message = "`sharing` is only supported if each index serves its own layer";
            return Err(Error::Config(message.into()));
        }
        dsa.only("rope_head_dim", 0)?;
        dsa.only("match_nope", true)?;
        dsa.only("ssmax_scaling", false)?;
        dsa.ignore(&["fp8_indexer", "fp8_kv_cache"]);
        let index = IndexConfig {
            heads: dsa.size("n_heads")?,
            dim: dsa.size("head_dim")?,
            most: dsa.size("topk")?,
            norm: Norm::layer(dsa.required("norm_eps")?),
        };
        dsa.finish()?;

        let mut gdp = part(&mut settings, "gdp")?;
        let delta = DeltaConfig {
            heads: gdp.size("n_qk_heads")?,
            key_dim: gdp.size("qk_head_dim")?,
            value_dim: gdp.size("v_head_dim")?,
            window: gdp.size("conv_kernel_size")?,
            steps: gdp.size("num_householder")?,
        };
        gdp.only("n_v_heads", delta.heads)?;
        gdp.only("output_gate", "mamba2")?;
        let mut decay = part(&mut gdp, "decay")?;
        decay.only("activation", "softplus")?;
        decay.finish()?;
        gdp.finish()?;

        let mut residual = part(&mut settings, "residual")?;
        let mut wide = part(&mut residual, "wide_residual")?;
        residual.finish()?;
        wide.only("wide_embedding", false)?;
        wide.ignore(&["write_init_scale"]);
        let mut retention = part(&mut wide, "retention")?;
        retention.ignore(&["init"]);
        let streams = StreamsConfig {
            count: wide.size("num_residuals")?,
            forget: retention.required("max_forget")?,
        };
        retention.finish()?;
        wide.finish()?;

        let mut moe = part(&mut settings, "moe")?;
        moe.ignore(&["expert_parallel", "expert_model_parallel"]);
        moe.only("route_every_n", 1)?;
        moe.only("first_k_dense_replace", 0)?;
        moe.only("num_expert_groups", 1)?;
        moe.only("num_expert_groups_per_tok", 1)?;
        moe.only("expert_latent_rms_norm", true)?;
        moe.only("shortcut_moe_pos1", true)?;
        moe.only("experts_fake_quant", "mxfp4")?;
        moe.only("renorm_strategy", "NORMALIZED_SIGMOID")?;
        moe.only("use_load_balancing_bias", true)?;
        moe.only("router_bias_space", "score")?;
        let inner = moe.size("expert_hidden_dim")?;
        let experts = ExpertsConfig {
            count: moe.size("num_experts")?,
            per_token: moe.size("num_experts_per_tok")?,
            outer: moe.size("expert_latent_dim")?,
            inner,
            shared: inner * moe.size("num_shared_experts")?,
            router: RouterConfig {
                together: false,
                total: Some(Total {
                    sum: moe.required("routed_scale")?,
                    eps: 0.0,
                }),
                prefers_early: false,
                groups: None,
            },
        };
        moe.finish()?;
        let mut converted = part(&mut settings, "converted")?;
        converted.only("PackMxfp4RoutedExperts", true)?;
        converted.finish()?;

        let config = Self {
            attention: AttentionConfig::new(&sizes, None),
            numbers: numbers.collect(),
            blocks,
            index,
            delta,
            experts,
            streams,
            inner: settings.size("hidden_dim")?,
            limit: settings.required("squared_relu_tanh_clamp_scale")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_which_parts_belong_together() {
        let block = |look, number, next| Block { look, number, next };
        let expected = [
            block(Look::Linear, 0, Next::Plain(1)),
            block(Look::Linear, 2, Next::Nothing),
            block(Look::Chosen, 3, Next::Experts(3)),
            block(Look::Linear, 5, Next::Nothing),
        ];
        assert_eq!(blocks("M-M*EM").unwrap(), expected);
        for wrong in ["", "-M", "M-E", "M--", "X-"] {
            assert_eq!(blocks(wrong), None, "{wrong}");
        }
    }
}
