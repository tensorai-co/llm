use nn::Device;

use crate::{
    Decoder, Result,
    config::{Settings, Sizes, unknown_layer},
    decoder::{FeedForward, Mixer},
    layers::{
        Attention, AttentionConfig, Experts, ExpertsConfig, Gated, GatedDelta, GatedDeltaConfig,
        Gates, Inputs, Rope,
    },
    weights::Weights,
};

/// Parts of a layer in GGUF files and here
pub(in crate::models) const PARTS: &[(&str, &str)] = &[
    ("post_attention_norm", "post_attention_layernorm"),
    ("attn_qkv", "linear_attn.in_proj_qkv"),
    ("attn_gate", "linear_attn.in_proj_z"),
    ("ssm_beta", "linear_attn.in_proj_b"),
    ("ssm_alpha", "linear_attn.in_proj_a"),
    ("ssm_conv1d", "linear_attn.conv1d"),
    ("ssm_dt.bias", "linear_attn.dt_bias"),
    ("ssm_a", "linear_attn.A_log"),
    ("ssm_norm", "linear_attn.norm"),
    ("ssm_out", "linear_attn.out_proj"),
    ("ffn_gate_shexp", "mlp.shared_expert.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_expert.up_proj"),
    ("ffn_down_shexp", "mlp.shared_expert.down_proj"),
    ("ffn_gate_inp_shexp", "mlp.shared_expert_gate"),
];

struct Config {
    sizes: Sizes,
    attention: AttentionConfig,
    linear: GatedDeltaConfig,
    /// Which layers use linear attention
    is_linear: Vec<bool>,
    inner: Inner,
}

enum Inner {
    Experts(ExpertsConfig),
    /// Values between the two layers
    Gated(usize),
}

impl Config {
    fn read(mut settings: Settings, inputs: Inputs, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm.from_one = true;
        settings.default("partial_rotary_factor", 0.25);
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("attn_output_gate", true)?;
        settings.only("mamba_ssm_dtype", "float32")?;
        // Another name for `silu`, for the gates of linear attention
        settings.only("output_gate_type", "swish")?;
        settings.only("use_sliding_window", false)?;
        // One more layer can guess the token after the next one. It is not used.
        settings.ignore(&["mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"]);

        let interval = settings.optional("full_attention_interval")?.unwrap_or(4);
        let is_linear = match settings.layer_types(sizes.layers)? {
            Some(types) => {
                let is_linear = types.iter().map(|kind| match kind.as_str() {
                    "linear_attention" => Ok(true),
                    "full_attention" => Ok(false),
                    other => Err(unknown_layer(other)),
                });
                is_linear.collect::<Result<_>>()?
            }
            None => (1..=sizes.layers)
                .map(|number| !number.is_multiple_of(interval))
                .collect(),
        };

        // All layers have experts, or none.
        settings.only("decoder_sparse_step", 1)?;
        settings.only("mlp_only_layers", Vec::<usize>::new())?;
        let inner = if settings.has("num_experts") {
            settings.ignore(&["intermediate_size"]);
            Inner::Experts(ExpertsConfig::read(&mut settings, &sizes)?)
        } else {
            Inner::Gated(settings.size("intermediate_size")?)
        };
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                norm: Some(sizes.norm),
                gates: Some(Gates::Queries),
                ..AttentionConfig::new(&sizes, rope)
            },
            linear: GatedDeltaConfig::read(&mut settings, &sizes, inputs)?,
            is_linear,
            inner,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}

/// Builds a model where most layers use linear attention, and only a few look at all
/// positions.
pub(in crate::models) fn build(
    settings: Settings,
    weights: &Weights,
    inputs: Inputs,
) -> Result<Decoder> {
    let config = Config::read(settings, inputs, weights.device())?;
    weights.ignore_parts(&["model.visual.", "mtp."]);
    Decoder::build(&config.sizes, weights, |index, name| {
        let mixer: Box<dyn Mixer> = if config.is_linear[index] {
            let name = format!("{name}.linear_attn");
            Box::new(GatedDelta::open(weights, &name, config.linear.clone())?)
        } else {
            let name = format!("{name}.self_attn");
            Box::new(Attention::open(weights, &name, config.attention.clone())?)
        };
        let mlp = format!("{name}.mlp");
        let feed_forward: Box<dyn FeedForward> = match &config.inner {
            Inner::Experts(experts) => Box::new(Experts::open(weights, &mlp, experts)?),
            Inner::Gated(inner) => {
                Box::new(Gated::open(weights, &mlp, config.sizes.hidden, *inner)?)
            }
        };
        Ok((mixer, feed_forward))
    })
}
