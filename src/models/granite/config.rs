use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, ExpertsConfig, Rope, Shares, StateSpaceConfig},
};

/// How a layer looks at other positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// Attention to this many of the last positions, or to all of them
    Attention(Option<usize>),
    StateSpace,
}

/// The settings of all Granite models.
pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    pub kinds: Vec<Kind>,
    pub state_space: Option<StateSpaceConfig>,
    /// Which layers know where each position is
    pub has_rope: Vec<bool>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    pub experts: Option<ExpertsConfig>,
    /// Whether the files have both inputs of the feed-forward part as one matrix
    pub joined: bool,
}

impl Config {
    /// `sinks` is whether attention can also go nowhere.
    pub fn read(mut settings: Settings, sinks: bool, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.factors.embedding = settings.required("embedding_multiplier")?;
        sizes.factors.residual = settings.required("residual_multiplier")?;
        sizes.factors.scores = 1.0 / settings.required::<f32>("logits_scaling")?;
        let scale = settings.required("attention_multiplier")?;
        settings.only("hidden_act", "silu")?;
        settings.only("mlp_bias", false)?;
        settings.only("normalization_function", "rmsnorm")?;
        // How the weights were chosen before training
        settings.ignore(&["init_method"]);

        let kinds = kinds(&mut settings, sizes.layers)?;
        let state_space = if kinds.contains(&Kind::StateSpace) {
            Some(StateSpaceConfig::read(&mut settings, &sizes)?)
        } else {
            // Models without such layers can still have the settings.
            settings.ignore_parts("mamba_");
            None
        };
        // Such layers follow the order of the text, so attention can do without.
        const POSITION: &str = "position_embedding_type";
        let is_optional = settings.has(POSITION) || state_space.is_some();
        let knows_position = match settings.optional::<String>(POSITION)?.as_deref() {
            Some("rope") => true,
            Some("nope") => false,
            None => !is_optional,
            Some(other) => {
                let message = format!("`{POSITION}` is \"{other}\", which is not supported");
                return Err(Error::Config(message));
            }
        };
        let bases: Option<Vec<f64>> = settings.optional("layer_rope_theta")?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        let has_rope = match bases {
            None => vec![knows_position; sizes.layers],
            Some(bases) if bases.len() == sizes.layers => {
                if bases.iter().any(|&base| base != 0.0 && base != rope.base()) {
                    let message = "`layer_rope_theta` differs from `rope_theta`";
                    return Err(Error::Config(message.into()));
                }
                bases.iter().map(|&base| base != 0.0).collect()
            }
            Some(_) => {
                let message = "`layer_rope_theta` needs one number for each layer";
                return Err(Error::Config(message.into()));
            }
        };
        let bias = settings.optional("attention_bias")?.unwrap_or(false);

        let joined = settings.has("shared_intermediate_size");
        let count = settings.optional("num_local_experts")?.unwrap_or(0);
        let per_token = settings.optional("num_experts_per_tok")?.unwrap_or(0);
        let mut inner = settings.size("intermediate_size")?;
        let experts = (count > 0).then_some(ExpertsConfig {
            hidden: sizes.hidden,
            count,
            per_token,
            inner,
            shared: None,
            shares: Shares::Chosen,
        });
        if joined {
            inner = settings.size("shared_intermediate_size")?;
        } else if count > 0 {
            let message = "`shared_intermediate_size` is missing";
            return Err(Error::Config(message.into()));
        }
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                scale: Some(scale),
                sinks,
                ..AttentionConfig::new(&sizes, rope)
            },
            kinds,
            state_space,
            has_rope,
            inner,
            experts,
            joined,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}

fn kinds(settings: &mut Settings, layers: usize) -> Result<Vec<Kind>> {
    let window: Option<usize> = settings.optional("sliding_window")?;
    let types = settings.layer_types(layers)?;
    match (types, window) {
        (None, None) => Ok(vec![Kind::Attention(None); layers]),
        (None, Some(window)) => {
            let window = |index: usize| (!index.is_multiple_of(4)).then_some(window);
            Ok((0..layers).map(window).map(Kind::Attention).collect())
        }
        (Some(types), window) => {
            let kinds = types.iter().map(|kind| match kind.as_str() {
                "full_attention" | "attention" => Ok(Kind::Attention(None)),
                "sliding_attention" if window.is_some() => Ok(Kind::Attention(window)),
                "linear_attention" | "mamba" => Ok(Kind::StateSpace),
                other => Err(unknown_layer(other)),
            });
            kinds.collect()
        }
    }
}
