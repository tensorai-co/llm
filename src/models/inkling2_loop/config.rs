use std::ops::Range;

use crate::{
    Error, Result,
    config::{Settings, Sizes},
    layers::{Activation, ExpertsConfig, RouterConfig, Shares, Total},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// Rows of the embedding and the head after those for tokens
    pub unused: usize,
    pub experts: ExpertsConfig,
    pub activation: Activation,
    /// How many of the last positions each layer sees, if not all of them
    pub windows: Vec<Option<usize>>,
    /// Numbers of each head that say how much each distance counts
    pub places: usize,
    /// From this distance on, all count the same, in layers without a window.
    pub distances: usize,
    /// The longest queries and keys
    pub longest: f32,
    /// The same for `places`
    pub longest_places: f32,
    /// From this position on, queries get longer in layers without a window, and how fast
    pub grows: (usize, f32),
    /// How many positions the short convolutions see
    pub short: usize,
    /// How many layers have their results added up before later ones can choose from them
    pub block: usize,
    /// The layers in the middle, which run several times
    pub middle: Range<usize>,
    pub times: usize,
    /// Values between the two small layers that mix in the last time
    pub rank: usize,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        if let Some(mut quantization) = settings.group("quantization_config")? {
            // Some layers are in MXFP8. The files say so.
            quantization.only("quant_method", "modelopt")?;
            quantization.only("quant_algo", "NVFP4")?;
            quantization.finish()?;
        }
        settings.rename("model_max_length", "max_position_embeddings");
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.factors.limit = settings.optional("final_logit_softcapping")?;
        let used = settings.size("unpadded_vocab_size")?;
        let unused = sizes.vocabulary.saturating_sub(used);
        sizes.vocabulary -= unused;

        for (name, same) in [
            ("swa_head_dim", sizes.head_dim),
            ("swa_num_attention_heads", sizes.heads),
            ("swa_num_key_value_heads", sizes.key_heads),
        ] {
            settings.only(name, same)?;
        }
        settings.only("q_bias", false)?;
        settings.only("o_bias", false)?;
        settings.only("use_value_norm_no_gamma", true)?;
        settings.only("attn_res_normalize_values", true)?;
        settings.only("n_shared_experts", 0)?;
        settings.only("use_gate_bias", true)?;

        let window = settings.size("sliding_window_size")?;
        let near: Vec<usize> = settings.required("local_layer_ids")?;
        let windows = (0..sizes.layers).map(|index| near.contains(&index).then_some(window));
        let block = settings.size("n_layers_per_attn_res_block")?;
        let missing = || Error::Config("`loop_config` is missing".into());
        let mut repeated = settings.group("loop_config")?.ok_or_else(missing)?;
        repeated.only("is_varloop", false)?;
        let middle = repeated.size("core_start")?..repeated.size("core_end")?;
        let (times, rank) = (repeated.size("num_passes")?, repeated.size("gate_rank")?);
        repeated.finish()?;
        let is_even = |place: usize| block > 0 && place.is_multiple_of(block);
        let fits = 0 < middle.start && middle.start < middle.end && middle.end <= sizes.layers;
        if !fits || times == 0 || !is_even(middle.start) || !is_even(middle.end) {
            let message = "`loop_config` does not fit the other settings";
            return Err(Error::Config(message.into()));
        }
        let config = Self {
            unused,
            experts: ExpertsConfig {
                hidden: sizes.hidden,
                count: settings.size("n_routed_experts")?,
                per_token: settings.size("num_experts_per_tok")?,
                inner: settings.size("intermediate_size")?,
                shared: None,
                shares: Shares::Router(RouterConfig {
                    total: Some(Total {
                        sum: settings.required("route_scale")?,
                        eps: 1e-20,
                    }),
                    together: false,
                    prefers_early: false,
                    groups: None,
                }),
            },
            activation: Activation::Limited {
                gate: settings.required("mlp_gate_softcap")?,
                value: settings.required("mlp_up_softcap")?,
            },
            windows: windows.collect(),
            places: settings.size("d_rel")?,
            distances: settings.size("rel_extent")?,
            longest: settings.required("qk_l2_clip_threshold")?,
            longest_places: settings.required("rel_l2_clip_threshold")?,
            grows: (
                settings.size("log_scaling_n_floor")?.max(1),
                settings.required("log_scaling_alpha")?,
            ),
            short: settings.size("sconv_kernel_size")?,
            block,
            middle,
            times,
            rank,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
