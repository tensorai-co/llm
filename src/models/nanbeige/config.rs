use nn::Device;
use serde_json::Value;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    /// How often all layers run
    pub times: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("kv_channels", sizes.head_dim)?;
        settings.only("skip_loop_final_norm", false)?;
        // Splits the calculation, which gives the same result.
        settings.ignore(&["pretraining_tp"]);
        // Only for training, and for how long answers can be
        settings.ignore(&["loop_loss_weights", "max_length"]);
        // Parts that their code has, but no released model uses. Some files name them all.
        for name in [
            "enable_depth_attention",
            "enable_double_loop_split",
            "enable_h_res_identity",
            "enable_hyper_connection",
            "enable_mhc",
            "loop_share_kv",
            "mlp_bias",
            "ngram_insert_all_layers",
            "qk_layernorm",
        ] {
            settings.only(name, false)?;
        }
        settings.only("insert_ngram_layer_idx", Vec::<Value>::new())?;
        // They only say how the parts above work.
        settings.ignore(&[
            "depth_attention_recent_window",
            "depth_attention_static_anchor_once",
            "mhc_diff_for_loop",
            "mhc_identity_nohresparam",
            "mhc_init_gating_factor",
            "mhc_sinkhorn_iterations",
            "ngram_compressed_tokenizer",
            "ngram_fused_mode",
            "ngram_mod_force_prime",
            "num_residual_streams",
            "skip_ngram_for_input",
        ]);
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            times: settings.size("num_loops")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
