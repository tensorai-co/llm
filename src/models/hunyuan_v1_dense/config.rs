use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Rope},
};

pub(in crate::models) struct Config {
    pub sizes: Sizes,
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        let rope = Rope::read(&mut settings, &sizes, device)?;
        settings.only("hidden_act", "silu")?;
        settings.only("norm_type", "rms")?;
        settings.only("attention_head_dim", sizes.head_dim)?;
        settings.only("use_qk_norm", true)?;
        settings.only("use_rotary_pos_emb", true)?;
        for name in ["add_classification_head", "mlp_bias", "use_cla"] {
            settings.only(name, false)?;
        }
        settings.ignore(&[
            "cla_share_factor",
            "class_num",
            "dense_list",
            "eod_token_id",
            "im_end_id",
            "im_newline_id",
            "im_start_id",
            "mask_init_id",
            "org_vocab_size",
            "pad_id",
            "pool_type",
            "sep_token_id",
            "text_end_id",
            "text_start_id",
            // Splits the calculation, which gives the same result.
            "pretraining_tp",
        ]);
        let bias = settings.optional("attention_bias")?.unwrap_or(false);
        let config = Self {
            attention: AttentionConfig {
                bias,
                output_bias: bias,
                norm: Some(sizes.norm),
                norm_after_rope: true,
                ..AttentionConfig::new(&sizes, rope)
            },
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
