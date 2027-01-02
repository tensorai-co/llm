use nn::Device;
use serde_json::Value;

use super::super::hunyuan_v1_dense;
use crate::{
    Error, Result,
    config::Settings,
    layers::{ExpertsConfig, Shares},
};

pub(super) struct Config {
    /// What is the same without experts
    pub plain: hunyuan_v1_dense::Config,
    pub experts: ExpertsConfig,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let count = settings.size("num_experts")?;
        let per_token = same(&mut settings, "moe_topk")?;
        let shared = same(&mut settings, "num_shared_expert")?.unwrap_or(1);
        // The experts of each layer
        let inner = same(&mut settings, "moe_intermediate_size")?;

        settings.only("use_mixed_mlp_moe", true)?;
        settings.only("norm_topk_prob", true)?;
        settings.only("routed_scaling_factor", 1.0)?;
        // All layers have experts.
        settings.only("moe_layer_num_skipped", 0)?;
        // Another kind of attention, and another `rope`
        for name in ["use_mla", "position_embedding_xdrope"] {
            settings.only(name, false)?;
        }
        settings.only("group_limited_greedy", false)?;
        for name in ["n_group", "topk_group"] {
            settings.only(name, Value::Null)?;
        }
        settings.ignore(&[
            "kv_lora_rank",
            "q_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "xdrope_section",
            // Only for training
            "moe_drop_tokens",
            "moe_random_routing_dropped_token",
            "output_router_logits",
            // For pictures and videos, which these files have no weights for
            "image_token_id",
            "num_media_embeds",
            "skip_cls_token",
            "video_end_id",
            "video_start_id",
        ]);
        settings.ignore_parts("anyres_");
        settings.ignore_parts("vit_");

        let plain = hunyuan_v1_dense::Config::read(settings, device)?;
        let inner = inner.unwrap_or(plain.inner);
        let experts = ExpertsConfig {
            hidden: plain.sizes.hidden,
            count,
            per_token: per_token.unwrap_or(1),
            inner,
            shared: Some(shared * plain.inner).filter(|&size| size > 0),
            shares: Shares::Chosen,
        };
        Ok(Self { plain, experts })
    }
}

/// A number that can be there for all layers, or once for each of them. Fails if they differ.
fn same(settings: &mut Settings, name: &str) -> Result<Option<usize>> {
    let sizes = match settings.optional::<Value>(name)? {
        None => return Ok(None),
        Some(Value::Array(sizes)) => sizes,
        Some(size) => vec![size],
    };
    let first = sizes.first().and_then(Value::as_u64);
    match first {
        Some(size) if sizes.iter().all(|other| *other == sizes[0]) => Ok(Some(size as usize)),
        _ => Err(Error::Config(format!(
            "`{name}` is not the same for all layers"
        ))),
    }
}
