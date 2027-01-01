use nn::Device;
use serde_json::Value;

use crate::{
    Error, Result,
    config::{Norm, Settings, Sizes},
    layers::{GatedDeltaConfig, Inputs, LatentAttentionConfig, Rope},
};

/// Every layer whose number is one below a multiple of this has attention.
pub(super) const ATTENTION_EVERY: usize = 4;

pub(super) struct Config {
    pub sizes: Sizes,
    /// For almost everything
    pub norm: Norm,
    /// For the concepts that go into each layer of the last stack
    pub concept_norm: Norm,
    /// Layers of the three stacks
    pub stacks: [usize; 3],
    /// Later layers can read the results of every layer at the end of such a block.
    pub block: usize,
    /// How many tokens become one concept
    pub tokens: usize,
    /// How many tables a concept is made from, and the entries of each
    pub tables: [usize; 2],
    pub gated_delta: GatedDeltaConfig,
    pub attention: LatentAttentionConfig,
    pub inner: usize,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        let norm = Norm {
            eps: settings.required("layernorm_epsilon")?,
            offset: 1.0,
            ..sizes.norm
        };
        sizes.norm = norm;

        let mut stacks = [0; 3];
        for (layers, name) in stacks.iter_mut().zip(["encoder", "predictor", "decoder"]) {
            *layers = settings.size(&format!("{name}_layers"))?;
        }
        let block = settings.size("self_mudd_block_size")?;
        settings.only("cross_mudd_block_size", block)?;
        if stacks.iter().any(|layers| !layers.is_multiple_of(block)) {
            let message = "`self_mudd_block_size` does not divide the layers of each stack";
            return Err(Error::Config(message.into()));
        }
        settings.only("encoder_cross_num_sources", 1 + stacks[0] / block)?;
        settings.only("predictor_cross_num_sources", 1 + stacks[1] / block)?;
        for name in ["mudd_epsilon", "cross_mudd_epsilon"] {
            let eps: f32 = settings.required(name)?;
            if eps != norm.eps {
                let message = format!("`{name}` differs from `layernorm_epsilon`");
                return Err(Error::Config(message));
            }
        }
        let tables = [
            settings.size("num_codebooks")?,
            settings.size("codebook_size")?,
        ];
        if !sizes.hidden.is_multiple_of(tables[0]) {
            let message = "`num_codebooks` does not divide `hidden_size`";
            return Err(Error::Config(message.into()));
        }
        settings.only("attention_output_gate", false)?;
        settings.only("branch_output_rmsnorm", true)?;
        settings.only("concept_merge_mode", "raw_logits")?;
        settings.only("mla_rotary_percent", 1.0)?;
        settings.ignore(&[
            "concept_hlm_learnable_target_norm", // for training
            "rotary_percent",                    // for attention that no layer here has
            "runtime_mode",
            "shift_tokens",
            "validation_status",
        ]);

        let turning = settings.size("qk_pos_emb_head_dim")?;
        let base: f64 = settings.required("rotary_base")?;
        for name in ["rope_scaling", "rope_parameters"] {
            // The publisher's code reads the other names for these.
            if let Some(mut rope) = settings.optional::<serde_json::Map<String, Value>>(name)? {
                rope.remove("partial_rotary_factor");
                rope.insert("rope_theta".into(), base.into());
                settings.default(name, rope);
            }
        }
        settings.ignore(&["partial_rotary_factor"]);
        settings.default("rope_interleave", true);
        sizes.head_dim = turning;
        let attention = LatentAttentionConfig {
            hidden: sizes.hidden,
            heads: sizes.heads,
            compressed: settings.size("kv_lora_rank")?,
            compressed_queries: Some(settings.size("q_lora_rank")?),
            still: settings.size("qk_head_dim")?,
            turning,
            value: settings.size("v_head_dim")?,
            apart: true,
            factors: [1.0; 2],
            gates: None,
            norm,
            rope: Some(Rope::read(&mut settings, &sizes, device)?),
        };
        let mut gated_delta = GatedDeltaConfig::read(&mut settings, &sizes, Inputs::Streams)?;
        gated_delta.norm = norm;
        let concept_norm = Norm {
            eps: settings.required("concept_route_epsilon")?,
            ..norm
        };
        let config = Self {
            norm,
            concept_norm,
            stacks,
            block,
            tokens: settings.size("chunk_size")?,
            tables,
            gated_delta,
            attention,
            inner: settings.size("intermediate_size")?,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
