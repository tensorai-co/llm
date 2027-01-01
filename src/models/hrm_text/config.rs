use nn::Device;

use crate::{
    Result,
    config::{Settings, Sizes},
    layers::{AttentionConfig, Gates, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// How many layers each of the two stacks has
    pub stack: usize,
    /// How often the slow stack runs, and the fast one before each time
    pub cycles: [usize; 2],
    pub attention: AttentionConfig,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    /// Whether a prompt sees itself in both directions
    pub reads_ahead: bool,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm.is_plain = true;
        // Newer files count each time that a layer runs.
        let stack = settings.optional("num_layers_per_stack")?;
        let stack: usize = stack.unwrap_or(sizes.layers);
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("mlp_bias", false)?;
        // For training
        settings.ignore(&["L_bp_cycles"]);
        let range: Option<f32> = settings.optional("initializer_range")?;
        let scale = settings.optional("embedding_scale")?;
        sizes.factors.embedding = scale.unwrap_or(1.0 / range.unwrap_or(0.02));
        let mut attention =
            AttentionConfig::new(&sizes, Rope::read(&mut settings, &sizes, device)?);
        attention.gates = Some(Gates::Values);
        let config = Self {
            attention,
            stack,
            cycles: [settings.size("H_cycles")?, settings.size("L_cycles")?],
            inner: settings.size("intermediate_size")?,
            reads_ahead: settings.optional("prefix_lm")?.unwrap_or(true),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
