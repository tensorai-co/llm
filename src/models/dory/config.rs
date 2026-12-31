use std::ops::Range;

use nn::Device;

use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
    layers::{AttentionConfig, Gates, Rope},
};

pub(super) struct Config {
    pub sizes: Sizes,
    /// For each layer
    pub attention: Vec<AttentionConfig>,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    /// The layers that run several times, and how often
    repeated: Range<usize>,
    times: usize,
    // For learned numbers, which are close to `initializer_range` in the files
    pub gate_factor: f32,
    pub rate_factor: f32,
    pub score_factor: f32,
}

impl Config {
    pub fn read(mut settings: Settings, device: &Device) -> Result<Self> {
        settings.default("rms_norm_eps", 1e-6);
        let mut sizes = Sizes::read(&mut settings)?;
        sizes.norm.unit = true;
        settings.only("hidden_act", "silu")?;
        settings.only("attention_bias", false)?;
        settings.only("mlp_bias", false)?;
        settings.only("recurrent_kv_cache_mode", "per_loop")?;
        // Only for the start of training
        settings.ignore(&["attention_output_gate_logit_scale_init"]);

        // The files count both parts of a layer.
        let parts = sizes.layers;
        let types: Vec<String> = settings.required("layer_types")?;
        let (pairs, rest) = types.as_chunks::<2>();
        if types.len() != parts || !rest.is_empty() || pairs.iter().any(|[_, part]| part != "mlp") {
            let message = "`layer_types` has to be attention and `mlp` in turns";
            return Err(Error::Config(message.into()));
        }
        sizes.layers = pairs.len();
        let counts = ["n_input_layers", "n_recurrent_layers", "n_output_layers"];
        let mut count = |name| settings.required::<usize>(name);
        let [first, repeated, last] = [count(counts[0])?, count(counts[1])?, count(counts[2])?];
        let is_even = [first, repeated, last].iter().all(|n| n % 2 == 0);
        if !is_even || repeated == 0 || first + repeated + last != parts {
            let message = "`n_recurrent_layers` does not fit the number of layers";
            return Err(Error::Config(message.into()));
        }

        let near = settings.size("sliding_window")?;
        let [full_rope, near_rope] = Rope::read_both(&mut settings, &sizes, device)?;
        let start: f32 = settings.required("initializer_range")?;
        let root = |size: usize| (size as f32).sqrt();
        let attention = pairs.iter().map(|[kind, _]| {
            let (rope, window) = match kind.as_str() {
                "full_attention" => (&full_rope, None),
                "sliding_attention" => (&near_rope, Some(near)),
                other => return Err(unknown_layer(other)),
            };
            Ok(AttentionConfig {
                norm: Some(sizes.norm),
                gates: Some(Gates::Values),
                output_norm: Some(sizes.norm),
                query_factors: Some(root(sizes.head_dim) / start),
                window,
                ..AttentionConfig::new(&sizes, rope.clone())
            })
        });
        let config = Self {
            attention: attention.collect::<Result<_>>()?,
            inner: settings.size("intermediate_size")?,
            repeated: first / 2..(first + repeated) / 2,
            times: settings.size("n_recurrent_loops")?,
            gate_factor: root(sizes.hidden).sqrt() / start,
            rate_factor: settings.required::<f32>("ngpt_alpha_init")? / start,
            score_factor: start.recip(),
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }

    /// The layers in the order in which they run. At the start of each repetition, it also
    /// says whether it is the first one.
    pub fn passes(&self) -> Vec<(usize, Option<bool>)> {
        let once = |layers: Range<usize>| layers.map(|layer| (layer, None));
        let mut passes: Vec<_> = once(0..self.repeated.start).collect();
        for time in 0..self.times {
            passes.push((self.repeated.start, Some(time == 0)));
            passes.extend(once(self.repeated.start + 1..self.repeated.end));
        }
        passes.extend(once(self.repeated.end..self.sizes.layers));
        passes
    }
}
