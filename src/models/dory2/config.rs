use crate::{
    Error, Result,
    config::{Settings, Sizes, unknown_layer},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Product,
    Attention,
    FeedForward,
}

/// For [`Product`](super::product::Product)
#[derive(Clone, Copy)]
pub(super) struct ProductConfig {
    pub hidden: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// How many positions the convolution sees
    pub window: usize,
    /// How often each token changes the table
    pub many: usize,
}

pub(super) struct Config {
    pub sizes: Sizes,
    pub kinds: Vec<Kind>,
    /// How many layers run before those that run several times, how many of them there are, and
    /// how many come after them
    pub parts: [usize; 3],
    pub times: usize,
    /// The most times that the numbers for the model know
    pub most_times: usize,
    /// How many numbers say what time it is
    pub place: usize,
    /// Values between the two layers that depend on the time
    pub rank: usize,
    /// Values between the two layers of the feed-forward part
    pub inner: usize,
    pub product: ProductConfig,
}

impl Config {
    pub fn read(mut settings: Settings) -> Result<Self> {
        let sizes = Sizes::read(&mut settings)?;
        settings.only("hidden_act", "relu2")?;
        settings.only("loop_input_mixing", true)?;
        settings.only("recurrent_kv_cache_mode", "per_loop")?;
        let types: Vec<String> = settings.required("layer_types")?;
        let kind = |name: &String| match name.as_str() {
            "linear_attention" => Ok(Kind::Product),
            "full_attention" => Ok(Kind::Attention),
            "mlp" => Ok(Kind::FeedForward),
            other => Err(unknown_layer(other)),
        };
        let parts = [
            settings.required("n_input_layers")?,
            settings.size("n_recurrent_layers")?,
            settings.required("n_output_layers")?,
        ];
        if types.len() != sizes.layers || parts.iter().sum::<usize>() != sizes.layers {
            let message = "`layer_types` or `n_recurrent_layers` does not fit the number of layers";
            return Err(Error::Config(message.into()));
        }
        let product = ProductConfig {
            hidden: sizes.hidden,
            heads: settings.size("linear_num_value_heads")?,
            key_heads: settings.size("linear_num_key_heads")?,
            key_dim: settings.size("linear_key_head_dim")?,
            value_dim: settings.size("linear_value_head_dim")?,
            window: settings.size("linear_conv_kernel_dim")?,
            many: settings.size("linear_num_householder")?,
        };
        if !product.heads.is_multiple_of(product.key_heads) {
            let message = "`linear_num_key_heads` does not divide `linear_num_value_heads`";
            return Err(Error::Config(message.into()));
        }
        let config = Self {
            kinds: types.iter().map(kind).collect::<Result<_>>()?,
            parts,
            times: settings.size("n_recurrent_loops")?,
            most_times: settings.size("loop_conditioning_max_loops")?,
            place: settings.size("loop_conditioning_hidden_size")?,
            rank: settings.size("loop_adapter_rank")?,
            inner: settings.size("intermediate_size")?,
            product,
            sizes,
        };
        settings.finish()?;
        Ok(config)
    }
}
