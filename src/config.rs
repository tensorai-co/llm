use std::path::Path;

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::{Error, Result};

/// Settings that do not change what a model computes.
const IGNORED: &[&str] = &[
    "_name_or_path",
    "architectures",
    "attention_dropout", // only for training
    "bos_token_id",
    "dtype",
    "embd_pdrop", // only for training
    "eos_token_id",
    "initializer_range",
    "output_router_logits",
    "pad_token_id",
    "resid_pdrop",          // only for training
    "router_aux_loss_coef", // only for training
    "torch_dtype",
    "transformers.js_config",
    "transformers_version",
    "use_cache",
];

/// The contents of `config.json`.
///
/// Each setting is taken out when it is read. [`finish`](Self::finish) fails if
/// any are left, because running a model slightly wrong is worse than not
/// running it.
pub(crate) struct Settings(Map<String, Value>);

impl Settings {
    pub fn open(folder: &Path) -> Result<Self> {
        let path = folder.join("config.json");
        let text = std::fs::read(&path).map_err(|source| Error::Io { path, source })?;
        let mut values: Map<String, Value> =
            serde_json::from_slice(&text).map_err(|error| Error::Config(error.to_string()))?;
        values.retain(|name, _| !IGNORED.contains(&name.as_str()));
        Ok(Self(values))
    }

    /// A setting that may be missing or `null`.
    pub fn optional<T: DeserializeOwned>(&mut self, name: &str) -> Result<Option<T>> {
        let Some(value) = self.0.remove(name).filter(|value| !value.is_null()) else {
            return Ok(None);
        };
        let wrong = || Error::Config(format!("`{name}` cannot be {value}"));
        T::deserialize(&value).map(Some).map_err(|_| wrong())
    }

    /// A setting that has to be there.
    pub fn required<T: DeserializeOwned>(&mut self, name: &str) -> Result<T> {
        let missing = || Error::Config(format!("`{name}` is missing"));
        self.optional(name)?.ok_or_else(missing)
    }

    /// A size, which cannot be zero.
    pub fn size(&mut self, name: &str) -> Result<usize> {
        match self.required(name)? {
            0 => Err(Error::Config(format!("`{name}` cannot be 0"))),
            size => Ok(size),
        }
    }

    /// Fails if the setting is there with another value.
    pub fn only(&mut self, name: &str, supported: impl Into<Value>) -> Result<()> {
        match self.0.remove(name) {
            Some(value) if value != supported.into() => Err(Error::Config(format!(
                "`{name}` is {value}, which is not supported"
            ))),
            _ => Ok(()),
        }
    }

    /// For settings that have no effect because of another one.
    pub fn ignore(&mut self, names: &[&str]) {
        self.0.retain(|name, _| !names.contains(&name.as_str()));
    }

    /// Leaves only what is about text, if the model can also read pictures or sound.
    pub fn text(mut self) -> Result<Self> {
        let Some(mut text) = self.group("text_config")? else {
            return Ok(self);
        };
        text.0.retain(|name, _| !IGNORED.contains(&name.as_str()));
        for name in ["model_type", "tie_word_embeddings", "quantization_config"] {
            if let Some(value) = self.0.remove(name) {
                text.0.insert(name.into(), value);
            }
        }
        self.only("language_model_only", false)?;
        // Tokens that stand for pictures
        let is_token = |name: &str| name.ends_with("_token_id");
        self.0
            .retain(|name, _| name != "vision_config" && !is_token(name));
        self.finish()?;
        Ok(text)
    }

    pub fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Sets a setting that is not there.
    pub fn default(&mut self, name: &str, value: impl Into<Value>) {
        self.0.entry(name).or_insert(value.into());
    }

    /// A setting that contains other settings.
    pub fn group(&mut self, name: &str) -> Result<Option<Self>> {
        Ok(self.optional(name)?.map(Self))
    }

    /// What each layer is, if the file says it.
    pub fn layer_types(&mut self, layers: usize) -> Result<Option<Vec<String>>> {
        let types: Option<Vec<String>> = self.optional("layer_types")?;
        match &types {
            Some(types) if types.len() != layers => Err(Error::Config(format!(
                "`layer_types` has {} layers instead of {layers}",
                types.len()
            ))),
            _ => Ok(types),
        }
    }

    /// Fails if a layer cannot see all earlier positions.
    pub fn no_sliding_window(&mut self, layers: usize) -> Result<()> {
        self.only("use_sliding_window", false)?;
        self.ignore(&["sliding_window", "max_window_layers"]);
        let types = self.layer_types(layers)?.unwrap_or_default();
        match types.iter().find(|kind| *kind != "full_attention") {
            Some(kind) => Err(unknown_layer(kind)),
            None => Ok(()),
        }
    }

    /// The blocks that share a scale, if the weights are in FP8 as DeepSeek
    /// introduced it.
    pub fn fp8(&mut self) -> Result<Option<[usize; 2]>> {
        const NAME: &str = "quantization_config";
        let method = self.0.get(NAME).and_then(|group| group.get("quant_method"));
        if method.and_then(Value::as_str) != Some("fp8") {
            return Ok(None);
        }
        let mut group: Self = self.required(NAME).map(Self)?;
        group.only("fmt", "e4m3")?;
        group.only("weight_per_tensor", false)?;
        group.only("act_per_tensor", false)?;
        // The type of each weight in the file says whether it was converted.
        // Inputs stay in the type the model runs in, which is more exact.
        group.ignore(&[
            "quant_method",
            "modules_to_not_convert",
            "activation_scheme",
        ]);
        let block = group.required("weight_block_size")?;
        group.finish()?;
        Ok(Some(block))
    }

    /// Fails if there is a setting that nothing has asked for.
    pub fn finish(mut self) -> Result<()> {
        self.0.retain(|_, value| !value.is_null());
        if self.0.is_empty() {
            return Ok(());
        }
        let names: Vec<_> = self.0.keys().map(|name| format!("`{name}`")).collect();
        let names = names.join(", ");
        Err(Error::Config(format!(
            "not supported for this model: {names}"
        )))
    }
}

pub(crate) fn unknown_layer(kind: &str) -> Error {
    Error::Config(format!("the layer type `{kind}` is not supported"))
}

/// How the normalization layers of a model work.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Norm {
    pub eps: f32,
    /// Whether the files say how far each weight is from 1
    pub from_one: bool,
}

/// The settings that all models have.
pub(crate) struct Sizes {
    pub vocabulary: usize,
    /// The most positions the model was made for
    pub context: usize,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    /// Several query heads can share a key head.
    pub key_heads: usize,
    pub head_dim: usize,
    pub norm: Norm,
    /// Whether the embedding is also the head
    pub tied: bool,
}

impl Sizes {
    pub fn read(settings: &mut Settings) -> Result<Self> {
        let hidden = settings.size("hidden_size")?;
        let heads = settings.size("num_attention_heads")?;
        let key_heads = settings.optional("num_key_value_heads")?.unwrap_or(heads);
        let head_dim = settings.optional("head_dim")?.unwrap_or(hidden / heads);
        if key_heads == 0 || head_dim == 0 {
            let message = "`num_key_value_heads` and `head_dim` cannot be 0";
            return Err(Error::Config(message.into()));
        }
        Ok(Self {
            vocabulary: settings.size("vocab_size")?,
            context: settings.size("max_position_embeddings")?,
            layers: settings.size("num_hidden_layers")?,
            hidden,
            heads,
            key_heads,
            head_dim,
            norm: Norm {
                eps: settings.required("rms_norm_eps")?,
                from_one: false,
            },
            tied: settings.optional("tie_word_embeddings")?.unwrap_or(false),
        })
    }
}
