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
    "eos_token_id",
    "initializer_range",
    "pad_token_id",
    "torch_dtype",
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
        values.retain(|name, value| !value.is_null() && !IGNORED.contains(&name.as_str()));
        Ok(Self(values))
    }

    /// A setting that may be missing.
    pub fn optional<T: DeserializeOwned>(&mut self, name: &str) -> Result<Option<T>> {
        let Some(value) = self.0.remove(name) else {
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

    /// The base of the rotary position embedding, from the old or the new form
    /// of this setting.
    pub fn rope_base(&mut self) -> Result<f32> {
        let mut base = self.optional("rope_theta")?;
        for name in ["rope_scaling", "rope_parameters"] {
            let Some(values) = self.optional(name)? else {
                continue;
            };
            let mut inner = Self(values);
            inner.only("rope_type", "default")?;
            base = inner.optional("rope_theta")?.or(base);
            inner.finish()?;
        }
        base.ok_or_else(|| Error::Config("`rope_theta` is missing".into()))
    }

    /// Fails if there is a setting that nothing has asked for.
    pub fn finish(self) -> Result<()> {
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
