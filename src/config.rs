use std::{ops::Range, path::Path};

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::{Error, Result};

/// Settings that do not change what a model computes.
const IGNORED: &[&str] = &[
    "_attn_implementation_autoset",
    "_name_or_path",
    "architectures",
    "attention_dropout", // only for training
    "attn_pdrop",        // only for training
    "auto_map",          // Python code in the same folder, which never runs here
    "bos_token_id",
    "dtype",
    "embd_pdrop",    // only for training
    "embed_dropout", // only for training
    "end_token_id",  // an older name of the next one
    "eos_token_id",
    "initializer_range",
    "output_router_logits",
    "pad_token_id",
    "resid_pdrop",           // only for training
    "router_aux_loss_coef",  // only for training
    "summary_first_dropout", // only for training
    "tokenizer_class",
    "torch_dtype",
    "transformers.js_config",
    "transformers_version",
    "unsloth_fixed", // a note about the other files
    "use_cache",
];

/// Settings for writing text that older versions of Transformers put next to those of the model.
/// `generation_config.json` has them now.
const WRITING: &[&str] = &[
    "add_cross_attention",
    "diversity_penalty",
    "do_sample",
    "early_stopping",
    "encoder_no_repeat_ngram_size",
    "id2label",
    "is_decoder",
    "is_encoder_decoder",
    "label2id",
    "length_penalty",
    "max_length",
    "min_length",
    "no_repeat_ngram_size",
    "num_beam_groups",
    "num_beams",
    "num_return_sequences",
    "output_attentions",
    "output_hidden_states",
    "output_scores",
    "remove_invalid_values",
    "repetition_penalty",
    "return_dict",
    "return_dict_in_generate",
    "temperature",
    "tie_encoder_decoder",
    "top_k",
    "top_p",
    "torchscript",
    "typical_p",
];

/// Settings of the parts of a larger model that read pictures or listen.
const PICTURES: &[&str] = &[
    "audio_config",
    "audio_soft_tokens_per_image",
    "audio_token_offset",
    "audio_tokenizer_config",
    "boi_token_index",
    "eoa_token_index",
    "eoi_token_index",
    "image_token_index",
    "image_token_offset",
    "mm_tokens_per_image",
    "multimodal_projector_bias",
    "out_hidden_size",
    "projector_hidden_act",
    "projector_hidden_size",
    "spatial_merge_size",
    "vision_config",
    "vision_feature_layer",
    "vision_soft_tokens_per_image",
    "vision_tokenizer_config",
];

/// The setting that says how the weights were made smaller
const QUANTIZATION: &str = "quantization_config";

/// The same from the file where NVIDIA's `modelopt` has it.
fn quantization(folder: &Path) -> Result<Option<Map<String, Value>>> {
    let path = folder.join("hf_quant_config.json");
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read(&path).map_err(|source| Error::Io { path, source })?;
    let wrong = |error: serde_json::Error| Error::Config(format!("hf_quant_config.json: {error}"));
    let mut file: Map<String, Value> = serde_json::from_slice(&text).map_err(wrong)?;
    let Some(Value::Object(mut group)) = file.remove("quantization") else {
        return Ok(None);
    };
    group.insert("quant_method".into(), "modelopt".into());
    Ok(Some(group))
}

/// The contents of `config.json`.
///
/// Each setting is taken out when it is read. [`finish`](Self::finish) fails if
/// any are left, because running a model slightly wrong is worse than not
/// running it.
pub(crate) struct Settings(Map<String, Value>);

impl Settings {
    pub fn open(folder: &Path) -> Result<Self> {
        let (mut path, mistral) = (folder.join("config.json"), folder.join("params.json"));
        // Most models from Mistral have both. Some have only the second one, which does not say
        // what kind of model it is.
        let is_usual = path.exists() || !mistral.exists();
        if !is_usual {
            path = mistral;
        }
        let text = std::fs::read(&path).map_err(|source| Error::Io { path, source })?;
        let mut values: Map<String, Value> =
            serde_json::from_slice(&text).map_err(|error| Error::Config(error.to_string()))?;
        if !is_usual {
            values.insert("model_type".into(), "mistral_large5".into());
        }
        if !values.contains_key(QUANTIZATION)
            && let Some(group) = quantization(folder)?
        {
            values.insert(QUANTIZATION.into(), group.into());
        }
        Ok(Self(values))
    }

    /// Leaves out how the weights in the folder are stored, if they come from another file.
    pub fn other_weights(&mut self) {
        // The second one is from Apple's MLX.
        self.ignore(&[QUANTIZATION, "quantization"]);
    }

    pub fn from_map(values: Map<String, Value>) -> Self {
        Self(values)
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

    /// Fails if the setting has any value.
    pub fn no_value(&mut self, name: &str) -> Result<()> {
        match self.optional::<Value>(name)? {
            Some(_) => Err(Error::Config(format!("`{name}` is not supported"))),
            None => Ok(()),
        }
    }

    /// For settings that have no effect because of another one.
    pub fn ignore(&mut self, names: &[&str]) {
        self.0.retain(|name, _| !names.contains(&name.as_str()));
    }

    /// The same for all settings that start like this.
    pub fn ignore_parts(&mut self, start: &str) {
        self.0.retain(|name, _| !name.starts_with(start));
    }

    /// Leaves only what is about text, if the model can also read pictures or sound.
    pub fn text(mut self) -> Result<Self> {
        let Some(mut text) = self.group("text_config")? else {
            return Ok(self);
        };
        // EXAONE 4.5 has it twice.
        if let Some(size) = text.0.get("vocab_size").cloned() {
            self.only("vocab_size", size)?;
        }
        for name in ["tie_word_embeddings", QUANTIZATION] {
            if let Some(value) = self.0.remove(name) {
                text.0.insert(name.into(), value);
            }
        }
        // The text part can have a type of its own.
        if let Some(kind) = self.0.remove("model_type") {
            text.0.entry("model_type").or_insert(kind);
        }
        self.ignore(PICTURES);
        self.ignore(IGNORED);
        self.ignore(WRITING);
        // For layers that guess several tokens at once
        self.ignore(&["mtp_config"]);
        self.only("language_model_only", false)?;
        // Tokens that stand for pictures
        let is_token = |name: &str| name.ends_with("_token_id");
        self.0.retain(|name, _| !is_token(name));
        self.finish()?;
        Ok(text)
    }

    pub fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Whether a setting has this value.
    pub fn is(&self, name: &str, value: &str) -> bool {
        self.0.get(name).and_then(Value::as_str) == Some(value)
    }

    /// Whether a setting has this value. If it does, nobody else has to read it.
    pub fn is_size(&mut self, name: &str, size: usize) -> bool {
        let is_same = self.0.get(name).and_then(Value::as_u64) == Some(size as u64);
        if is_same {
            self.0.remove(name);
        }
        is_same
    }

    /// Sets a setting that is not there.
    pub fn default(&mut self, name: &str, value: impl Into<Value>) {
        self.0.entry(name).or_insert(value.into());
    }

    /// For a setting that has another name in the files of some models.
    pub fn rename(&mut self, from: &str, to: &str) {
        if let Some(value) = self.0.remove(from) {
            self.default(to, value);
        }
    }

    /// For a setting that only repeats another one. Fails if the two differ.
    pub fn repeats(&mut self, name: &str, other: &str) -> Result<()> {
        match self.0.get(other).cloned() {
            Some(value) => self.only(name, value),
            None => Ok(()),
        }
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

    /// Which layers have experts, if the setting for it is there.
    pub fn expert_layers(&mut self, layers: usize) -> Result<Option<Vec<bool>>> {
        let Some(types) = self.optional::<Vec<String>>("mlp_layer_types")? else {
            return Ok(None);
        };
        if types.len() != layers {
            let message = "`mlp_layer_types` has another number of layers";
            return Err(Error::Config(message.into()));
        }
        let kinds = types.iter().map(|kind| match kind.as_str() {
            "sparse" => Ok(true),
            "dense" => Ok(false),
            other => Err(unknown_layer(other)),
        });
        kinds.collect::<Result<_>>().map(Some)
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

    /// How the weights are stored, if they have 8 bits or less.
    pub fn compact(&mut self) -> Result<Option<Compact>> {
        let method = self
            .0
            .get(QUANTIZATION)
            .and_then(|group| group.get("quant_method"));
        let method = method.and_then(Value::as_str).map(str::to_owned);
        // 4-bit floats need a model that knows how its files name their parts.
        let algorithm = self
            .0
            .get(QUANTIZATION)
            .and_then(|group| group.get("quant_algo"));
        if algorithm.is_some_and(|name| name == "NVFP4") {
            return Ok(None);
        }
        let name = match method.as_deref() {
            Some(name @ ("fp8" | "mxfp8" | "compressed-tensors" | "modelopt" | "bitnet")) => name,
            _ => return Ok(None),
        };
        let mut group: Self = self.required(QUANTIZATION).map(Self)?;
        // The type of each weight in the file says whether it was converted.
        // Inputs stay in the type the model runs in, which is more exact.
        group.ignore(&["quant_method", "modules_to_not_convert"]);
        group.ignore(&["ignore", "ignored_layers"]);
        let compact = if name == "bitnet" {
            self.ignore(&["is_bitnet_config"]);
            group.only("quantization_mode", "offline")?;
            // The other layer divides by the scale in the file.
            let multiplies = group.is("linear_class", "autobitlinear");
            if multiplies {
                group.ignore(&["linear_class"]);
            }
            group.only("linear_class", "bitlinear")?;
            Compact::Signs { multiplies }
        } else if name == "modelopt" {
            group.only("quant_algo", "FP8")?;
            // Which of its two files has the settings changes how much is there.
            group.modelopt()?;
            Compact::Matrix
        } else if name == "mxfp8" {
            group.only("dequantize", false)?;
            group.ignore(&["activation_scheme"]);
            Compact::Block(group.required("weight_block_size")?)
        } else if name == "fp8" {
            group.only("fmt", "e4m3")?;
            // Each scale is a power of two, but the files have it as a plain number.
            group.only("scale_fmt", "ue8m0")?;
            group.only("weight_per_tensor", false)?;
            group.only("act_per_tensor", false)?;
            group.only("dequantize", false)?;
            // Tables that are in FP8 as well
            group.ignore(&["activation_scheme", "modules_to_convert"]);
            match group.optional("weight_block_size")? {
                Some(block) => Compact::Block(block),
                None => Compact::Matrix,
            }
        } else {
            group.compressed_tensors()?
        };
        group.finish()?;
        Ok(Some(compact))
    }

    /// Fails if these weights are not in FP8.
    fn modelopt(&mut self) -> Result<()> {
        self.ignore(&["exclude_modules", "group_size", "kv_cache_quant_algo"]);
        self.ignore(&["kv_cache_scheme", "producer"]);
        let groups: Option<Map<String, Value>> = self.optional("config_groups")?;
        for (_, group) in groups.unwrap_or_default() {
            let weights = group.get("weights").and_then(Value::as_object);
            let mut weights = Self(weights.cloned().unwrap_or_default());
            weights.only("type", "float")?;
            weights.only("num_bits", 8)?;
            weights.only("dynamic", false)?;
            weights.finish()?;
        }
        Ok(())
    }

    /// Fails if these weights are not in FP8, or not all in the same way.
    fn compressed_tensors(&mut self) -> Result<Compact> {
        // The other name is for files where all of this is only written down later.
        let format: Option<String> = self.optional("format")?;
        if !matches!(
            format.as_deref(),
            None | Some("float-quantized" | "naive-quantized")
        ) {
            let message = "`format` is another one than FP8, which is not supported";
            return Err(Error::Config(message.into()));
        }
        self.ignore(&["kv_cache_scheme"]);
        self.only("quantization_status", "compressed")?;
        self.ignore(&["global_compression_ratio", "version"]);
        self.only("sparsity_config", Value::Object(Map::new()))?;
        if let Some(mut turns) = self.group("transform_config")? {
            let groups: Option<Map<String, Value>> = turns.optional("config_groups")?;
            for group in groups.unwrap_or_default().values() {
                let parts = group.get("apply").and_then(Value::as_array);
                let places = parts.into_iter().flatten().map(|part| &part["location"]);
                // The weights in the file are already turned. Everything else would have to
                // be turned while the model runs.
                let is_done = |place: &Value| {
                    let place = place.as_str().unwrap_or_default();
                    matches!(place, "weight_input" | "weight_output")
                };
                if !places.into_iter().all(is_done) {
                    let message = "`transform_config` changes more than weights, which is not \
                                   supported";
                    return Err(Error::Config(message.into()));
                }
            }
            turns.finish()?;
        }
        let groups: Map<String, Value> = self.required("config_groups")?;
        let mut found = None;
        for (_, group) in groups {
            let mut group: Self = serde_json::from_value(group)
                .map(Self)
                .map_err(|error| Error::Config(error.to_string()))?;
            let mut weights = group.required("weights").map(Self)?;
            weights.only("type", "float")?;
            weights.only("num_bits", 8)?;
            let block = weights.optional("block_structure")?;
            let compact = match block {
                Some(block) => {
                    weights.only("strategy", "block")?;
                    Compact::Block(block)
                }
                None if weights.is("strategy", "tensor") => {
                    weights.ignore(&["strategy"]);
                    Compact::Matrix
                }
                None => {
                    weights.only("strategy", "channel")?;
                    Compact::Row
                }
            };
            if *found.get_or_insert(compact) != compact {
                let message = "`config_groups` has several kinds of FP8, which is not supported";
                return Err(Error::Config(message.into()));
            }
            weights.only("symmetric", true)?;
            weights.only("dynamic", false)?;
            // How the scales were found. The file itself has their type.
            weights.ignore(&["actorder", "observer", "observer_kwargs", "scale_dtype"]);
            weights.finish()?;
            group.only("format", "float-quantized")?;
            group.ignore(&["input_activations", "targets"]);
            group.finish()?;
        }
        found.ok_or_else(|| Error::Config("`config_groups` is empty".into()))
    }

    /// Fails if there is a setting that nothing has asked for.
    pub fn finish(mut self) -> Result<()> {
        self.0.retain(|_, value| !value.is_null());
        self.ignore(IGNORED);
        self.ignore(WRITING);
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

/// How weights with 8 bits or less are stored. The first three are FP8, and say which values
/// share a scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Compact {
    /// Blocks of this many rows and columns, as DeepSeek introduced it
    Block([usize; 2]),
    /// Each row, as the library `compressed-tensors` stores it
    Row,
    /// The whole matrix, as Mistral and NVIDIA have it
    Matrix,
    /// Only -1, 0 and 1, with four of them in each byte and a scale for the whole matrix, as
    /// in BitNet. Everything that goes into such a layer is rounded to 8 bits.
    Signs { multiplies: bool },
}

/// How the normalization layers of a model work.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Norm {
    pub eps: f32,
    /// Added to each weight, because the files have only the difference
    pub offset: f32,
    /// Whether they also subtract the mean, and add a bias if there is one
    pub centered: bool,
    /// Whether there are no weights
    pub is_plain: bool,
    /// Whether they have no weights, and give each row the length 1
    pub unit: bool,
    /// Into how many parts of the same size they cut each row. Each part has a length of
    /// its own.
    pub groups: usize,
    /// Whether two small layers after the norm decide how much of each value to keep, and what
    /// the result is multiplied with
    pub gate: Option<f32>,
}

impl Norm {
    /// A usual one that only looks at the length of a row.
    pub const fn rms(eps: f32) -> Self {
        Self {
            eps,
            offset: 0.0,
            centered: false,
            is_plain: false,
            unit: false,
            groups: 1,
            gate: None,
        }
    }

    /// A usual one that also subtracts the mean.
    pub const fn layer(eps: f32) -> Self {
        Self {
            centered: true,
            is_plain: false,
            ..Self::rms(eps)
        }
    }
}

/// The settings that all models have.
pub(crate) struct Sizes {
    pub vocabulary: usize,
    /// Rows of the embedding after these, which text never needs
    pub unused_rows: usize,
    /// The same for the head
    pub unused_scores: usize,
    /// The most positions the model was made for
    pub context: usize,
    pub layers: usize,
    /// Layers that read the cache of another one in this range, so they are on one device
    pub together: Option<Range<usize>>,
    pub hidden: usize,
    pub heads: usize,
    /// Several query heads can share a key head.
    pub key_heads: usize,
    pub head_dim: usize,
    pub norm: Norm,
    /// Whether there is one after the last layer
    pub has_last_norm: bool,
    /// Whether the embedding is also the head
    pub tied: bool,
    /// Whether each column of the head is made one long
    pub even_head: bool,
    /// Whether each row of the embedding goes through a norm without weights
    pub even_rows: bool,
    pub factors: Factors,
}

/// Fixed numbers that some models multiply with, so that training works the same in
/// every size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Factors {
    pub embedding: f32,
    /// For what each part of a layer adds
    pub residual: f32,
    pub scores: f32,
    /// If there is one, scores come close to it, but do not go beyond.
    pub limit: Option<f32>,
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
            unused_rows: 0,
            unused_scores: 0,
            context: settings.size("max_position_embeddings")?,
            layers: settings.size("num_hidden_layers")?,
            together: None,
            hidden,
            heads,
            key_heads,
            head_dim,
            norm: Norm::rms(settings.required("rms_norm_eps")?),
            has_last_norm: true,
            tied: settings.optional("tie_word_embeddings")?.unwrap_or(false),
            even_head: false,
            even_rows: false,
            factors: Factors {
                embedding: 1.0,
                residual: 1.0,
                scores: 1.0,
                limit: None,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn compact(group: Value) -> Result<Option<Compact>> {
        let values = [(QUANTIZATION.to_owned(), group)];
        Settings::from_map(values.into_iter().collect()).compact()
    }

    #[test]
    fn reads_how_fp8_is_stored() {
        // As in Nanbeige 4.3
        let blocks = json!({
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "ignored_layers": ["lm_head"],
            "modules_to_not_convert": ["lm_head"],
        });
        assert_eq!(compact(blocks).unwrap(), Some(Compact::Block([128, 128])));
        // As in Spark X2.6
        let mut rows = json!({
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {"group_0": {
                "format": "float-quantized",
                "targets": ["Linear"],
                "weights": {
                    "type": "float",
                    "num_bits": 8,
                    "strategy": "channel",
                    "symmetric": true,
                    "dynamic": false,
                    "scale_dtype": "torch.float32",
                },
            }},
        });
        assert_eq!(compact(rows.clone()).unwrap(), Some(Compact::Row));
        rows["config_groups"]["group_0"]["weights"]["symmetric"] = json!(false);
        assert!(compact(rows).is_err());
    }
}
