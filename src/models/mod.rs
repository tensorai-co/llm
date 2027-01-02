//! One folder for each model, with everything that is special about it. The
//! folder has the name that `config.json` gives as `model_type`.

use std::path::{Path, PathBuf};

use nn::{DType, Device};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::{
    Decoder, Error, Result,
    chat::{OpenFormat, read_json},
    config::Settings,
    decoder::Vision,
    image::{Cut, MarkNames},
    weights::{Names, PictureNames, Weights},
};

mod afmoe;
mod aion_instruct;
mod alice_ai;
mod apertus;
mod apertus1p5;
mod arcee;
mod bailing_hybrid;
mod bailing_moe;
mod bailing_moe_linear;
mod bienenelfe1;
mod bitnet;
mod cohere2;
mod cohere2_moe;
mod deepseek_v3;
mod dory;
mod dory2;
mod eka_v1;
mod ernie4_5;
mod ernie4_5_moe;
mod exaone;
mod exaone4;
mod exaone4_5;
mod falcon_h1;
mod flex_olmo;
mod flint;
mod gemma3;
mod gemma3n;
mod gemma4;
mod gemma4_unified;
mod gigachat4;
mod glm4;
mod glm4_moe_lite;
mod gpt_oss;
mod granite;
mod granite_swa;
mod granitemoe_swa;
mod granitemoehybrid;
mod gravity_moe;
mod hrm_text;
mod hunyuan_v1_dense;
mod hunyuan_v1_moe;
mod hyperclovax;
mod inkling2_loop;
mod internlm3;
mod jamba;
mod joyai_llm_flash;
mod k2_horizon;
mod kanana2_tiny;
mod kimi_linear;
mod kolibri1;
mod kolibri1_1;
mod laguna;
mod lfm2;
mod lfm2_moe;
mod lfm3;
mod llama;
mod mellum;
mod mimo;
mod minicpm;
mod minicpm5_moe;
mod minicpm_sala;
mod ministral3;
mod mistral;
mod mistral_large5;
mod mixtral;
mod motif;
mod muse_glimmer;
mod nanbeige;
mod nemotron_flash;
mod nemotron_h;
mod nemotron_h_puzzle;
mod olala;
mod olmicro;
mod olmo2;
mod olmo3;
mod olmo_hybrid;
mod olmoe;
mod pangu_embedded;
mod pangu_pro_moe;
mod param2moe;
mod parambharatgen;
mod phi3;
mod phi4flash;
mod phimoe;
mod plamo2;
mod plamo3;
mod qwen2;
mod qwen3;
mod qwen3_5;
mod qwen3_5_moe;
mod qwen3_moe;
mod qwen3_next;
mod qwen4_moe;
mod raon1_mini;
mod raon1_nano;
mod sage_ncp;
mod sarvam_moe;
mod seed_oss;
mod smollm3;
mod spark2_5;
mod trillion;
mod xing4_0;
mod youtu;
mod zaya;

type Build = fn(Settings, &Weights) -> Result<Decoder>;

/// How to prepare pictures, and the part of a model that reads them
type Opened = (Cut, Box<dyn Vision>);

/// How a model reads pictures.
#[derive(Debug)]
pub(crate) struct Pictures {
    pub marks: MarkNames,
    /// What the names of its weights start with
    starts: &'static [&'static str],
    /// What its GGUF files look like
    gguf: PictureNames,
    open: fn(PictureSettings, &Weights) -> Result<Opened>,
}

/// The settings of the part of a model that reads pictures
pub(crate) struct PictureSettings {
    /// `vision_config` in `config.json`
    pub vision: Settings,
    /// How to prepare pictures, from a file of its own
    pub processor: Value,
    /// The patches on each side of a group, if `config.json` says it outside of these
    pub group: Option<usize>,
    /// The groups in each picture, if it is always the same number
    pub groups: Option<usize>,
    /// The size of the vectors in the decoder
    pub hidden: usize,
    /// How exact its norms are
    pub eps: f32,
    /// Whether `config.json` says that the parts of a picture see later ones
    pub sees_ahead: bool,
}

impl PictureSettings {
    /// Nothing if the model does not read pictures.
    fn read(folder: &Path) -> Result<Option<Self>> {
        let mut settings = Settings::open(folder)?;
        let Some(vision) = settings.group("vision_config")? else {
            return Ok(None);
        };
        let mut processor = read_json(folder, "processor_config.json")?;
        processor = processor["image_processor"].take();
        if processor.is_null() {
            processor = read_json(folder, "preprocessor_config.json")?;
        }
        if processor.is_null() {
            return Ok(None);
        }
        let group = settings.optional("spatial_merge_size")?;
        let groups = settings.optional("mm_tokens_per_image")?;
        let mut text = settings.text()?;
        Ok(Some(Self {
            vision,
            processor,
            group,
            groups,
            hidden: text.size("hidden_size")?,
            eps: text.required("rms_norm_eps")?,
            sees_ahead: text.is("use_bidirectional_attention", "vision"),
        }))
    }

    /// The number that says how fast positions turn, or this one.
    pub fn rope_base(&mut self, usual: f32) -> Result<f32> {
        let base = self.vision.optional("rope_theta")?.unwrap_or(usual);
        let Some(mut rope) = self.vision.group("rope_parameters")? else {
            return Ok(base);
        };
        // Newer files have another name for the same.
        if !rope.is("rope_type", "axial") {
            rope.only("rope_type", "default")?;
        }
        Ok(rope.optional("rope_theta")?.unwrap_or(base))
    }

    /// One value for each color, such as `image_mean`
    pub fn colors(&self, name: &str) -> Result<[f32; 3]> {
        self.processed(&self.processor[name], name)
    }

    /// A size, such as `merge_size`
    pub fn number(&self, name: &str) -> Result<usize> {
        self.processed(&self.processor[name], name)
    }

    /// A limit in `size`
    pub fn limit(&self, name: &str) -> Result<usize> {
        self.processed(&self.processor["size"][name], name)
    }

    fn processed<T: DeserializeOwned>(&self, value: &Value, name: &str) -> Result<T> {
        T::deserialize(value).map_err(|_| {
            let message = format!("how to prepare pictures: `{name}` cannot be {value}");
            Error::Settings(message)
        })
    }
}

/// A kind of model that `llm` can open.
#[derive(Debug)]
#[non_exhaustive]
pub struct ModelKind {
    /// The name in `config.json`
    pub model_type: &'static str,
    /// The published models that were compared with Transformers, in the exact
    /// version. Others of the same type should work, too.
    pub compared: &'static [&'static str],
    build: Build,
    /// What its GGUF files look like, if `llm` can read them
    gguf: Option<Names>,
    /// If `llm` can also use the part that reads pictures
    pub(crate) pictures: Option<Pictures>,
    /// How it writes its answers
    pub(crate) format: OpenFormat,
}

/// All kinds of models that `llm` can open.
pub const MODELS: &[ModelKind] = &[
    afmoe::MODEL,
    aion_instruct::MODEL,
    alice_ai::MODEL,
    apertus::MODEL,
    apertus1p5::MODEL,
    arcee::MODEL,
    bailing_hybrid::MODEL,
    bailing_moe::MODEL,
    bailing_moe_linear::MODEL,
    bienenelfe1::MODEL,
    bitnet::MODEL,
    cohere2::MODEL,
    cohere2_moe::MODEL,
    deepseek_v3::MODEL,
    dory::MODEL,
    dory2::MODEL,
    eka_v1::MODEL,
    ernie4_5::MODEL,
    ernie4_5_moe::MODEL,
    exaone::MODEL,
    exaone4::MODEL,
    exaone4_5::MODEL,
    falcon_h1::MODEL,
    flex_olmo::MODEL,
    flint::MODEL,
    gemma3::MODEL,
    gemma3n::MODEL,
    gemma4::MODEL,
    gemma4_unified::MODEL,
    gigachat4::MODEL,
    glm4::MODEL,
    glm4_moe_lite::MODEL,
    gpt_oss::MODEL,
    granite::MODEL,
    granite_swa::MODEL,
    granitemoe_swa::MODEL,
    granitemoehybrid::MODEL,
    gravity_moe::MODEL,
    hrm_text::MODEL,
    hunyuan_v1_dense::MODEL,
    hunyuan_v1_moe::MODEL,
    hyperclovax::MODEL,
    inkling2_loop::MODEL,
    internlm3::MODEL,
    jamba::MODEL,
    joyai_llm_flash::MODEL,
    k2_horizon::MODEL,
    kanana2_tiny::MODEL,
    kimi_linear::MODEL,
    kolibri1::MODEL,
    kolibri1_1::MODEL,
    laguna::MODEL,
    lfm2::MODEL,
    lfm2_moe::MODEL,
    lfm3::MODEL,
    llama::MODEL,
    mellum::MODEL,
    mimo::MODEL,
    minicpm::MODEL,
    minicpm5_moe::MODEL,
    minicpm_sala::MODEL,
    ministral3::MODEL,
    mistral::MODEL,
    mistral_large5::MODEL,
    mixtral::MODEL,
    motif::MODEL,
    muse_glimmer::MODEL,
    nanbeige::MODEL,
    nemotron_flash::MODEL,
    nemotron_h::MODEL,
    nemotron_h_puzzle::MODEL,
    olala::MODEL,
    olmicro::MODEL,
    olmo2::MODEL,
    olmo3::MODEL,
    olmo_hybrid::MODEL,
    olmoe::MODEL,
    pangu_embedded::MODEL,
    pangu_pro_moe::MODEL,
    param2moe::MODEL,
    parambharatgen::MODEL,
    phi3::MODEL,
    phi4flash::MODEL,
    phimoe::MODEL,
    plamo2::MODEL,
    plamo3::MODEL,
    qwen2::MODEL,
    qwen3::MODEL,
    qwen3_5::MODEL,
    qwen3_5_moe::MODEL,
    qwen3_moe::MODEL,
    qwen3_next::MODEL,
    qwen4_moe::MODEL,
    raon1_mini::MODEL,
    raon1_nano::MODEL,
    sage_ncp::MODEL,
    sarvam_moe::MODEL,
    seed_oss::MODEL,
    smollm3::MODEL,
    spark2_5::MODEL,
    trillion::MODEL,
    xing4_0::MODEL,
    youtu::MODEL,
    zaya::MODEL,
];

/// Finds the code for a model.
fn find(settings: &mut Settings) -> Result<&'static ModelKind> {
    // Some files only have the name of the class, such as `MiniCPMForCausalLM`.
    let class: Option<Vec<String>> = settings.optional("architectures")?;
    let class = class.unwrap_or_default().into_iter().next();
    if let Some(name) = class.as_ref().and_then(|c| c.strip_suffix("ForCausalLM")) {
        settings.default("model_type", name.to_lowercase());
    }
    let mut name: String = settings.required("model_type")?;
    // Only one of Tencent's two files for this model has the name from Transformers.
    if name == "hunyuan" && class.as_deref() == Some("HunYuanMoEV1ForCausalLM") {
        name = "hunyuan_v1_moe".into();
    }
    let find = |name: &str| MODELS.iter().find(|model| model.model_type == name);
    // Most with this end are a part of a larger model.
    let short = name.strip_suffix("_text").unwrap_or(&name);
    find(&name).or_else(|| find(short)).ok_or_else(|| {
        let known: Vec<_> = MODELS.iter().map(|model| model.model_type).collect();
        let known = known.join(", ");
        Error::Config(format!(
            "models of the type `{name}` are not supported, only {known}"
        ))
    })
}

pub(crate) fn kind(folder: &Path) -> Result<&'static ModelKind> {
    find(&mut Settings::open(folder)?.text()?)
}

/// Opens a model with the weights from its folder, or from a GGUF file.
pub(crate) fn open(
    folder: &Path,
    file: Option<&Path>,
    dtype: DType,
    devices: &[Device],
) -> Result<Decoder> {
    let mut settings = Settings::open(folder)?.text()?;
    let model = find(&mut settings)?;
    if file.is_some() {
        settings.other_weights();
    }
    // This is about the weights in the folder.
    let compact = settings.compact()?;
    let weights = match (file, &model.gguf) {
        (None, _) => Weights::open(folder, dtype, compact, devices)?,
        (Some(file), Some(names)) => Weights::open_gguf(file, names, dtype, devices)?,
        (Some(_), None) => {
            let kind = model.model_type;
            let message = format!("GGUF files for models of the type `{kind}` are not supported");
            return Err(Error::Weight(message));
        }
    };
    // This part comes first, because the rest ignores its weights.
    let pictures = open_pictures(model, folder, file, &weights)?;
    let decoder = (model.build)(settings, &weights)?;
    weights.finish()?;
    Ok(match pictures {
        Some((cut, vision)) => decoder.with_vision(cut, vision),
        None => decoder,
    })
}

/// Opens the part that reads pictures, if there is one. GGUF files have it in a second file in
/// the same folder.
fn open_pictures(
    model: &ModelKind,
    folder: &Path,
    file: Option<&Path>,
    weights: &Weights,
) -> Result<Option<Opened>> {
    let Some(pictures) = &model.pictures else {
        return Ok(None);
    };
    let Some(settings) = PictureSettings::read(folder)? else {
        return Ok(None);
    };
    let Some(file) = file else {
        let opened = (pictures.open)(settings, weights)?;
        weights.finish_parts(pictures.starts)?;
        return Ok(Some(opened));
    };
    let Some(path) = picture_file(file) else {
        return Ok(None);
    };
    let (dtype, devices) = (weights.dtype(), weights.devices());
    let weights = Weights::open_pictures(&path, &pictures.gguf, dtype, devices)?;
    let opened = (pictures.open)(settings, &weights)?;
    weights.finish()?;
    Ok(Some(opened))
}

/// The file next to a GGUF file that has the part for pictures.
fn picture_file(file: &Path) -> Option<PathBuf> {
    let files = file.parent()?.read_dir().ok()?;
    let is_wanted = |path: &PathBuf| {
        let name = path.file_name().and_then(|name| name.to_str());
        let name = name.unwrap_or_default().to_lowercase();
        name.contains("mmproj") && name.ends_with(".gguf")
    };
    files
        .flatten()
        .map(|entry| entry.path())
        .filter(is_wanted)
        .min()
}
