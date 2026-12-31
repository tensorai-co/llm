//! The fixed list of models. Each name stands for the same exact files everywhere.
//!
//! A name is `model:size@version`, such as `qwen3.5:4b@q4_k_m`. Without a version, it
//! means the original, or the one with 8 bits if the original is large.

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::{LazyLock, OnceLock},
};

use hf::Part;
use serde::Deserialize;

use crate::{Capability, Error, Modality, Result};

/// The most that a model can have to download if nobody asked for a smaller version
const LARGE: u64 = 24_000_000_000;

/// A model in one size, such as `qwen3.5:4b`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Listed {
    /// Its name without a version
    pub name: String,
    /// Who made it
    pub publisher: String,
    /// The day when it appeared, such as `2026-02-16`
    pub added: String,
    /// Whether it only continues a text. All others were trained to chat.
    #[serde(default, rename = "base")]
    pub is_base: bool,
    /// What it reads
    #[serde(default = "only_text")]
    pub input_modalities: Vec<Modality>,
    /// What it writes
    #[serde(default = "only_text")]
    pub output_modalities: Vec<Modality>,
    /// What it can do besides chatting. This is only what works in `llm`: some models can do
    /// more.
    #[serde(default)]
    pub capabilities: Vec<Capability>,
    /// The page with the settings and the tokenizer, if no version is a whole page
    #[serde(default)]
    pub(crate) settings: Option<String>,
    /// The original comes first, then smaller ones.
    pub versions: Vec<Version>,
}

/// One form of the weights, always the same files.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Version {
    /// The type of the numbers, such as `fp8`
    #[serde(rename = "version")]
    pub name: String,
    /// Where the files come from, with the exact commit
    pub address: String,
    /// The file next to a GGUF file that has the part for pictures
    #[serde(default)]
    pub(crate) pictures: Option<String>,
    /// The size of its weights in bytes
    pub download: u64,
    /// About how many bytes they need on the GPU
    pub memory: u64,
}

fn only_text() -> Vec<Modality> {
    vec![Modality::Text]
}

static MODELS: LazyLock<Vec<Listed>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../models.json")).expect("a test reads this file")
});

/// All models, the newest first.
pub fn models() -> &'static [Listed] {
    &MODELS
}

static FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the models in this folder from now on. The default is the one that all tools for
/// Hugging Face share.
///
/// Models that are already in the shared folder still work, and are not downloaded again. But
/// [`Entry::remove`] never deletes them, because other programs may need them.
///
/// This works once, before anything else here. It returns whether it did.
pub fn set_folder(folder: impl Into<PathBuf>) -> bool {
    FOLDER.set(folder.into()).is_ok()
}

/// The folder for downloads.
pub fn folder() -> Result<PathBuf> {
    Ok(own().folder()?)
}

/// The folder for downloads, with the usual settings.
fn own() -> hf::Options {
    let options = hf::options();
    match FOLDER.get() {
        Some(folder) => options.cache(folder),
        None => options,
    }
}

/// The folders where models can be. The one for downloads comes first.
fn places() -> Vec<hf::Options> {
    let mut places = vec![own()];
    if FOLDER.get().is_some() {
        places.push(hf::options());
    }
    places
}

/// Downloads a model, unless it is already on this computer. Nothing else in `llm` uses
/// the network. [`Entry::download`] also tells how far it is.
///
/// ```no_run
/// llm::download("qwen3.5:4b@q4_k_m")?;
/// # Ok::<(), llm::Error>(())
/// ```
pub fn download(name: &str) -> Result<()> {
    find(name)?.download(|_| ())
}

impl Listed {
    /// The version for those who don't ask for one: the original, unless it is large and
    /// there is one with 8 bits.
    fn default_version(&self) -> &Version {
        let original = &self.versions[0];
        let mut versions = self.versions.iter();
        let small = versions.find(|version| matches!(&*version.name, "fp8" | "q8_0"));
        small
            .filter(|_| original.download > LARGE)
            .unwrap_or(original)
    }

    /// The model in each of its versions.
    pub fn entries(&'static self) -> impl Iterator<Item = Entry> {
        self.versions.iter().map(move |version| Entry {
            model: self,
            version,
            is_open: false,
        })
    }

    /// Finds a version, or takes the default if the name is empty.
    fn entry(&'static self, version: &str) -> Result<Entry> {
        if version.is_empty() {
            return Ok(Entry {
                model: self,
                version: self.default_version(),
                is_open: true,
            });
        }
        let mut entries = self.entries();
        let found = entries.find(|entry| entry.version.name.eq_ignore_ascii_case(version));
        found.ok_or_else(|| {
            let names: Vec<_> = self.versions.iter().map(|version| &*version.name).collect();
            let (name, names) = (&self.name, names.join(", "));
            Error::Name(format!("`{name}` has no version `{version}`, only {names}"))
        })
    }
}

impl Version {
    /// The page and the path of a GGUF file, or `None` if the version is a whole page.
    fn file(&self) -> Option<(String, &str)> {
        let (page, rest) = self.address.split_once("/blob/")?;
        let (commit, file) = rest.split_once('/')?;
        Some((format!("{page}/tree/{commit}"), file))
    }
}

/// A model in one of its versions.
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    /// The model
    pub model: &'static Listed,
    /// One of its versions
    pub version: &'static Version,
    /// Nobody asked for this version.
    is_open: bool,
}

/// Where the files of a model are.
pub(crate) struct Files {
    /// The settings and the tokenizer, and the weights if they are not in a file of their own
    pub folder: PathBuf,
    /// A GGUF file
    pub weights: Option<PathBuf>,
}

impl Entry {
    /// Whether this is what the publisher released, and not a smaller version of it.
    pub fn is_original(&self) -> bool {
        self.version.address == self.settings()
    }

    /// The page with the settings and the tokenizer, whatever the version is: that of the
    /// original, if anybody can download it
    fn settings(&self) -> &'static str {
        let original = &self.model.versions[0].address;
        self.model.settings.as_ref().unwrap_or(original)
    }

    /// Whether all of its files are on this computer.
    pub fn is_here(&self) -> bool {
        places().iter().any(|options| self.is_in(options))
    }

    /// Whether it is only in the folder that all tools for Hugging Face share, see
    /// [`set_folder`].
    pub fn is_shared(&self) -> bool {
        !self.is_in(&own()) && self.is_here()
    }

    fn is_in(&self, options: &hf::Options) -> bool {
        let options = options.clone().offline(true);
        let Some((page, file)) = self.version.file() else {
            return matches!(options.cached(&*self.version.address), Ok(Some(_)));
        };
        let has = |file| matches!(options.cached_file(&*page, file), Ok(Some(_)));
        has(file)
            && self.version.pictures.as_deref().is_none_or(has)
            && options.config(self.settings()).is_ok()
    }

    /// How many bytes of its weights are on this computer. After a download that stopped, these
    /// are the files that are complete.
    pub fn downloaded_bytes(&self) -> u64 {
        let places = places();
        let bytes = places.iter().map(|options| self.bytes_in(options));
        bytes.max().unwrap_or(0)
    }

    fn bytes_in(&self, options: &hf::Options) -> u64 {
        let size = match self.version.file() {
            None => options.size(&*self.version.address, Part::Weights),
            Some((page, file)) => {
                let files = [Some(file), self.version.pictures.as_deref()];
                let files: Vec<_> = files.into_iter().flatten().collect();
                options.size(&*page, Part::Files(&files))
            }
        };
        size.unwrap_or(0).min(self.version.download)
    }

    /// The version to open, or an error if the model has to be downloaded first. If nobody
    /// asked for a version, it can be another one that is on this computer.
    pub fn here(self) -> Result<Self> {
        self.here_in(&places())
    }

    fn here_in(self, places: &[hf::Options]) -> Result<Self> {
        let is_here = |entry: &Self| places.iter().any(|options| entry.is_in(options));
        if is_here(&self) {
            return Ok(self);
        }
        let mut here = Vec::new();
        if self.is_open {
            here.extend(self.model.entries().filter(is_here));
        }
        match here[..] {
            [entry] => Ok(entry),
            [] => Err(Error::NotHere(self.to_string())),
            _ => {
                let names: Vec<_> = here.iter().map(Self::to_string).collect();
                let names = names.join(" and ");
                Err(Error::Name(format!("which version? You have {names}")))
            }
        }
    }

    /// Downloads what is not here yet, and reports how far it is.
    pub fn download(&self, progress: impl Fn(hf::Progress) + Send + Sync + 'static) -> Result<()> {
        self.download_until(progress, || false)
    }

    /// The same, but it asks about ten times in a second whether to stop. Then the result is
    /// [`hf::Error::Stopped`]. What is finished stays, and the next download goes on with it.
    pub fn download_until(
        &self,
        progress: impl Fn(hf::Progress) + Send + Sync + 'static,
        is_stopped: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Result<()> {
        if !self.is_shared() {
            self.files(&own().progress(progress).stop_when(is_stopped))?;
        }
        Ok(())
    }

    /// Deletes this version from this computer, also if only a part of it is here, and returns
    /// how many bytes that gives back. Files that another version needs stay.
    ///
    /// Nobody should use the model at that time.
    pub fn remove(&self) -> Result<u64> {
        self.remove_in(&own())
    }

    fn remove_in(&self, options: &hf::Options) -> Result<u64> {
        let others = self
            .model
            .entries()
            .filter(|other| other.version.address != self.version.address && other.is_in(options));
        let others: Vec<_> = others.map(|other| other.version).collect();
        let has_file = |version: &&Version| version.file().is_some();
        // All GGUF files of a model share the settings.
        let is_shared = others.iter().any(has_file);
        let Some((page, file)) = self.version.file() else {
            let is_shared = is_shared && self.version.address == self.settings();
            let part = if is_shared { Part::Weights } else { Part::All };
            return Ok(options.remove(&*self.version.address, part)?);
        };
        let mut files = vec![file];
        // Several versions can have the same file for pictures.
        let pictures = self.version.pictures.as_deref();
        files.extend(pictures.filter(|pictures| {
            let mut others = others.iter().filter_map(|version| {
                let (page, _) = version.file()?;
                Some((page, version.pictures.as_deref()?))
            });
            !others.any(|other| other == (page.clone(), pictures))
        }));
        let mut freed = options.remove(&*page, Part::Files(&files))?;
        if !is_shared {
            freed += options.remove(self.settings(), Part::Config)?;
        }
        Ok(freed)
    }

    /// Finds the files, and downloads those that are missing, unless it has to stay offline.
    fn files(&self, options: &hf::Options) -> Result<Files> {
        let Some((page, file)) = self.version.file() else {
            return Ok(Files {
                folder: options.fetch(&*self.version.address)?,
                weights: None,
            });
        };
        let folder = options.config(self.settings())?.folder;
        // The model finds the second one next to the first.
        let mut wanted = vec![file];
        wanted.extend(self.version.pictures.as_deref());
        let mut paths = options.files(&*page, &wanted)?;
        Ok(Files {
            folder,
            weights: Some(paths.swap_remove(0)),
        })
    }
}

/// `model:size@version`
impl fmt::Display for Entry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.model.name, self.version.name)
    }
}

/// The files of a model on this computer. This never uses the network.
pub(crate) fn files(name: &str) -> Result<(Entry, Files)> {
    let places = places();
    let entry = find(name)?.here_in(&places)?;
    let options = places.into_iter().find(|options| entry.is_in(options));
    let options = options.unwrap_or_else(own).offline(true);
    Ok((entry, entry.files(&options)?))
}

/// Finds a model by its name. It never guesses: if the name is not in the list, the error
/// says which ones are similar.
pub fn find(text: &str) -> Result<Entry> {
    let error = |message: String| Err(Error::Name(message));
    if text.is_empty() {
        return error("the name of the model is empty".into());
    }
    let (name, version) = text.split_once('@').unwrap_or((text, ""));
    let mut models = models().iter();
    if let Some(model) = models.find(|model| model.name.eq_ignore_ascii_case(name)) {
        return model.entry(version);
    }
    let part = plain(name);
    let start = |known: &str| plain(known.split(':').next().unwrap_or(known));
    let names = || self::models().iter().map(|model| &*model.name);
    let sizes: Vec<_> = names().filter(|known| start(known) == part).collect();
    if !sizes.is_empty() {
        return error(format!("which size? There is {}", sizes.join(", ")));
    }
    // The same name in another way of writing, such as `Model-7B`
    if let Some(known) = names().find(|known| plain(known) == part) {
        return error(format!(
            "there is no model `{text}`. It is called `{known}`"
        ));
    }
    let mut similar: Vec<_> = names()
        .filter(|known| plain(known).contains(&part))
        .collect();
    // The shortest names are the closest.
    similar.sort_by_key(|known| known.len());
    similar.truncate(8);
    error(if similar.is_empty() {
        format!("there is no model `{text}` in the list")
    } else {
        let similar = similar.join(", ");
        format!("there is no model `{text}`. Similar ones are: {similar}")
    })
}

/// A name without what people write in different ways: `maker/Model-7B` is `model:7b`.
fn plain(name: &str) -> String {
    let name = Path::new(name).file_name().unwrap_or_default();
    let name = name.to_string_lossy().to_lowercase();
    let mut name = &name[..];
    // Words that say nothing about which model it is
    for end in ["-instruct", "-it", "-chat"] {
        name = name.strip_suffix(end).unwrap_or(name);
    }
    name.replace(['-', ':', '_'], "")
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, fs};

    use tempfile::TempDir;

    use super::*;

    fn entries() -> impl Iterator<Item = Entry> {
        models().iter().flat_map(Listed::entries)
    }

    #[test]
    fn has_every_model_that_was_compared() {
        let compared = crate::MODELS.iter().flat_map(|kind| kind.compared);
        let compared: BTreeSet<&str> = compared.copied().collect();
        let here: BTreeSet<_> = entries().map(|entry| &*entry.version.address).collect();
        assert_eq!(here.len(), entries().count());
        let missing: Vec<_> = compared.difference(&here).collect();
        assert!(missing.is_empty(), "run scripts/models.py: {missing:?}");
        assert!(models().is_sorted_by(|a, b| a.added >= b.added));
        for entry in entries() {
            let version = entry.version;
            let file = version.file();
            assert_eq!(file.is_none(), !version.address.ends_with(".gguf"));
            let page = file.map_or(version.address.clone(), |(page, _)| page);
            assert!(page.parse::<hf::Name>().unwrap().is_exact(), "{entry}");
            assert!(version.memory * 2 >= version.download, "{entry}");
        }
        for model in models() {
            assert!(model.versions.len() <= 3, "{}", model.name);
            let is_page = model.versions[0].file().is_none();
            assert_eq!(is_page, model.settings.is_none(), "{}", model.name);
            if let Some(page) = &model.settings {
                assert!(
                    page.parse::<hf::Name>().unwrap().is_exact(),
                    "{}",
                    model.name
                );
            }
            let mut versions = model.versions.iter();
            assert!(
                versions.any(|version| compared.contains(&*version.address)),
                "{} was not compared",
                model.name
            );
        }
    }

    #[test]
    fn every_name_finds_its_model() {
        let mut names = BTreeSet::new();
        for entry in entries() {
            let name = entry.to_string();
            assert!(names.insert(plain(&name)), "{name}");
            assert_eq!(find(&name).unwrap().to_string(), name);
            assert_eq!(find(&name.to_uppercase()).unwrap().to_string(), name);
        }
        for (text, name) in [
            ("qwen3:0.6b", "qwen3:0.6b@bf16"),
            ("qwen3:32b", "qwen3:32b@fp8"), // The original is large.
            ("gpt-oss:20b", "gpt-oss:20b@mxfp4"),
        ] {
            assert_eq!(find(text).unwrap().to_string(), name);
        }
    }

    #[test]
    fn other_names_are_errors() {
        for (text, message) in [
            ("", "is empty"),
            ("qwen3", "which size? There is "),
            ("qwen3:0.6b@q2", "only bf16, fp8, q4_k_m"),
            ("gemma4:e", "Similar ones are: "),
            ("llama-2", "in the list"),
            // Pages and folders are not names, but their end can say what was meant.
            ("Qwen/Qwen3-0.6B", "It is called `qwen3:0.6b`"),
            ("models/gemma-4-E2B-it", "It is called `gemma4:e2b`"),
            ("https://huggingface.co/maker/model", "in the list"),
            ("./model", "in the list"),
        ] {
            let error = find(text).unwrap_err().to_string();
            assert!(error.contains(message), "{text}: {error}");
        }
    }

    /// Puts files into the cache.
    fn put(cache: &TempDir, page: &str, files: &[&str]) {
        let (repo, commit) = page
            .trim_start_matches("https://huggingface.co/")
            .split_once("/tree/")
            .unwrap();
        let folder = format!("models--{}/snapshots/{commit}", repo.replace('/', "--"));
        let folder = cache.path().join(folder);
        fs::create_dir_all(&folder).unwrap();
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/qwen3");
        for file in files {
            if file.ends_with(".gguf") {
                fs::write(folder.join(file), "GGUF").unwrap();
            } else {
                fs::copy(data.join(file), folder.join(file)).unwrap();
            }
        }
    }

    #[test]
    fn takes_only_what_is_on_this_computer() {
        let cache = tempfile::tempdir().unwrap();
        let options = hf::options().cache(cache.path()).offline(true);
        let here = |name: &str| find(name).unwrap().here_in(std::slice::from_ref(&options));
        let entry = |name: &str| find(name).unwrap();
        let error = here("qwen3:0.6b").unwrap_err();
        assert!(matches!(&error, Error::NotHere(name) if name == "qwen3:0.6b@bf16"));

        // The small version needs the settings of the original, and is enough on its own.
        let small = entry("qwen3:0.6b@q4_k_m");
        let (page, file) = small.version.file().unwrap();
        put(&cache, &page, &[file]);
        assert!(here("qwen3:0.6b@q4_k_m").is_err());
        put(&cache, small.settings(), &["config.json"]);
        assert_eq!(here("qwen3:0.6b").unwrap().to_string(), small.to_string());
        let files = small.files(&options).unwrap();
        assert!(files.weights.unwrap().ends_with(file));
        assert!(files.folder.join("config.json").exists());
        assert!(here("qwen3:0.6b@bf16").is_err());

        put(
            &cache,
            small.settings(),
            &["config.json", "model.safetensors"],
        );
        assert_eq!(here("qwen3:0.6b").unwrap().to_string(), "qwen3:0.6b@bf16");
        let files = entry("qwen3:0.6b").files(&options).unwrap();
        assert!(files.weights.is_none());
        assert!(files.folder.join("model.safetensors").exists());

        // Two smaller versions of a large model: which one?
        for name in ["qwen3:32b@bf16", "qwen3:32b@q4_k_m"] {
            let entry = entry(name);
            match entry.version.file() {
                Some((page, file)) => put(&cache, &page, &[file]),
                None => put(
                    &cache,
                    entry.settings(),
                    &["config.json", "model.safetensors"],
                ),
            }
        }
        let error = here("qwen3:32b").unwrap_err().to_string();
        assert!(error.starts_with("which version? You have "), "{error}");
    }

    #[test]
    fn deletes_only_its_own_files() {
        let cache = tempfile::tempdir().unwrap();
        let options = hf::options().cache(cache.path()).offline(true);
        let entry = |version: &str| find(&format!("qwen3.5:4b@{version}")).unwrap();
        let [original, large, small] = ["bf16", "q8_0", "q4_k_m"].map(entry);
        let weights = ["config.json", "model.safetensors"];
        put(&cache, original.settings(), &weights);
        let pictures = small.version.pictures.as_deref().unwrap();
        for entry in [large, small] {
            let (page, file) = entry.version.file().unwrap();
            put(&cache, &page, &[file, pictures]);
        }
        let here = || [original, large, small].map(|entry| entry.is_in(&options));
        assert_eq!(here(), [true; 3]);
        assert_eq!(small.bytes_in(&options), 8);
        // The second file for pictures stays, and so do the settings.
        assert_eq!(small.remove_in(&options).unwrap(), 4);
        assert_eq!(here(), [true, true, false]);
        assert!(original.bytes_in(&options) > 0);
        original.remove_in(&options).unwrap();
        assert_eq!(here(), [false, true, false]);
        assert_eq!(original.bytes_in(&options), 0);
        assert!(large.remove_in(&options).unwrap() > 8);
        assert_eq!(fs::read_dir(cache.path()).unwrap().count(), 0);
        assert_eq!(large.remove_in(&options).unwrap(), 0);
    }
}
