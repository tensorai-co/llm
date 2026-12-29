//! Opens models by their name. They are in a cache made for the test, and the
//! network is off.
#![cfg(feature = "hf")]

use std::{fs, path::Path};

use llm::{Decoder, Error, MODELS, hf};
use nn::Device;
use tempfile::TempDir;

/// Puts a tiny model into the cache under another name.
fn add(cache: &TempDir, name: &str, version: &str, files: &[&str]) {
    let folder = format!("models--{}", name.replace('/', "--"));
    let model = cache.path().join(folder);
    let snapshot = model.join("snapshots").join(version);
    fs::create_dir_all(&snapshot).unwrap();
    fs::create_dir_all(model.join("refs")).unwrap();
    fs::write(model.join("refs/main"), version).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/qwen3");
    for file in files {
        fs::copy(data.join(file), snapshot.join(file)).unwrap();
    }
}

fn open(cache: &TempDir, name: &str) -> llm::Result<Decoder> {
    let settings = hf::options().cache(cache.path()).offline(true);
    let options = Decoder::options().device(&Device::cpu());
    options.hf(settings).from_hf(name)
}

const ALL: &[&str] = &["config.json", "model.safetensors"];
const VERSION: &str = "0123456789abcdef0123456789abcdef01234567";

#[test]
fn the_list_has_exact_versions() {
    for address in MODELS.iter().flat_map(|model| model.compared) {
        let name: hf::Name = address.parse().unwrap();
        assert!(name.is_exact(), "{address}");
    }
}

#[test]
fn takes_the_compared_version() {
    let cache = tempfile::tempdir().unwrap();
    add(&cache, "Qwen/Qwen3-0.6B", VERSION, ALL);
    // This is `main`, but not the version in the list.
    let error = open(&cache, "Qwen/Qwen3-0.6B").err().unwrap();
    let compared = "c1899de289a04d12100db370d81485cdf75e47ca";
    assert!(matches!(&error, Error::Hf(error) if error.to_string().contains(compared)));
    open(&cache, "Qwen/Qwen3-0.6B@main").unwrap();

    add(&cache, "Qwen/Qwen3-0.6B", compared, ALL);
    open(&cache, "Qwen/Qwen3-0.6B").unwrap();
}

#[test]
fn other_models_open_too() {
    let cache = tempfile::tempdir().unwrap();
    add(&cache, "Qwen/Qwen3-1.7B", VERSION, ALL);
    open(&cache, "Qwen/Qwen3-1.7B").unwrap();
    assert!(matches!(open(&cache, "Qwen"), Err(Error::Hf(_))));
}

#[test]
fn unknown_models_stop_before_the_weights() {
    let cache = tempfile::tempdir().unwrap();
    add(&cache, "maker/model", VERSION, &["config.json"]);
    // The weights are missing. For a known type, that is the problem.
    assert!(matches!(open(&cache, "maker/model"), Err(Error::Hf(_))));
    let snapshot = format!("models--maker--model/snapshots/{VERSION}");
    let config = cache.path().join(snapshot).join("config.json");
    fs::write(config, r#"{"model_type": "unknown"}"#).unwrap();
    let error = open(&cache, "maker/model").err().unwrap().to_string();
    assert!(error.contains("`unknown`"), "{error}");
}
