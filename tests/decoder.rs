//! Compares tiny models with random weights to Transformers. `reference.py`
//! wrote the files.

use std::{fs, path::Path};

use llm::{Decoder, Error, MODELS};
use nn::{DType, Device, Pages, Sequence, Tensor};
use safetensors::{Dtype, SafeTensors, SafeTensorsFile, TensorView, Writer};
use serde_json::{Value, json};
use tempfile::TempDir;

const PAGE: usize = 4;

fn folder(model: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(model)
}

/// A GPU, if there is one, and the CPU.
fn devices() -> Vec<Device> {
    let mut devices = vec![Device::cpu()];
    if cfg!(feature = "cuda") && Device::best().kind() != devices[0].kind() {
        devices.push(Device::best());
    } else {
        assert!(
            std::env::var_os("LLM_REQUIRE_GPU").is_none(),
            "there is no GPU"
        );
    }
    devices
}

fn open(model: &str, dtype: DType, device: &Device) -> Decoder {
    let options = Decoder::options().dtype(dtype).device(device);
    options.open(folder(model)).unwrap()
}

struct Expected {
    tokens: Vec<i32>,
    scores: Vec<f32>,
}

impl Expected {
    fn read(model: &str) -> Self {
        let bytes = fs::read(folder(model).join("expected.data")).unwrap();
        let file = SafeTensors::from_bytes(&bytes).unwrap();
        Self {
            tokens: file
                .tensor("tokens")
                .unwrap()
                .values()
                .unwrap()
                .into_owned(),
            scores: file
                .tensor("scores")
                .unwrap()
                .values()
                .unwrap()
                .into_owned(),
        }
    }

    /// Checks the scores after the tokens at `positions`.
    fn check(&self, scores: &Tensor, positions: impl IntoIterator<Item = usize>, limit: f32) {
        let vocabulary = scores.shape()[1];
        let scores = scores.cast(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let positions: Vec<_> = positions.into_iter().collect();
        assert_eq!(scores.len(), positions.len() * vocabulary);
        for (row, position) in scores.chunks(vocabulary).zip(positions) {
            let expected = &self.scores[position * vocabulary..][..vocabulary];
            for (got, expected) in row.iter().zip(expected) {
                let error = (got - expected).abs();
                assert!(
                    error < limit,
                    "position {position}: {got} instead of {expected}"
                );
            }
        }
    }
}

fn run(decoder: &Decoder, cache: &llm::Cache, tokens: &[i32], sequences: &[Sequence]) -> Tensor {
    let device = decoder.device();
    let pages = Pages::new(PAGE, sequences, device).unwrap();
    let tokens = Tensor::from_slice(tokens, [tokens.len()], device).unwrap();
    let rows = decoder.forward(&tokens, &pages, cache).unwrap();
    decoder.scores(&rows).unwrap()
}

fn sequence(pages: &[usize], cached: usize, new: usize) -> Sequence {
    let pages = pages.to_vec();
    Sequence { pages, cached, new }
}

const LIMIT: f32 = 2e-3;

#[test]
fn gives_the_same_scores_as_transformers() {
    for model in MODELS.iter().map(|model| model.model_type) {
        let expected = Expected::read(model);
        let all = expected.tokens.len();
        let pages: Vec<_> = (0..all.div_ceil(PAGE)).collect();
        for device in devices() {
            for (dtype, limit) in [(DType::F32, LIMIT), (DType::BF16, 0.6)] {
                let decoder = open(model, dtype, &device);
                let cache = decoder.cache(pages.len() * PAGE).unwrap();
                let scores = run(
                    &decoder,
                    &cache,
                    &expected.tokens,
                    &[sequence(&pages, 0, all)],
                );
                expected.check(&scores, 0..all, limit);
            }
        }
    }
}

#[test]
fn a_split_prompt_gives_the_same_scores() {
    for model in MODELS.iter().map(|model| model.model_type) {
        let expected = Expected::read(model);
        let all = expected.tokens.len();
        let pages: Vec<_> = (0..all.div_ceil(PAGE)).rev().collect();
        for device in devices() {
            let decoder = open(model, DType::F32, &device);
            let cache = decoder.cache(pages.len() * PAGE).unwrap();
            let mut start = 0;
            for new in [17, 1, 1, 6, 1, all - 26] {
                let end = start + new;
                let step = [sequence(&pages, start, new)];
                let scores = run(&decoder, &cache, &expected.tokens[start..end], &step);
                expected.check(&scores, start..end, LIMIT);
                start = end;
            }
        }
    }
}

#[test]
fn sequences_do_not_disturb_each_other() {
    for model in MODELS.iter().map(|model| model.model_type) {
        let expected = Expected::read(model);
        let tokens = &expected.tokens;
        for device in devices() {
            let decoder = open(model, DType::F32, &device);
            let cache = decoder.cache(16 * PAGE).unwrap();
            // Pages 7 and 2 belong to the first two sequences. The third is on
            // its own.
            let (a, b, c) = ([7, 2, 11, 0, 9], [7, 2, 5, 14], [3, 1, 8]);
            let first = [sequence(&a, 0, 10), sequence(&c, 0, 3)];
            let scores = run(
                &decoder,
                &cache,
                &[&tokens[..10], &tokens[..3]].concat(),
                &first,
            );
            expected.check(&scores, (0..10).chain(0..3), LIMIT);

            let second = [sequence(&a, 10, 1), sequence(&b, 8, 6), sequence(&c, 3, 9)];
            let new = [&tokens[10..11], &tokens[8..14], &tokens[3..12]].concat();
            let scores = run(&decoder, &cache, &new, &second);
            expected.check(&scores, (10..11).chain(8..14).chain(3..12), LIMIT);
        }
    }
}

#[test]
fn describes_the_model() {
    let decoder = open("qwen3", DType::F32, &Device::cpu());
    assert_eq!(decoder.vocabulary(), 64);
    assert_eq!(decoder.context(), 128);
    assert_eq!(decoder.cache(12).unwrap().positions(), 12);
}

#[test]
fn the_documentation_names_every_model() {
    let results = include_str!("../docs/MODELS.md");
    let readme = include_str!("../README.md");
    for model in MODELS {
        assert!(!model.compared.is_empty(), "{}", model.model_type);
        assert!(readme.contains(&format!("`{}`", model.model_type)));
        for url in model.compared {
            assert!(results.contains(&format!("]({url})")), "{url}");
        }
    }
}

/// A copy of a tiny model with some changes.
struct Copy {
    folder: TempDir,
    config: Value,
    /// Name, type, shape and bytes
    weights: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
}

impl Copy {
    fn new(model: &str) -> Self {
        let from = folder(model);
        let config = serde_json::from_slice(&fs::read(from.join("config.json")).unwrap()).unwrap();
        let file = SafeTensorsFile::open(from.join("model.safetensors")).unwrap();
        let weights = file.header().tensors().map(|(name, info)| {
            (
                name.to_owned(),
                info.dtype,
                info.shape.clone(),
                file.read(name).unwrap(),
            )
        });
        Self {
            folder: TempDir::new().unwrap(),
            config,
            weights: weights.collect(),
        }
    }

    fn set(mut self, name: &str, value: Value) -> Self {
        self.config[name] = value;
        self
    }

    fn remove(mut self, name: &str) -> Self {
        self.config.as_object_mut().unwrap().remove(name);
        self
    }

    fn open(&self) -> llm::Result<Decoder> {
        let folder = self.folder.path();
        fs::write(folder.join("config.json"), self.config.to_string()).unwrap();
        let mut writer = Writer::new();
        for (name, dtype, shape, bytes) in &self.weights {
            let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
            writer.tensor(name, view).unwrap();
        }
        writer.save(folder.join("model.safetensors")).unwrap();
        let options = Decoder::options().dtype(DType::F32).device(&Device::cpu());
        options.open(folder)
    }

    fn error(&self) -> String {
        match self.open() {
            Ok(_) => panic!("this should not open"),
            Err(error @ (Error::Config(_) | Error::Weight(_))) => error.to_string(),
            Err(error) => panic!("another kind of error: {error:?}"),
        }
    }
}

#[test]
fn rejects_settings_it_does_not_know() {
    let copy = || Copy::new("qwen3");
    copy().open().unwrap();
    let error = copy().set("model_type", json!("qwen9")).error();
    assert!(
        error.contains("`qwen9`") && error.contains("qwen3"),
        "{error}"
    );
    let error = copy().set("new_trick", json!(true)).error();
    assert!(error.contains("`new_trick`"), "{error}");
    let error = copy().set("hidden_act", json!("gelu")).error();
    assert!(error.contains("`hidden_act` is \"gelu\""), "{error}");
    let error = copy().set("vocab_size", json!("many")).error();
    assert!(error.contains("`vocab_size` cannot be \"many\""), "{error}");
    let error = copy().set("num_attention_heads", json!(0)).error();
    assert!(
        error.contains("`num_attention_heads` cannot be 0"),
        "{error}"
    );
    let error = copy().remove("hidden_size").error();
    assert!(error.contains("`hidden_size` is missing"), "{error}");
    let rope = json!({"rope_type": "new", "rope_theta": 10000.0, "factor": 4.0});
    let error = copy().set("rope_parameters", rope).error();
    assert!(error.contains("`rope_type` is \"new\""), "{error}");
    let rope = json!({"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0});
    let error = copy().set("rope_parameters", rope).error();
    assert!(
        error.contains("`original_max_position_embeddings` is missing"),
        "{error}"
    );
    let rope = json!({"rope_type": "default", "rope_theta": 10000.0, "factor": null});
    copy().set("rope_parameters", rope).open().unwrap();
    let layers = json!(["full_attention", "sliding_attention"]);
    let error = copy().set("layer_types", layers).error();
    assert!(error.contains("`sliding_attention`"), "{error}");
}

#[test]
fn rejects_weights_that_do_not_fit() {
    let mut copy = Copy::new("qwen3");
    let (name, _, shape, _) = &mut copy.weights[0];
    let name = name.clone();
    shape.insert(0, 1);
    let error = copy.error();
    assert!(
        error.contains(&name) && error.contains("has the shape"),
        "{error}"
    );

    let mut copy = Copy::new("qwen3");
    copy.weights.remove(0);
    let error = copy.error();
    assert!(
        error.contains(&name) && error.contains("missing"),
        "{error}"
    );

    let mut copy = Copy::new("qwen3");
    copy.weights
        .push(("extra".into(), Dtype::F32, vec![1], vec![0; 4]));
    let error = copy.error();
    assert!(
        error.contains("1 of the weights, such as `extra`"),
        "{error}"
    );

    let mut copy = Copy::new("qwen3");
    copy.weights[0].1 = Dtype::I32;
    let error = copy.error();
    assert!(error.contains(&name) && error.contains("I32"), "{error}");
}

#[test]
fn the_embedding_can_also_be_the_head() {
    let mut copy = Copy::new("qwen3").set("tie_word_embeddings", json!(true));
    let head = copy
        .weights
        .iter()
        .position(|weight| weight.0 == "lm_head.weight");
    let head = copy.weights.remove(head.unwrap());
    let tied = copy.open().unwrap();
    let table = |name: &str| {
        copy.weights
            .iter()
            .position(|weight| weight.0 == name)
            .unwrap()
    };
    let embedding = copy.weights[table("model.embed_tokens.weight")].3.clone();

    // The same model with two copies has to give the same scores.
    let mut untied = Copy::new("qwen3");
    untied.weights.retain(|weight| weight.0 != "lm_head.weight");
    untied.weights.push((head.0, head.1, head.2, embedding));
    let untied = untied.open().unwrap();
    let scores = |decoder: &Decoder| {
        let cache = decoder.cache(PAGE).unwrap();
        let scores = run(decoder, &cache, &[5, 9, 2], &[sequence(&[0], 0, 3)]);
        scores.to_vec::<f32>().unwrap()
    };
    assert_eq!(scores(&tied), scores(&untied));
}

#[test]
fn rejects_wrong_input() {
    let decoder = open("qwen3", DType::F32, &Device::cpu());
    let cache = decoder.cache(8).unwrap();
    let pages = Pages::new(PAGE, &[sequence(&[0], 0, 3)], decoder.device()).unwrap();
    let tokens = Tensor::from_slice(&[1, 2], [2], decoder.device()).unwrap();
    let error = decoder.forward(&tokens, &pages, &cache).unwrap_err();
    assert!(matches!(error, Error::Input(_)), "{error:?}");
    let options = Decoder::options().dtype(DType::I32);
    assert!(matches!(
        options.open(folder("qwen3")),
        Err(Error::Input(_))
    ));
}
