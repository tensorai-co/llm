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
    model: String,
    tokens: Vec<i32>,
    scores: Vec<f32>,
}

impl Expected {
    fn read(model: &str) -> Self {
        let bytes = fs::read(folder(model).join("expected.data")).unwrap();
        let file = SafeTensors::from_bytes(&bytes).unwrap();
        Self {
            model: model.to_owned(),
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

    /// The usual difference of all scores. Rounded numbers change a few of them a lot
    /// in models with random weights, also in Transformers.
    fn difference(&self, scores: &Tensor) -> f32 {
        let scores = scores.cast(DType::F32).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(scores.len(), self.scores.len());
        let pairs = scores.iter().zip(&self.scores);
        let squares: f32 = pairs.map(|(a, b)| (a - b).powi(2)).sum();
        (squares / scores.len() as f32).sqrt()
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
                    "{}, position {position}: {got} instead of {expected} (limit {limit})",
                    self.model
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
    Sequence {
        pages: pages.to_vec(),
        cached,
        new,
        state: 0,
    }
}

const LIMIT: f32 = 2e-3;

#[test]
fn gives_the_same_scores_as_transformers() {
    for model in MODELS.iter().map(|model| model.model_type) {
        let expected = Expected::read(model);
        let all = expected.tokens.len();
        let pages: Vec<_> = (0..all.div_ceil(PAGE)).collect();
        for device in devices() {
            for dtype in [DType::F32, DType::BF16] {
                let decoder = open(model, dtype, &device);
                let cache = decoder.cache(pages.len() * PAGE, 1).unwrap();
                let scores = run(
                    &decoder,
                    &cache,
                    &expected.tokens,
                    &[sequence(&pages, 0, all)],
                );
                if dtype == DType::F32 {
                    expected.check(&scores, 0..all, LIMIT);
                }
                let difference = expected.difference(&scores);
                println!("{model} in {dtype}: {difference}");
                // States carry each rounding on, and experts change with it.
                let limit = if cache.sequences().is_some() {
                    1.0
                } else {
                    0.1
                };
                assert!(difference < limit, "{model} in {dtype}: {difference}");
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
            let cache = decoder.cache(pages.len() * PAGE, 1).unwrap();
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
            let cache = decoder.cache(16 * PAGE, 3).unwrap();
            let with_state = |state, pages: &[usize], cached, new| Sequence {
                state,
                ..sequence(pages, cached, new)
            };
            let (a, c) = ([7, 2, 11, 0, 9], [3, 1, 8]);
            // Pages 7 and 2 belong to the first two sequences, unless the model also
            // keeps a state, which cannot be shared. The third is on its own.
            let has_states = cache.sequences().is_some();
            let b = if has_states {
                [12, 6, 5, 14]
            } else {
                [7, 2, 5, 14]
            };
            let first = [with_state(2, &a, 0, 10), with_state(0, &c, 0, 3)];
            let new = [&tokens[..10], &tokens[..3]].concat();
            let scores = run(&decoder, &cache, &new, &first);
            expected.check(&scores, (0..10).chain(0..3), LIMIT);
            if has_states {
                let scores = run(&decoder, &cache, &tokens[..8], &[with_state(1, &b, 0, 8)]);
                expected.check(&scores, 0..8, LIMIT);
            }

            let second = [
                with_state(2, &a, 10, 1),
                with_state(1, &b, 8, 6),
                with_state(0, &c, 3, 9),
            ];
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
    let cache = decoder.cache(12, 2).unwrap();
    assert_eq!((cache.positions(), cache.sequences()), (12, None));
    let decoder = open("qwen3_5", DType::F32, &Device::cpu());
    let cache = decoder.cache(12, 2).unwrap();
    assert_eq!((cache.positions(), cache.sequences()), (12, Some(2)));
}

#[test]
fn the_documentation_names_every_model() {
    let results = include_str!("../docs/MODELS.md");
    let readme = include_str!("../README.md");
    for model in MODELS {
        let name = format!("`{}`", model.model_type);
        assert!(readme.contains(&name) && results.contains(&name), "{name}");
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
fn checks_the_text_part_of_a_larger_model() {
    let copy = |name: &str, value: Value| {
        let mut copy = Copy::new("qwen3_5");
        copy.config["text_config"][name] = value;
        copy
    };
    // Its text part also works alone.
    let mut text = Copy::new("qwen3_5");
    text.config = text.config["text_config"].take();
    text.open().unwrap();
    // Parts for pictures and for guessing tokens may be missing.
    text.weights
        .retain(|weight| weight.0.starts_with("model.language") || weight.0 == "lm_head.weight");
    text.open().unwrap();

    let error = copy("new_trick", json!(1)).error();
    assert!(error.contains("`new_trick`"), "{error}");
    let error = Copy::new("qwen3_5").set("new_trick", json!(1)).error();
    assert!(error.contains("`new_trick`"), "{error}");
    let error = copy("output_gate_type", json!("sigmoid")).error();
    assert!(error.contains("`output_gate_type`"), "{error}");
    let error = copy("linear_num_key_heads", json!(3)).error();
    assert!(error.contains("`linear_num_key_heads`"), "{error}");
    let error = copy("partial_rotary_factor", json!(9.0)).open();
    assert!(error.is_ok(), "the one in `rope_parameters` comes first");
}

#[test]
fn blocks_of_fp8_cannot_be_torn_apart() {
    let mut copy = Copy::new("qwen3_next");
    let settings = &mut copy.config["quantization_config"]["weight_block_size"];
    *settings = json!([24, 16]);
    let error = copy.error();
    assert!(error.contains("`weight_block_size`"), "{error}");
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
        let cache = decoder.cache(PAGE, 1).unwrap();
        let scores = run(decoder, &cache, &[5, 9, 2], &[sequence(&[0], 0, 3)]);
        scores.to_vec::<f32>().unwrap()
    };
    assert_eq!(scores(&tied), scores(&untied));
}

#[test]
fn rejects_wrong_input() {
    let decoder = open("qwen3", DType::F32, &Device::cpu());
    let cache = decoder.cache(8, 1).unwrap();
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
