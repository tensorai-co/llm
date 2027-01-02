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
    options.open_files(folder(model), None).unwrap()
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
        ..Default::default()
    }
}

const LIMIT: f32 = 2e-3;

/// Two devices of the same kind: GPUs, if there are two, and otherwise the processor twice
fn pair() -> [Device; 2] {
    let parse = |name: &str| name.parse().unwrap();
    if Device::cuda_count() > 1 {
        return ["cuda:0", "cuda:1"].map(parse);
    }
    ["cpu", "cpu:1"].map(parse)
}

/// The layers of every kind of model work on two devices as they do on one.
#[test]
fn several_devices_give_the_same_scores() {
    let devices = pair();
    // A GPU joins an addition with the norm after it, which rounds only once. Between two GPUs,
    // the addition comes first.
    let limit = if Device::cuda_count() > 1 { 1e-4 } else { 0.0 };
    let mut alone = Vec::new();
    for model in MODELS.iter().map(|model| model.model_type) {
        let tokens = Expected::read(model).tokens;
        let all = tokens.len();
        let pages: Vec<_> = (0..all.div_ceil(PAGE)).collect();
        // First some tokens together, and then the others one by one
        let first = all / 2;
        let steps = std::iter::once((0, first)).chain((first..all).map(|at| (at, 1)));
        let steps: Vec<_> = steps.collect();
        let scores = |decoder: &Decoder| -> Vec<Vec<f32>> {
            let cache = decoder.cache(pages.len() * PAGE, 1).unwrap();
            let step = |&(at, new): &(usize, usize)| {
                let sequences = [sequence(&pages, at, new)];
                let scores = run(decoder, &cache, &tokens[at..at + new], &sequences);
                scores.cast(DType::F32).unwrap().to_vec().unwrap()
            };
            steps.iter().map(step).collect()
        };
        let one = open(model, DType::F32, &devices[0]);
        let options = Decoder::options().dtype(DType::F32).devices(&devices);
        let both = options.open_files(folder(model), None);
        let both = both.unwrap_or_else(|error| panic!("{model}: {error}"));
        assert_eq!(both.device(), &devices[0]);
        if both.devices().len() == 1 {
            alone.push(model);
        }
        let (one, both) = (scores(&one).concat(), scores(&both).concat());
        let differences = one.iter().zip(&both).map(|(a, b)| (a - b).abs());
        let most = differences.fold(0.0, f32::max);
        assert!(one.len() == both.len() && most <= limit, "{model}: {most}");
    }
    // These open all layers as one, and stay on the main device.
    let expected = ["dory", "dory2", "hrm_text", "inkling2_loop", "sage_ncp"];
    assert_eq!(alone, expected);
}

#[test]
fn devices_have_to_be_different() {
    let cpu = Device::cpu();
    let open = |devices: &[Device]| {
        let options = Decoder::options().devices(devices);
        options.open_files(folder("qwen3"), None)
    };
    assert!(matches!(open(&[]), Err(Error::Input(_))));
    assert!(matches!(open(&[cpu.clone(), cpu]), Err(Error::Input(_))));
}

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
                // States carry each rounding on, and experts change with it. So do the tokens
                // that the index of Bienenelfe 1.1 finds: Transformers is off by 0.58 in BF16.
                let limit = if cache.sequences().is_some() || model == "kolibri1_1" {
                    1.0
                } else {
                    0.2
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
fn a_prompt_can_see_itself_in_both_directions() {
    const PROMPT: usize = 24;
    let model = "hrm_text";
    let bytes = fs::read(folder(model).join("expected.data")).unwrap();
    let file = SafeTensors::from_bytes(&bytes).unwrap();
    let scores = file.tensor("ahead").unwrap().values().unwrap().into_owned();
    let expected = Expected {
        scores,
        ..Expected::read(model)
    };
    for device in devices() {
        let decoder = open(model, DType::F32, &device);
        assert!(decoder.reads_ahead());
        let cache = decoder.cache(64, 1).unwrap();
        let run = |cached: usize, new: usize| {
            let pages = Pages::new(64, &[sequence(&[0], cached, new)], &device).unwrap();
            let tokens = &expected.tokens[cached..cached + new];
            let tokens = Tensor::from_slice(tokens, [new], &device).unwrap();
            let rows = decoder.forward_ahead(&tokens, &pages, &cache).unwrap();
            let scores = decoder.scores(&rows).unwrap();
            expected.check(&scores, cached..cached + new, 2e-3);
        };
        run(0, PROMPT);
        for at in PROMPT..expected.tokens.len() {
            run(at, 1);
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
fn the_readme_names_every_model() {
    let readme = include_str!("../README.md");
    for model in MODELS {
        let name = format!("`{}`", model.model_type);
        assert!(readme.contains(&name), "{name}");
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
        options.open_files(folder, None)
    }

    /// Fails if the scores are not the ones of this model.
    fn check(&self, model: &str) {
        let expected = Expected::read(model);
        let decoder = self.open().unwrap();
        let all = expected.tokens.len();
        let pages: Vec<_> = (0..all.div_ceil(PAGE)).collect();
        let cache = decoder.cache(pages.len() * PAGE, 1).unwrap();
        let step = [sequence(&pages, 0, all)];
        let scores = run(&decoder, &cache, &expected.tokens, &step);
        expected.check(&scores, 0..all, LIMIT);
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

/// Microsoft's own files have some of these settings in other places than Transformers.
#[test]
fn reads_the_settings_of_phi_in_both_forms() {
    let new = Copy::new("phi3");
    let mut rope = new.config["rope_parameters"].clone();
    let mut old = Copy::new("phi3").remove("rope_parameters");
    for name in ["rope_theta", "partial_rotary_factor"] {
        old = old.set(name, rope[name].take());
    }
    let factors = json!({
        "type": "longrope", "long_factor": rope["long_factor"], "short_factor": rope["short_factor"],
    });
    old.set("rope_scaling", factors).check("phi3");
}

/// LG's own files have other names for some settings.
#[test]
fn reads_the_settings_of_exaone_in_both_forms() {
    let mut copy = Copy::new("exaone");
    for (old, new) in [
        ("activation_function", "hidden_act"),
        ("layer_norm_epsilon", "rms_norm_eps"),
        ("num_layers", "num_hidden_layers"),
    ] {
        let value = copy.config[new].take();
        copy = copy.set(old, value).remove(new);
    }
    copy.check("exaone");
}

#[test]
fn reads_the_first_version_of_ling() {
    Copy::new("bailing_moe_1").check("bailing_moe_1");
}

#[test]
fn values_of_attention_can_come_from_experts() {
    Copy::new("k2_horizon_experts").check("k2_horizon_experts");
}

#[test]
fn only_larger_jamba_models_have_experts() {
    Copy::new("jamba_experts").check("jamba_experts");
}

#[test]
fn reads_weights_of_only_three_values_in_other_models() {
    Copy::new("llama-signs").check("llama-signs");
}

#[test]
fn reads_fp8_files_where_a_part_of_a_layer_is_plain() {
    Copy::new("bailing_hybrid-fp8").check("bailing_hybrid-fp8");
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
fn finds_the_text_part_by_its_own_names() {
    let mut copy = Copy::new("apertus1p5");
    for (name, ..) in &mut copy.weights {
        if let Some(rest) = name.strip_prefix("model.") {
            *name = format!("model.language_model.{rest}");
        }
    }
    copy.check("apertus1p5");
}

#[test]
fn parts_that_are_turned_off_are_no_problem() {
    let copy = |on: bool| Copy::new("nanbeige").set("enable_mhc", json!(on));
    copy(false)
        .set("mhc_sinkhorn_iterations", json!(20))
        .set("insert_ngram_layer_idx", json!([]))
        .check("nanbeige");
    let error = copy(true).error();
    assert!(error.contains("`enable_mhc`"), "{error}");
}

#[test]
fn settings_for_kinds_of_layers_come_first() {
    let mut copy = Copy::new("spark2_5");
    let positions = &mut copy.config["rope_parameters"];
    assert!(positions["full_attention"].is_object());
    positions["rope_theta"] = json!(123.0);
    positions["rope_type"] = json!("default");
    copy.check("spark2_5");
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
        options.open_files(folder("qwen3"), None),
        Err(Error::Input(_))
    ));
}

/// Writes the weights of a tiny model as a GGUF file, with 8 bits where the rows are long
/// enough.
fn write_gguf(model: &str, arch: &str, path: &Path) {
    let copy = Copy::new(model);
    let number = |name: &str| copy.config[name].as_u64().unwrap() as usize;
    let mut tensors = Vec::new();
    let mut writer = gguf::Writer::new();
    writer.metadata("general.architecture", arch);
    writer.metadata(
        format!("{arch}.block_count"),
        number("num_hidden_layers") as u32,
    );
    for (name, _, shape, bytes) in &copy.weights {
        let mut file_name = name.replace("model.layers.", "blk.");
        for (ours, theirs) in [
            ("model.embed_tokens", "token_embd"),
            ("model.norm", "output_norm"),
            ("lm_head", "output"),
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_output"),
            ("self_attn.q_norm", "attn_q_norm"),
            ("self_attn.k_norm", "attn_k_norm"),
            ("post_attention_layernorm", "ffn_norm"),
            ("input_layernorm", "attn_norm"),
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
        ] {
            file_name = file_name.replace(ours, theirs);
        }
        let columns = shape[shape.len() - 1];
        let mut rows: Vec<_> = bytes.chunks(columns * 4).collect();
        // These files have the two halves of each head of queries and keys in turns.
        let heads = match name {
            _ if arch != "llama" => None,
            name if name.contains("q_proj") => Some("num_attention_heads"),
            name if name.contains("k_proj") => Some("num_key_value_heads"),
            _ => None,
        };
        if let Some(heads) = heads {
            let size = rows.len() / number(heads);
            let from = |row: usize| {
                let (head, at) = (row / size, row % size);
                head * size + at % 2 * (size / 2) + at / 2
            };
            rows = (0..rows.len()).map(|row| rows[from(row)]).collect();
        }
        let mut data = rows.concat();
        let mut dtype = gguf::Dtype::F32;
        if shape.len() == 2 && columns.is_multiple_of(32) {
            dtype = gguf::Dtype::Q8_0;
            data = data.chunks(32 * 4).flat_map(eight_bits).collect();
        }
        let shape: Vec<_> = shape.iter().rev().map(|&size| size as u64).collect();
        tensors.push((file_name, dtype, shape, data));
    }
    for (name, dtype, shape, data) in &tensors {
        let tensor = gguf::TensorView::new(*dtype, shape.clone(), data).unwrap();
        writer.tensor(name, tensor).unwrap();
    }
    writer.save(path).unwrap();
}

/// 32 numbers as a block of `Q8_0`: a scale and one byte for each.
fn eight_bits(bytes: &[u8]) -> Vec<u8> {
    let values = bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
    let largest = values
        .clone()
        .fold(0.0, |most: f32, value| most.max(value.abs()));
    let scale = half::f16::from_f32(largest / 127.0);
    let codes = values.map(|value| (value / scale.to_f32()).round() as i8 as u8);
    scale.to_le_bytes().into_iter().chain(codes).collect()
}

#[test]
fn a_gguf_file_gives_the_same_scores() {
    let files = TempDir::new().unwrap();
    for (model, arch) in [("llama", "llama"), ("qwen3", "qwen3")] {
        let path = files.path().join(format!("{model}.gguf"));
        write_gguf(model, arch, &path);
        let expected = Expected::read(model);
        let all = expected.tokens.len();
        let pages: Vec<_> = (0..all.div_ceil(PAGE)).collect();
        for device in devices() {
            let options = Decoder::options().dtype(DType::F32).device(&device);
            let decoder = options.open_files(folder(model), Some(&path)).unwrap();
            let cache = decoder.cache(pages.len() * PAGE, 1).unwrap();
            let step = [sequence(&pages, 0, all)];
            let difference = expected.difference(&run(&decoder, &cache, &expected.tokens, &step));
            println!("{model}: {difference}");
            assert!(difference < 0.1, "{model}: {difference}");
        }
    }

    // A file for another kind of model
    let options = Decoder::options().device(&Device::cpu());
    let error = options.open_files(folder("qwen3"), Some(&files.path().join("llama.gguf")));
    let error = error.unwrap_err().to_string();
    assert!(
        error.contains("`llama`") && error.contains("`qwen3`"),
        "{error}"
    );
}
