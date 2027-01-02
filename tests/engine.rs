//! Many requests at once have to give the same tokens as one alone.

use std::{path::Path, thread};

use llm::{Decoder, Engine, Error, Finish, Generation, Request};
use nn::{DType, Device, Pages, Sequence, Tensor, argmax, embedding};

const MODELS: [&str; 14] = [
    "dory2",
    "gigachat4",
    "gpt_oss",
    "hrm_text",
    "inkling2_loop",
    "llama",
    "nemotron_flash",
    "olala",
    "phi4flash",
    "qwen3",
    "qwen3_5",
    "qwen3_moe",
    "raon1_nano",
    "sage_ncp",
];

/// A GPU, if there is one, and the CPU.
fn devices() -> Vec<Device> {
    let mut devices = vec![Device::cpu()];
    if Device::best() != devices[0] {
        devices.push(Device::best());
    } else {
        let is_required = std::env::var_os("LLM_REQUIRE_GPU").is_some();
        assert!(!is_required, "there is no GPU");
    }
    devices
}

fn open(model: &str, device: &Device) -> Decoder {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let options = Decoder::options().dtype(DType::F32).device(device);
    options.open_files(data.join(model), None).unwrap()
}

/// The most likely tokens after a prompt, one step at a time.
fn alone(decoder: &Decoder, prompt: &[u32], count: usize) -> Vec<u32> {
    alone_with(decoder, prompt, count, 1.0)
}

/// The same with a repetition penalty.
fn alone_with(decoder: &Decoder, prompt: &[u32], count: usize, penalty: f32) -> Vec<u32> {
    let device = decoder.device();
    let cache = decoder.cache(256, 1).unwrap();
    let all = decoder.start().chain(prompt.iter().copied());
    let mut new: Vec<_> = all.map(|token| token as i32).collect();
    let (mut cached, mut tokens) = (0, Vec::new());
    for _ in 0..count {
        let sequence = Sequence {
            pages: vec![0],
            cached,
            new: new.len(),
            state: 0,
            ..Default::default()
        };
        let pages = Pages::new(256, &[sequence], device).unwrap();
        let input = Tensor::from_slice(&new, [new.len()], device).unwrap();
        let rows = match decoder.reads_ahead() {
            true => decoder.forward_ahead(&input, &pages, &cache).unwrap(),
            false => decoder.forward(&input, &pages, &cache).unwrap(),
        };
        let last = Tensor::from_slice(&[new.len() as i32 - 1], [1], device).unwrap();
        let scores = decoder.scores(&embedding(&last, &rows).unwrap()).unwrap();
        cached += new.len();
        let mut scores = scores.to_vec::<f32>().unwrap();
        for (token, score) in scores.iter_mut().enumerate() {
            let token = token as u32;
            if prompt.contains(&token) || tokens.contains(&token) {
                *score *= if *score > 0.0 { 1.0 / penalty } else { penalty };
            }
        }
        let scores = Tensor::from_slice(&scores, [1, scores.len()], device).unwrap();
        new = argmax(&scores).unwrap().to_vec().unwrap();
        tokens.push(new[0] as u32);
    }
    tokens
}

/// Prompts of different lengths.
fn prompts(vocabulary: usize) -> Vec<Vec<u32>> {
    let token = |i: usize| (i * 7919 % vocabulary) as u32;
    let prompt = |i: usize| (0..1 + i * 13 % 90).map(|at| token(i * 100 + at)).collect();
    (0..12).map(prompt).collect()
}

#[test]
fn many_requests_give_the_same_tokens_as_one() {
    for device in devices() {
        for model in MODELS {
            let decoder = open(model, &device);
            let prompts = prompts(decoder.vocabulary());
            let count = |i: usize| 5 + i * 3 % 20;
            let expected = prompts.iter().enumerate();
            let expected = expected.map(|(i, prompt)| alone(&decoder, prompt, count(i)));
            let expected: Vec<_> = expected.collect();
            // Enough room, long prompts in pieces, and too few pages for all.
            for (step, requests, room) in [(4096, 256, 8192), (17, 8, 8192), (64, 12, 320)] {
                // Some models cannot read prompts in pieces.
                let step = if decoder.reads_ahead() {
                    step.max(128)
                } else {
                    step
                };
                let options = Engine::options().step_tokens(step).requests(requests);
                let engine = options.cache_tokens(room).start(open(model, &device));
                let engine = engine.unwrap();
                let start = |(i, prompt): (usize, &Vec<u32>)| {
                    let request = Request::new(prompt.clone()).max_tokens(count(i));
                    engine.generate(request).unwrap()
                };
                let running: Vec<_> = prompts.iter().enumerate().map(start).collect();
                for (i, generation) in running.into_iter().enumerate() {
                    let output = generation.wait().unwrap();
                    assert_eq!(output.tokens, expected[i], "{model} on {device}: {i}");
                    assert_eq!(output.finish, Finish::Length);
                }
            }
        }
    }
}

/// Each layer and its cache are on one of two devices.
#[test]
fn two_devices_give_the_same_tokens_as_one() {
    let names = match Device::cuda_count() {
        0 | 1 => ["cpu", "cpu:1"],
        _ => ["cuda:0", "cuda:1"],
    };
    let devices = names.map(|name| name.parse::<Device>().unwrap());
    // One has states, one shares the cache of some layers, and one has neither.
    for model in ["qwen3", "qwen3_5", "phi4flash"] {
        let decoder = open(model, &devices[0]);
        let prompts = prompts(decoder.vocabulary());
        let expected = prompts.iter().map(|prompt| alone(&decoder, prompt, 10));
        let expected: Vec<_> = expected.collect();
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
        let options = Decoder::options().dtype(DType::F32).devices(&devices);
        let both = options.open_files(data.join(model), None).unwrap();
        assert_eq!(both.devices().len(), 2, "{model}");
        let engine = Engine::options().step_tokens(64).requests(8).start(both);
        let engine = engine.unwrap();
        let start = |prompt: &Vec<u32>| {
            let request = Request::new(prompt.clone()).max_tokens(10);
            engine.generate(request).unwrap()
        };
        let running: Vec<_> = prompts.iter().map(start).collect();
        for (i, generation) in running.into_iter().enumerate() {
            let tokens = generation.wait().unwrap().tokens;
            assert_eq!(tokens, expected[i], "{model}: {i}");
        }
    }
}

#[test]
fn repeats_less_with_a_penalty() {
    for device in devices() {
        let decoder = open("qwen3", &device);
        let prompts = prompts(decoder.vocabulary());
        // Every other request has none.
        let penalty = |i: usize| if i.is_multiple_of(2) { 1.3 } else { 1.0 };
        let expected = prompts.iter().enumerate();
        let expected = expected.map(|(i, prompt)| alone_with(&decoder, prompt, 20, penalty(i)));
        let expected: Vec<_> = expected.collect();
        let plain = alone(&decoder, &prompts[0], 20);
        assert_ne!(expected[0], plain, "the penalty changes nothing");
        let engine = Engine::options().cache_tokens(8192).start(decoder).unwrap();
        let start = |(i, prompt): (usize, &Vec<u32>)| {
            let request = Request::new(prompt.clone()).max_tokens(20);
            let request = request.repetition_penalty(penalty(i));
            engine.generate(request).unwrap()
        };
        let running: Vec<_> = prompts.iter().enumerate().map(start).collect();
        for (i, generation) in running.into_iter().enumerate() {
            let tokens = generation.wait().unwrap().tokens;
            assert_eq!(tokens, expected[i], "{device}: {i}");
        }
    }
}

#[test]
fn ends_at_the_right_token() {
    let device = Device::cpu();
    let decoder = open("qwen3", &device);
    let (context, vocabulary) = (decoder.context(), decoder.vocabulary() as u32);
    let expected = alone(&decoder, &[1, 2, 3], 20);
    let engine = Engine::options().cache_tokens(8192).start(decoder).unwrap();
    // The first time that this token appears
    let end = expected.iter().position(|token| *token == expected[10]);
    let end = end.unwrap();
    let request = Request::new([1, 2, 3]).stop([vocabulary + 5, expected[10]]);
    let mut generation = engine.generate(request).unwrap();
    let tokens: Vec<_> = generation.by_ref().map(Result::unwrap).collect();
    assert_eq!(tokens, expected[..=end]);
    assert_eq!(generation.finish(), Some(Finish::Stop));
    assert!(generation.next().is_none());

    // The model or the cache is the limit.
    let room = context.min(engine.cache_tokens());
    let output = engine.generate(Request::new([1, 2, 3])).unwrap().wait();
    let output = output.unwrap();
    assert_eq!(
        (output.tokens.len(), output.finish),
        (room - 3, Finish::Length)
    );
}

#[test]
fn a_seed_repeats_the_choices() {
    for device in devices() {
        let engine = Engine::options().cache_tokens(8192);
        let engine = engine.start(open("llama", &device)).unwrap();
        let start = |seed| {
            let request = Request::new([1, 2, 3]).max_tokens(30);
            let request = request.temperature(1.5).top_p(0.99).seed(seed);
            engine.generate(request).unwrap()
        };
        let running: Vec<_> = [1, 2, 1, 2, 3].map(start).into_iter().collect();
        let tokens = |generation: Generation| generation.wait().unwrap().tokens;
        let tokens: Vec<_> = running.into_iter().map(tokens).collect();
        assert_eq!((&tokens[0], &tokens[1]), (&tokens[2], &tokens[3]));
        assert!(tokens[0] != tokens[1] && tokens[1] != tokens[4]);
    }
}

#[test]
fn a_dropped_request_makes_room() {
    // Room for one of them at a time
    let options = Engine::options()
        .cache_tokens(192)
        .step_tokens(8)
        .requests(8);
    let engine = options.start(open("qwen3", &Device::cpu())).unwrap();
    let request = || Request::new(vec![1; 100]);
    let mut first = engine.generate(request()).unwrap();
    first.next().unwrap().unwrap();
    let second = engine.generate(request().max_tokens(3)).unwrap();
    drop(first);
    assert_eq!(second.wait().unwrap().tokens.len(), 3);
}

#[test]
fn requests_come_from_any_thread_and_from_async_code() {
    let options = Engine::options().cache_tokens(8192);
    let engine = options.start(open("qwen3", &Device::cpu())).unwrap();
    let request = Request::new([1, 2, 3]).max_tokens(10);
    let expected = engine.generate(request.clone()).unwrap().wait().unwrap();
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let (engine, request) = (engine.clone(), request.clone());
            thread::spawn(move || engine.generate(request).unwrap().wait().unwrap())
        })
        .collect();
    let mut running = engine.generate(request.clone()).unwrap();
    // It goes on after the last engine is gone.
    drop(engine);
    for thread in threads {
        assert_eq!(thread.join().unwrap(), expected);
    }
    let runtime = tokio::runtime::Builder::new_current_thread().build();
    let tokens = runtime.unwrap().block_on(async {
        let mut tokens = Vec::new();
        while let Some(token) = running.recv().await {
            tokens.push(token.unwrap());
        }
        tokens
    });
    assert_eq!(tokens, expected.tokens);
    assert_eq!(running.finish(), Some(Finish::Length));
}

#[test]
fn refuses_what_cannot_work() {
    let decoder = open("qwen3", &Device::cpu());
    let vocabulary = decoder.vocabulary() as u32;
    let engine = Engine::options().cache_tokens(128).start(decoder).unwrap();
    let good = || Request::new([1, 2, 3]).max_tokens(2);
    let bad = [
        Request::new([]),
        Request::new([1, u32::MAX]),
        Request::new([vocabulary]),
        Request::new(vec![1; 128]),
        good().max_tokens(0),
        good().temperature(-1.0),
        good().temperature(f32::NAN),
        good().top_p(0.0),
        good().top_p(1.1),
    ];
    for request in bad {
        let result = engine.generate(request.clone());
        assert!(matches!(result, Err(Error::Input(_))), "{request:?}");
    }
    assert_eq!(
        engine
            .generate(good())
            .unwrap()
            .wait()
            .unwrap()
            .tokens
            .len(),
        2
    );

    // This one reads each prompt in one step.
    let decoder = open("hrm_text", &Device::cpu());
    let options = Engine::options().step_tokens(40).requests(8);
    let engine = options.cache_tokens(256).start(decoder).unwrap();
    assert!(engine.generate(Request::new(vec![1; 33])).is_err());
    assert!(engine.generate(Request::new(vec![1; 32])).is_ok());

    let options = Engine::options;
    for options in [
        options().cache_tokens(0),
        options().requests(0),
        options().requests(10).step_tokens(9),
        options().memory(0.0),
    ] {
        let result = options.start(open("qwen3", &Device::cpu()));
        assert!(matches!(result, Err(Error::Input(_))), "{options:?}");
    }
}
