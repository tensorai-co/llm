use std::{
    fs,
    path::{Path, PathBuf},
};

use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use nn::{DType, Device, Pages, Sequence, Tensor};
use safetensors::SafeTensors;

use super::*;
use crate::{Decoder, Engine, Request, decoder::Seen};

/// The answers of Transformers, from `tests/pictures.py`
struct Expected(Vec<u8>);

impl Expected {
    fn read(path: impl AsRef<Path>) -> Self {
        Self(fs::read(path).unwrap())
    }

    fn has(&self, name: &str) -> bool {
        let file = SafeTensors::from_bytes(&self.0).unwrap();
        file.tensor(name).is_ok()
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        let file = SafeTensors::from_bytes(&self.0).unwrap();
        file.tensor(name).unwrap().values().unwrap().into_owned()
    }

    fn numbers(&self, name: &str) -> Vec<i32> {
        let file = SafeTensors::from_bytes(&self.0).unwrap();
        file.tensor(name).unwrap().values().unwrap().into_owned()
    }

    fn bytes(&self, name: &str) -> (Vec<usize>, Vec<u8>) {
        let file = SafeTensors::from_bytes(&self.0).unwrap();
        let tensor = file.tensor(name).unwrap();
        (tensor.shape().to_vec(), tensor.data().to_vec())
    }

    fn picture(&self, name: &str) -> Image {
        let (shape, pixels) = self.bytes(name);
        Image::from_rgb(shape[1], shape[0], pixels).unwrap()
    }
}

/// The largest and the usual difference
fn difference(got: &[f32], expected: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), expected.len());
    let differences = got.iter().zip(expected).map(|(a, b)| (a - b).abs());
    let (most, squares) = differences.fold((0f32, 0f32), |(most, squares), d| {
        (most.max(d), squares + d * d)
    });
    (most, (squares / got.len() as f32).sqrt())
}

fn devices() -> Vec<Device> {
    let mut devices = vec![Device::cpu()];
    if Device::best() != devices[0] {
        devices.push(Device::best());
    }
    devices
}

const KINDS: [&str; 7] = [
    "qwen3_5",
    "ministral3",
    "gemma4",
    "gemma4_large",
    "gemma3",
    "gemma4_unified",
    "exaone4_5",
];

fn data(kind: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pictures");
    folder.join(kind)
}

fn open(kind: &str, device: &Device) -> Decoder {
    let options = Decoder::options().dtype(DType::F32).device(device);
    options.open_files(data(kind), None).unwrap()
}

/// The marks in the small models
fn marks(kind: &str) -> Marks {
    let is_gemma = kind.starts_with("gemma4");
    let is_mistral = kind == "ministral3";
    Marks {
        text: None,
        group: 60,
        start: is_gemma.then_some(63),
        line: is_mistral.then_some(61),
        end: (is_gemma || is_mistral).then_some(62),
    }
}

/// The prompt as a template would write it, with one mark for each picture
fn short(kind: &str, tokens: &[i32]) -> Vec<u32> {
    let (mut short, mut is_inside) = (Vec::new(), false);
    for &token in tokens {
        let is_part = token >= 60;
        if is_part && !is_inside {
            short.push(marks(kind).group);
        } else if !is_part {
            short.push(token as u32);
        }
        is_inside = is_part;
    }
    short
}

#[test]
fn small_models_read_pictures_like_transformers() {
    for kind in KINDS {
        let expected = Expected::read(data(kind).join("expected.data"));
        let tokens = expected.numbers("tokens");
        for device in devices() {
            let decoder = open(kind, &device);
            let cut = decoder.cut().unwrap();
            let pictures = [0, 1].map(|number| {
                let picture = expected.picture(&format!("picture.{number}"));
                cut.cut(&picture).unwrap()
            });
            for (number, patches) in pictures.iter().enumerate() {
                let vectors = decoder.look(patches).unwrap().to_vec::<f32>().unwrap();
                let wanted = expected.floats(&format!("vectors.{number}"));
                let (most, _) = difference(&vectors, &wanted);
                assert!(most < 2e-3, "{kind}, vectors of {number}: {most}");
            }

            let short = short(kind, &tokens);
            let (long, placed) = marks(kind).place(&short, &cut, pictures.into()).unwrap();
            let long_: Vec<_> = long.iter().map(|&token| token as i32).collect();
            assert_eq!(long_, tokens, "{kind}");

            // All scores, in one step
            let (mut rows, mut parts) = (Vec::new(), Vec::new());
            for picture in &placed {
                parts.push(decoder.look(&picture.patches).unwrap());
                let places = picture.start..picture.end();
                let places = places.filter(|&place| picture.group(place).is_some());
                rows.extend(places.map(|place| place as i32));
            }
            let parts: Vec<_> = parts.iter().collect();
            let seen = Seen {
                rows: Tensor::from_slice(&rows, [rows.len()], &device).unwrap(),
                vectors: nn::cat(&parts, 0).unwrap(),
            };
            let count = tokens.len();
            let sequence = |places: std::ops::Range<usize>, sees_ahead| Sequence {
                pages: vec![0],
                cached: places.start,
                new: places.len(),
                sees_ahead,
                ..Sequence::default()
            };
            let (mut sequences, mut start) = (Vec::new(), 0);
            for picture in placed.iter().filter(|picture| picture.sees_ahead) {
                sequences.push(sequence(start..picture.start, false));
                sequences.push(sequence(picture.start..picture.end(), true));
                start = picture.end();
            }
            sequences.push(sequence(start..count, false));
            let mut pages = Pages::new(128, &sequences, &device).unwrap();
            if cut.is_spatial {
                let along = |direction: usize| {
                    let placed = &placed;
                    (0..count).map(move |place| position(placed, place)[direction] as i32)
                };
                let positions: Vec<_> = (0..3).flat_map(along).collect();
                let positions = Tensor::from_slice(&positions, [3, count], &device).unwrap();
                pages = pages.with_positions(positions).unwrap();
            }
            let input = Tensor::from_slice(&tokens, [count], &device).unwrap();
            let cache = decoder.cache(128, 1).unwrap();
            let rows = decoder.forward_with(&input, Some(&seen), &pages, &cache, false);
            let scores = decoder.scores(&rows.unwrap()).unwrap();
            let scores = scores.to_vec::<f32>().unwrap();
            let (most, _) = difference(&scores, &expected.floats("scores"));
            assert!(most < 5e-3, "{kind}, scores: {most}");
        }
    }
}

#[test]
fn many_requests_with_pictures_run_together() {
    for kind in KINDS {
        let expected = Expected::read(data(kind).join("expected.data"));
        let written = expected.numbers("written");
        let written: Vec<_> = written.iter().map(|&token| token as u32).collect();
        for device in devices() {
            // Enough room, pictures in pieces, and too few pages for all.
            for (step, requests, room) in [(4096, 16, 4096), (7, 4, 4096), (64, 6, 256)] {
                let decoder = open(kind, &device);
                let cut = decoder.cut().unwrap();
                let options = Engine::options().step_tokens(step).requests(requests);
                let engine = options.cache_tokens(room).start(decoder).unwrap();
                let start = |number: usize| {
                    let is_text = number % 3 == 2;
                    if is_text {
                        let request = Request::new([5, 6, 7]).max_tokens(20);
                        return (is_text, engine.generate(request).unwrap());
                    }
                    let pictures = [0, 1].map(|number| {
                        let picture = expected.picture(&format!("picture.{number}"));
                        cut.cut(&picture).unwrap()
                    });
                    let short = short(kind, &expected.numbers("tokens"));
                    let placed = marks(kind).place(&short, &cut, pictures.into());
                    let (tokens, placed) = placed.unwrap();
                    let request = Request::new(tokens).pictures(placed);
                    let request = request.max_tokens(written.len());
                    (is_text, engine.generate(request).unwrap())
                };
                let all: Vec<_> = (0..9).map(start).collect();
                let mut texts = Vec::new();
                for (number, (is_text, generation)) in all.into_iter().enumerate() {
                    let tokens: Vec<_> = generation.map(Result::unwrap).collect();
                    if is_text {
                        texts.push(tokens);
                    } else {
                        assert_eq!(tokens, written, "{kind}, request {number}, steps of {step}");
                    }
                }
                assert!(texts.windows(2).all(|two| two[0] == two[1]), "{kind}");
            }
        }
    }
}

/// `SIZES` is the file from `tests/pictures.py sizes`.
#[test]
#[ignore = "needs a file from Transformers"]
fn sizes_and_pixels_are_the_same() {
    let expected = Expected::read(std::env::var("SIZES").unwrap());
    let cut = |patch, group, fit, filter| Cut {
        patch,
        group,
        fit,
        filter,
        is_spatial: false,
        sees_ahead: false,
    };
    let pixels = Fit::Pixels {
        least: 65536,
        most: 1 << 19,
    };
    for number in 0..8 {
        let picture = expected.picture(&format!("{number}.picture"));
        for (kind, cut) in [
            ("qwen3_5", cut(16, 2, pixels, Filter::Cubic)),
            ("ministral3", cut(14, 2, Fit::Side(700), Filter::Cubic)),
            ("gemma4", cut(16, 3, Fit::Groups(280), Filter::Cubic)),
            ("gemma3", cut(14, 4, Fit::Square(896), Filter::Linear)),
            (
                "gemma4_unified",
                cut(48, 1, Fit::Groups(280), Filter::Cubic),
            ),
        ] {
            let name = format!("{number}.{kind}");
            let patches = cut.cut(&picture).unwrap();
            let size = [patches.rows as i32, patches.columns as i32];
            assert_eq!(
                size[..],
                expected.numbers(&format!("{name}.size")),
                "{name} {picture:?}"
            );
            let (_, wanted) = expected.bytes(&name);
            assert_eq!(patches.pixels.len(), wanted.len(), "{name}");
            let differences = patches.pixels.iter().zip(&wanted).filter(|(a, b)| a != b);
            assert_eq!(differences.count(), 0, "{name} {picture:?}");
        }
    }
}

fn png(width: u32, height: u32, pixels: &[u8], color: ExtendedColorType) -> Vec<u8> {
    let mut file = Vec::new();
    let encoder = PngEncoder::new(&mut file);
    encoder.write_image(pixels, width, height, color).unwrap();
    file
}

#[test]
fn opens_files() {
    let pixels = [255, 0, 0, 0, 255, 0];
    let file = png(2, 1, &pixels, ExtendedColorType::Rgb8);
    let image = Image::from_bytes(&file).unwrap();
    assert_eq!(image, Image::from_rgb(2, 1, pixels.to_vec()).unwrap());
    assert_eq!(format!("{image:?}"), "Image(2 x 1)");

    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("no ending");
    fs::write(&path, &file).unwrap();
    assert_eq!(Image::open(&path).unwrap(), image);

    // What is transparent becomes white, and gray has the same three colors.
    let clear = [10, 20, 30, 0, 10, 20, 30, 255];
    let file = png(2, 1, &clear, ExtendedColorType::Rgba8);
    let image = Image::from_bytes(&file).unwrap();
    assert_eq!(*image.pixels, [255, 255, 255, 10, 20, 30]);
    let file = png(1, 1, &[7], ExtendedColorType::L8);
    assert_eq!(*Image::from_bytes(&file).unwrap().pixels, [7, 7, 7]);
}

#[test]
fn says_what_is_wrong_with_a_file() {
    let error = |bytes: &[u8]| Image::from_bytes(bytes).unwrap_err().to_string();
    assert_eq!(error(b"hello"), ONLY);
    assert_eq!(error(b""), ONLY);
    let file = png(2, 1, &[0; 6], ExtendedColorType::Rgb8);
    let cut_off = error(&file[..file.len() - 20]);
    assert!(
        cut_off.starts_with("cannot open the picture: "),
        "{cut_off}"
    );

    // A size that would need gigabytes, in a file of a few bytes
    let mut large = file;
    large[16..24].copy_from_slice(&[0, 1, 0, 0, 0, 1, 0, 0]);
    let mut sum = !0u32;
    for byte in &large[12..29] {
        sum ^= u32::from(*byte);
        for _ in 0..8 {
            sum = (sum >> 1) ^ (0xedb8_8320 & (sum & 1).wrapping_neg());
        }
    }
    large[29..33].copy_from_slice(&(!sum).to_be_bytes());
    let message = error(&large);
    assert!(message.contains("100 million"), "{message}");

    assert!(Image::from_rgb(2, 2, vec![0; 11]).is_err());
    assert!(Image::from_rgb(0, 2, vec![]).is_err());
    assert!(Image::from_rgb(usize::MAX, 2, vec![0; 6]).is_err());
}

#[test]
fn pictures_have_to_be_in_the_prompt() {
    let cut = Cut {
        patch: 4,
        group: 2,
        fit: Fit::Side(40),
        is_spatial: true,
        sees_ahead: false,
        filter: Filter::Cubic,
    };
    let picture = Image::from_rgb(16, 24, vec![0; 16 * 24 * 3]).unwrap();
    let marks = marks("qwen3_5");
    let place = |prompt: &[u32], count: usize| {
        let pictures = (0..count).map(|_| cut.cut(&picture).unwrap());
        marks.place(prompt, &cut, pictures.collect())
    };
    assert!(place(&[1, 2], 1).is_err());
    assert!(place(&[1, 60, 60], 1).is_err());
    let (tokens, placed) = place(&[1, 60, 2, 60, 3], 2).unwrap();
    assert_eq!(tokens.len(), 3 + 2 * 6);
    // Text goes on after the longest side of a picture, which is 3 here.
    let at = |place| position(&placed, place);
    assert_eq!(at(0), [0; 3]);
    assert_eq!([at(1), at(2), at(3)], [[1, 1, 1], [1, 1, 2], [1, 2, 1]]);
    assert_eq!(at(6), [1, 3, 2]);
    assert_eq!([at(7), at(8)], [[4; 3], [5, 5, 5]]);
    assert_eq!(at(14), [8; 3]);
}

/// `PICTURES` is a folder with pictures, `MODEL` that of a published model, and `EXPECTED` the
/// file from `tests/pictures.py real`.
#[test]
#[ignore = "needs a published model"]
fn published_models_read_pictures_like_transformers() {
    let path = |name| PathBuf::from(std::env::var(name).unwrap());
    let expected = Expected::read(path("EXPECTED"));
    let mut pictures: Vec<_> = fs::read_dir(path("PICTURES")).unwrap().collect();
    pictures.sort_by_key(|entry| entry.as_ref().unwrap().path());
    let weights = std::env::var("WEIGHTS").ok().map(PathBuf::from);
    for (dtype, kind) in [(DType::F32, "float32"), (DType::BF16, "bfloat16")] {
        // Large models only fit in one of them.
        if !expected.has(&format!("0.{kind}.written")) {
            continue;
        }
        let options = Decoder::options().dtype(dtype);
        let decoder = options.open_files(path("MODEL"), weights.as_deref());
        let decoder = decoder.unwrap();
        let cut = decoder.cut().unwrap();
        for (number, entry) in pictures.iter().enumerate() {
            let picture = Image::open(entry.as_ref().unwrap().path()).unwrap();
            let patches = cut.cut(&picture).unwrap();
            let (_, wanted) = expected.bytes(&format!("{number}.pixels"));
            assert_eq!(patches.pixels.len(), wanted.len());
            let differences = patches
                .pixels
                .iter()
                .zip(&wanted)
                .map(|(a, b)| a.abs_diff(*b));
            let most = differences.clone().max().unwrap_or(0);
            let others = differences.filter(|&difference| difference > 0).count();
            println!("float32 {number}: {others} other values, by up to {most}");
            let start = std::time::Instant::now();
            let vectors = decoder.look(&patches).unwrap().cast(DType::F32).unwrap();
            let vectors = vectors.to_vec::<f32>().unwrap();
            let time = start.elapsed();
            let exact = expected.floats(&format!("{number}.float32.vectors"));
            let size = (exact.iter().map(|x| x * x).sum::<f32>() / exact.len() as f32).sqrt();
            let ours = difference(&vectors, &exact).1 / size;
            let rounded = format!("{number}.bfloat16.vectors");
            let theirs = match expected.has(&rounded) {
                true => difference(&expected.floats(&rounded), &exact).1 / size,
                false => f32::NAN,
            };
            println!(
                "{kind} {number} {picture:?}: vectors {ours:.6}, theirs {theirs:.6}, {time:?}"
            );
        }
        drop(decoder);
        let options = crate::Model::options().dtype(dtype).memory(0.95);
        let model = options.open_files(path("MODEL"), weights.as_deref());
        let model = model.unwrap();
        for (number, entry) in pictures.iter().enumerate() {
            let picture = Image::open(entry.as_ref().unwrap().path()).unwrap();
            let message = crate::Message::user("What is in this picture?").image(picture);
            let request = model.chat(message).temperature(0.0).repetition_penalty(1.0);
            let tokens = request.tokens().unwrap();
            let tokens: Vec<_> = tokens.iter().map(|&token| token as i32).collect();
            let wanted = expected.numbers(&format!("{number}.tokens"));
            let written = expected.numbers(&format!("{number}.{kind}.written"));
            let (_, placed) = request.prompt().unwrap();
            let as_numbers = tokens.iter().map(|&token| token as u32).collect::<Vec<_>>();
            let request = Request::new(as_numbers).pictures(placed);
            let got = model.engine().generate(request.max_tokens(written.len()));
            let got: Vec<_> = got.unwrap().map(|token| token.unwrap() as i32).collect();
            let same = got.iter().zip(&written).take_while(|(a, b)| a == b).count();
            let text: Vec<_> = got.iter().map(|&token| token as u32).collect();
            println!(
                "{kind} {number}: prompt {} ({}), {same} of {} tokens the same: {:?}",
                tokens.len(),
                tokens == wanted,
                written.len(),
                model.tokenizer().decode(&text).unwrap()
            );
        }
    }
}
