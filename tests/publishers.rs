//! Checks `docs/publishers` against the code, and writes its overview:
//!
//!     UPDATE_DOCS=1 cargo test --test publishers

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

use llm::MODELS;

const HUB: &str = "https://huggingface.co/";

/// The only account besides the publisher's own that a version may come from
const OTHER: &str = "unsloth";

struct Publisher {
    file: String,
    name: String,
    accounts: Vec<String>,
    models: Vec<Model>,
}

/// The facts of one model, by name, and the link of each version with the original first
#[derive(Default)]
struct Model {
    facts: BTreeMap<String, String>,
    versions: Vec<(String, String)>,
}

impl Model {
    fn get(&self, key: &str) -> Option<&str> {
        self.facts.get(key).map(String::as_str)
    }

    fn name(&self) -> &str {
        &self.facts["name"]
    }

    fn support(&self) -> &str {
        &self.facts["support"]
    }

    /// The link of the original
    fn original(&self) -> &str {
        let first = self.versions.first().map(|(_, link)| link.as_str());
        self.get("page").or(first).expect("no link")
    }

    /// Whether the versions are from others, because the publisher's need a login or have no
    /// chat template
    fn is_copied(&self) -> bool {
        self.get("page").is_some() && !self.versions.is_empty()
    }
}

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/publishers")
}

/// The files only use a small part of YAML: `key: value`, one list of models, and the
/// versions in each.
fn read(path: &Path) -> Publisher {
    let file = path.file_name().unwrap().to_str().unwrap().to_owned();
    let mut head = BTreeMap::new();
    let mut models: Vec<Model> = Vec::new();
    for (number, line) in fs::read_to_string(path).unwrap().lines().enumerate() {
        let place = format!("{file}:{}", number + 1);
        let split = |fact: &str| {
            let (key, value) = fact
                .split_once(": ")
                .unwrap_or_else(|| panic!("{place}: not `key: value`"));
            (key.to_owned(), value.to_owned())
        };
        if line.is_empty() || line == "models:" || line == "    versions:" {
            continue;
        }
        if let Some(version) = line.strip_prefix("      ") {
            models.last_mut().unwrap().versions.push(split(version));
            continue;
        }
        let (facts, fact) = if let Some(fact) = line.strip_prefix("  - ") {
            models.push(Model::default());
            (&mut models.last_mut().unwrap().facts, fact)
        } else if let Some(fact) = line.strip_prefix("    ") {
            (&mut models.last_mut().unwrap().facts, fact)
        } else {
            (&mut head, line)
        };
        let (key, value) = split(fact);
        let old = facts.insert(key.clone(), value);
        assert!(old.is_none(), "{place}: `{key}` twice");
    }
    Publisher {
        name: head["publisher"].clone(),
        accounts: list(&head["accounts"]),
        file,
        models,
    }
}

fn list(value: &str) -> Vec<String> {
    let inner = value.strip_prefix('[').and_then(|v| v.strip_suffix(']'));
    let inner = inner.unwrap_or_else(|| panic!("not a list: {value}"));
    inner.split(", ").map(Into::into).collect()
}

fn publishers() -> Vec<Publisher> {
    let files = fs::read_dir(folder()).unwrap();
    let files = files.map(|file| file.unwrap().path());
    let mut files: Vec<_> = files
        .filter(|path| path.extension().is_some_and(|end| end == "yaml"))
        .collect();
    files.sort();
    files.iter().map(|path| read(path)).collect()
}

/// The names of versions, and how many bits a weight has in the original
const VERSIONS: &[(&str, u8)] = &[
    ("f32", 32),
    ("bf16", 16),
    ("f16", 16),
    ("fp8", 8),
    ("mxfp8", 8),
    ("int8", 8),
    ("q8_0", 8),
    ("nvfp4", 4),
    ("mxfp4", 4),
    ("int4", 4),
    ("q4_0", 4),
    ("q4_k_m", 4),
    ("bitnet", 2),
];

/// Those that a model may have besides its original
const SMALLER: &[&str] = &["fp8", "q8_0", "q4_0", "q4_k_m"];

fn is_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

/// A number such as `4` or `3.5`
fn is_number(text: &str) -> bool {
    text.split('.').all(is_digits)
}

/// How many weights a size stands for, such as `350m`, `1.7b`, `e2b` or `7x7b`
fn weights(size: &str) -> Option<f64> {
    let (number, unit) = size.split_at_checked(size.len().checked_sub(1)?)?;
    let unit = match unit {
        "m" => 1e6,
        "b" => 1e9,
        "t" => 1e12,
        _ => return None,
    };
    let number = number.strip_prefix('e').unwrap_or(number);
    let factors = number.split('x').map(|factor| {
        let factor = is_number(factor).then(|| factor.parse::<f64>());
        factor.and_then(Result::ok)
    });
    Some(factors.product::<Option<f64>>()? * unit)
}

/// The size from the number of parameters, such as `7.3b` from `7.26B`
fn round(parameters: &str) -> String {
    let parameters = parameters.to_lowercase();
    let (number, mut unit) = parameters.split_at(parameters.len() - 1);
    let mut number: f64 = number.parse().unwrap();
    if unit == "b" && number >= 1000.0 {
        (number, unit) = (number / 1000.0, "t");
    }
    let digits = usize::from(number < 10.0);
    let number = format!("{number:.digits$}");
    format!("{}{unit}", number.strip_suffix(".0").unwrap_or(&number))
}

/// Our name for a model, from its official one. The README has the rule in words.
fn name(official: &str, parameters: Option<&str>) -> String {
    const NOT_IN_NAMES: &[&str] = &["nvidia", "instruct", "it", "chat", "sft", "pt"];

    let official = official.to_lowercase().replace('_', "-");
    // `7a1b` is the same as `7b-a1b`.
    let split = |word: &str| {
        let (size, active) = word.strip_suffix('b')?.split_once('a')?;
        (is_number(size) && is_number(active)).then(|| format!("{size}b"))
    };
    let words = official.split('-');
    let words: Vec<_> = words
        .map(|word| split(word).unwrap_or_else(|| word.into()))
        .collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let mut name: Vec<String> = Vec::new();
    let mut sizes = Vec::new();
    for (i, &word) in words.iter().enumerate() {
        let next = words.get(i + 1).copied().unwrap_or_default();
        let is_date = is_digits(word) && word.len() >= 4;
        let is_month = is_digits(word) && word.len() == 2 && next.len() == 4 && is_digits(next);
        let is_experts = |word: &str| word.strip_suffix('e').is_some_and(is_digits);
        let is_active = word.strip_prefix('a').and_then(weights).is_some();
        // BitNet is also the name of a model.
        let is_version = word != "bitnet" && VERSIONS.iter().any(|(name, _)| *name == word);
        if NOT_IN_NAMES.contains(&word) || is_version || is_date || is_month {
            continue;
        }
        if is_active || is_experts(word) {
            continue;
        }
        if let Some(count) = weights(word) {
            // `17b-16e` has 16 experts, and only the size of the active part.
            if !is_experts(next) {
                sizes.push((word, count));
            }
        } else if is_number(word.strip_suffix('n').unwrap_or(word)) && !name.is_empty() {
            name.last_mut().unwrap().push_str(word);
        } else {
            name.push(word.into());
        }
    }
    let size = match (&*sizes, parameters) {
        ([(size, _), ..], None) | ([(size, _)], _) => (*size).to_owned(),
        ([], Some(parameters)) => round(parameters),
        ([], None) => panic!("{official}: the size is not known"),
        (sizes, Some(parameters)) => {
            let real = weights(&parameters.to_lowercase()).unwrap();
            let far = |count: f64| (count / real).ln().abs();
            let closest = sizes.iter().min_by(|a, b| far(a.1).total_cmp(&far(b.1)));
            closest.unwrap().0.to_owned()
        }
    };
    format!("{}:{size}", name.join("-"))
}

#[test]
fn names_follow_from_the_official_ones() {
    for (official, parameters, ours) in [
        ("Qwen3-8B", None, "qwen3:8b"),
        ("Qwen3.5-35B-A3B-FP8", None, "qwen3.5:35b"),
        ("Qwen3-Coder-30B-A3B-Instruct", None, "qwen3-coder:30b"),
        ("gemma-4-E2B-it", None, "gemma4:e2b"),
        ("gemma-3n-E4B-it", None, "gemma3n:e4b"),
        ("Ministral-3-8B-Instruct-2512-BF16", None, "ministral3:8b"),
        ("NVIDIA-Nemotron-3-Nano-30B-A3B", None, "nemotron3-nano:30b"),
        ("OLMo-2-0425-1B-Instruct", None, "olmo2:1b"),
        ("OLMoE-1B-7B-0125-Instruct", Some("6.92B"), "olmoe:7b"),
        ("FlexOlmo-7x7B-1T", Some("33.3B"), "flexolmo:7x7b"),
        (
            "Llama-4-Scout-17B-16E-Instruct",
            Some("109B"),
            "llama4-scout:109b",
        ),
        (
            "c4ai-command-a-03-2025",
            Some("111B"),
            "c4ai-command-a:111b",
        ),
        (
            "granite-4.0-h-small",
            Some("32.2B"),
            "granite4.0-h-small:32b",
        ),
        ("Kimi-K2.5", Some("1030B"), "kimi-k2.5:1t"),
        ("A.X-3.1-Light", Some("7.26B"), "a.x3.1-light:7.3b"),
        ("Olala-v1.0-mini-7A1B", None, "olala-v1.0-mini:7b"),
    ] {
        assert_eq!(name(official, parameters), ours);
    }
}

const KEYS: &[&str] = &[
    "name",
    "added",
    "type",
    "parameters",
    "context",
    "experts",
    "layers",
    "input_modalities",
    "capabilities",
    "gated",
    "incomplete",
    "support",
    "unknown_settings",
    "page",
    "settings",
];

/// Splits `https://huggingface.co/account/repo/tree/commit`, or the same with `blob`
/// and a file, into the account, the repo and the file.
fn split_link(link: &str) -> (&str, &str, Option<&str>) {
    let parts = link.strip_prefix(HUB).unwrap_or_else(|| panic!("{link}"));
    let parts: Vec<_> = parts.splitn(5, '/').collect();
    let (account, repo, commit, file) = match *parts {
        [account, repo, "tree", commit] => (account, repo, commit, None),
        [account, repo, "blob", commit, file] => (account, repo, commit, Some(file)),
        _ => panic!("{link}: not the link of a repo or file"),
    };
    let is_commit = commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit());
    assert!(is_commit, "{link}: not an exact commit");
    (account, repo, file)
}

#[test]
fn every_model_and_version_is_there_once() {
    let mut names = BTreeSet::new();
    let mut links = BTreeSet::new();
    for publisher in publishers() {
        let is_own = |account: &str| publisher.accounts.iter().any(|own| own == account);
        for model in &publisher.models {
            let ours = model.name();
            assert!(names.insert(ours.to_owned()), "{ours} is there twice");
            let (account, repo, file) = split_link(model.original());
            assert_eq!(ours, name(repo, model.get("parameters")), "{repo}");
            assert!(
                is_own(account),
                "{ours}: the original is not the publisher's"
            );
            assert!(file.is_none(), "{ours}: the original is a whole repo");
            assert!(
                !model.versions.is_empty() || model.facts.contains_key("page"),
                "{ours}: neither `versions` nor `page`"
            );
            let is_copied = model.is_copied();
            assert!(
                !is_copied || model.get("gated").or(model.get("incomplete")).is_some(),
                "{ours}: anybody can use the original"
            );
            // Models with only GGUF files need the rest from somewhere else.
            let first = model.versions.first().map(|(_, link)| split_link(link).2);
            let is_file = first.is_some_and(|file| file.is_some());
            assert_eq!(is_file, model.get("settings").is_some(), "{ours}");
            assert!(is_copied || !is_file, "{ours}: the original comes first");
            if let Some(link) = model.get("settings") {
                assert!(split_link(link).2.is_none(), "{ours}: {link}");
            }

            let mut above = u8::MAX;
            for (i, (version, link)) in model.versions.iter().enumerate() {
                assert!(links.insert(link.clone()), "{link} is there twice");
                let known = VERSIONS.iter().find(|(name, _)| name == version);
                let (_, bits) = known.unwrap_or_else(|| panic!("{ours}: what is `{version}`?"));
                assert!(
                    *bits < above,
                    "{ours}: one version of each size, large to small"
                );
                above = *bits;
                let is_first = i == 0 && !is_file;
                assert!(
                    is_first || SMALLER.contains(&&**version),
                    "{ours}: {version}"
                );

                let (account, _, file) = split_link(link);
                let is_gguf = version.starts_with('q');
                assert_eq!(is_gguf, file.is_some(), "{ours}: {link}");
                assert!(file.is_none_or(|file| file.ends_with(".gguf")), "{link}");
                let is_known = is_own(account) || is_gguf && account == OTHER;
                assert!(is_known || is_copied, "{link}");
            }
        }
    }
}

#[test]
fn every_fact_agrees_with_the_code() {
    let types: Vec<_> = MODELS.iter().map(|model| model.model_type).collect();
    for publisher in publishers() {
        for model in &publisher.models {
            let name = model.name();
            for key in model.facts.keys() {
                assert!(KEYS.contains(&key.as_str()), "{name}: what is `{key}`?");
            }
            assert!(*model.facts["added"] >= *"2025", "{name} is too old");
            for (key, known) in [
                ("input_modalities", &["text", "image", "video", "audio"][..]),
                ("capabilities", &["tools", "reasoning"][..]),
            ] {
                let words = model.get(key).map(list).unwrap_or_default();
                // In the same order everywhere
                let mut rest = known.iter();
                for word in &words {
                    assert!(rest.any(|known| known == word), "{name}: {key} `{word}`");
                }
            }

            let has_code = model.get("type").is_some_and(|t| types.contains(&t));
            let is_compared = model.versions.iter().any(|(_, link)| is_compared(link));
            let is_refused = model.get("unknown_settings").is_some();
            match model.support() {
                "compared" => assert!(is_compared, "{name} was not compared"),
                "untested" => assert!(has_code && !is_compared && !is_refused, "{name}"),
                // The settings of a gated model may not be known.
                "planned" => assert!(
                    !has_code
                        || is_refused
                        || model.versions.is_empty()
                        || model.get("gated").is_some(),
                    "{name}: there is code for this type"
                ),
                other => panic!("{name}: what is `{other}`?"),
            }
        }
        assert!(
            publisher
                .models
                .is_sorted_by(|a, b| a.facts["added"] >= b.facts["added"]),
            "{}: the newest model comes first",
            publisher.file
        );
    }
}

fn is_compared(link: &str) -> bool {
    MODELS.iter().any(|model| model.compared.contains(&link))
}

/// Models from before 2025, which stand in for the first ones of their types. They are not in
/// the lists.
const OLDER: &[&str] = &[
    "Qwen/Qwen2.5-1.5B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
];

#[test]
fn every_compared_version_is_in_the_lists() {
    let publishers = publishers();
    let models = publishers.iter().flat_map(|publisher| &publisher.models);
    let links: BTreeSet<_> = models
        .flat_map(|model| &model.versions)
        .map(|(_, link)| link.as_str())
        .collect();
    for link in MODELS.iter().flat_map(|model| model.compared) {
        let (account, repo, _) = split_link(link);
        let is_older = OLDER.contains(&format!("{account}/{repo}").as_str());
        assert!(is_older != links.contains(link), "{link}");
    }
}

#[test]
fn the_overview_is_up_to_date() {
    const START: &str = "<!-- written by tests/publishers.rs -->\n";
    let path = folder().join("README.md");
    let old = fs::read_to_string(&path).unwrap();
    let text = old.split_once(START).expect("no place for the overview").0;
    let new = format!("{text}{START}{}", overview(&publishers()));
    if std::env::var_os("UPDATE_DOCS").is_some() {
        fs::write(&path, new).unwrap();
    } else {
        // Git can change line ends on Windows.
        let is_same = old.replace("\r\n", "\n") == new.replace("\r\n", "\n");
        assert!(is_same, "run this again with UPDATE_DOCS=1");
    }
}

/// The versions of a model as links, with the compared ones in bold
fn links(model: &Model) -> String {
    let own = split_link(model.original()).0;
    let links = model.versions.iter().map(|(version, link)| {
        let bold = if is_compared(link) { "**" } else { "" };
        let account = split_link(link).0;
        let is_other = account == OTHER || model.is_copied() && account != own;
        let from = if is_other {
            format!(" ({account})")
        } else {
            String::new()
        };
        format!("{bold}[`{version}`]({link}){bold}{from}")
    });
    links.collect::<Vec<_>>().join(", ")
}

fn overview(publishers: &[Publisher]) -> String {
    let mut text = String::new();
    let all = || publishers.iter().flat_map(|p| &p.models);
    let with = |support: &'static str| all().filter(move |m| m.support() == support);
    let refused = || all().filter(|m| m.get("unknown_settings").is_some());
    writeln!(
        text,
        "\n**{} models from {} publishers, in {} versions:** {} models compared, {} untested, \
         {} planned.\n",
        all().count(),
        publishers.len(),
        all().map(|model| model.versions.len()).sum::<usize>(),
        with("compared").count(),
        with("untested").count(),
        with("planned").count(),
    )
    .unwrap();

    text += "## With code\n\nThe versions in bold were compared. The others were only checked \
             with a short question, or not at all.\n\n\
             | Model | Versions | Type | Support |\n|---|---|---|---|\n";
    for support in ["compared", "untested"] {
        for model in with(support) {
            let (name, kind) = (model.name(), &model.facts["type"]);
            writeln!(
                text,
                "| `{name}` | {} | `{kind}` | {support} |",
                links(model)
            )
            .unwrap();
        }
    }

    text += "\n## Refused because of a setting\n\n`llm` has code for the type, but does not \
             know these settings:\n\n| Model | Versions | Type | Settings |\n|---|---|---|---|\n";
    for model in refused() {
        let settings = list(&model.facts["unknown_settings"]).join("`, `");
        let (name, kind) = (model.name(), &model.facts["type"]);
        writeln!(
            text,
            "| `{name}` | {} | `{kind}` | `{settings}` |",
            links(model)
        )
        .unwrap();
    }

    let mut types: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for model in with("planned").filter(|m| m.get("unknown_settings").is_none()) {
        if let Some(kind) = model.get("type") {
            types.entry(kind).or_default().push(model.name());
        }
    }
    types.retain(|kind, _| MODELS.iter().all(|model| model.model_type != *kind));
    let mut types: Vec<_> = types.into_iter().collect();
    types.sort_by_key(|(kind, names)| (std::cmp::Reverse(names.len()), *kind));
    writeln!(
        text,
        "\n## Types without code\n\nThere are {}. These are used by at least four models:\n\n\
         | Type | Models | |\n|---|---|---|",
        types.len()
    )
    .unwrap();
    for (kind, names) in types.iter().filter(|(_, names)| names.len() >= 4) {
        let list = names.join("`, `");
        writeln!(text, "| `{kind}` | {} | `{list}` |", names.len()).unwrap();
    }

    text += "\n## Publishers\n\n| Publisher | Models | Newest | Added |\n|---|---|---|---|\n";
    for Publisher {
        file, name, models, ..
    } in publishers
    {
        let newest = &models[0];
        writeln!(
            text,
            "| [{name}]({file}) | {} | `{}` | {} |",
            models.len(),
            newest.name(),
            newest.facts["added"]
        )
        .unwrap();
    }
    text
}
