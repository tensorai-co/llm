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

struct Publisher {
    file: String,
    name: String,
    accounts: Vec<String>,
    models: Vec<Entry>,
}

/// The facts of one model, by name
type Entry = BTreeMap<String, String>;

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/publishers")
}

/// The files only use a small part of YAML: `key: value`, and one list of models.
fn read(path: &Path) -> Publisher {
    let file = path.file_name().unwrap().to_str().unwrap().to_owned();
    let mut head = Entry::new();
    let mut models: Vec<Entry> = Vec::new();
    for (number, line) in fs::read_to_string(path).unwrap().lines().enumerate() {
        if line.is_empty() || line == "models:" {
            continue;
        }
        let (entry, fact) = if let Some(fact) = line.strip_prefix("  - ") {
            models.push(Entry::new());
            (models.last_mut().unwrap(), fact)
        } else if let Some(fact) = line.strip_prefix("    ") {
            (models.last_mut().unwrap(), fact)
        } else {
            (&mut head, line)
        };
        let (key, value) = fact
            .split_once(": ")
            .unwrap_or_else(|| panic!("{file}:{}: not `key: value`", number + 1));
        let old = entry.insert(key.into(), value.into());
        assert!(old.is_none(), "{file}:{}: `{key}` twice", number + 1);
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

const KEYS: &[&str] = &[
    "name",
    "page",
    "added",
    "type",
    "parameters",
    "context",
    "experts",
    "layers",
    "weights",
    "gated",
    "support",
    "unknown_settings",
];

#[test]
fn every_fact_agrees_with_the_code() {
    let types: Vec<_> = MODELS.iter().map(|model| model.model_type).collect();
    let compared: Vec<_> = MODELS.iter().flat_map(|model| model.compared).collect();
    let mut pages = BTreeSet::new();
    for publisher in publishers() {
        let mut names = BTreeSet::new();
        for model in &publisher.models {
            let page = &model["page"];
            for key in model.keys() {
                assert!(KEYS.contains(&key.as_str()), "{page}: what is `{key}`?");
            }
            let account = page.split('/').next().unwrap();
            assert!(publisher.accounts.iter().any(|a| a == account), "{page}");
            assert!(pages.insert(page.clone()), "{page} is there twice");
            assert!(names.insert(&model["name"]), "{page}: name is there twice");
            assert!(*model["added"] >= *"2025", "{page} is too old");

            let has_code = model.get("type").is_some_and(|t| types.contains(&&**t));
            // Another version of the same weights counts, too.
            let base = page.trim_end_matches("-BF16").trim_end_matches("-bf16");
            let is_page = |url: &str| {
                let rest = url.strip_prefix(&format!("https://huggingface.co/{base}"));
                let ends = ["/", "-FP8/", "-fp8/", "-BF16/", "-bf16/"];
                rest.is_some_and(|rest| ends.iter().any(|end| rest.starts_with(end)))
            };
            let is_compared = compared.iter().any(|url| is_page(url));
            let is_refused = model.contains_key("unknown_settings");
            match &*model["support"] {
                "compared" => assert!(is_compared, "{page} was not compared"),
                "untested" => assert!(has_code && !is_compared && !is_refused, "{page}"),
                // The settings of a gated model may not be known.
                "planned" => assert!(
                    !has_code || is_refused || model.contains_key("gated"),
                    "{page}: there is code for this type"
                ),
                other => panic!("{page}: what is `{other}`?"),
            }
        }
        assert!(
            publisher
                .models
                .is_sorted_by(|a, b| a["added"] >= b["added"]),
            "{}: the newest model comes first",
            publisher.file
        );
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

fn overview(publishers: &[Publisher]) -> String {
    let mut text = String::new();
    let all = || publishers.iter().flat_map(|p| &p.models);
    let count = |support: &str| all().filter(|m| m["support"] == support).count();
    writeln!(
        text,
        "\n**{} models from {} publishers:** {} compared, {} untested, {} planned.\n",
        all().count(),
        publishers.len(),
        count("compared"),
        count("untested"),
        count("planned"),
    )
    .unwrap();

    text += "## With code\n\n| Model | Type | Support |\n|---|---|---|\n";
    for support in ["compared", "untested"] {
        for model in all().filter(|m| m["support"] == support) {
            let (name, page, kind) = (&model["name"], &model["page"], &model["type"]);
            writeln!(
                text,
                "| [{name}](https://huggingface.co/{page}) | `{kind}` | {support} |"
            )
            .unwrap();
        }
    }

    text += "\n## Refused because of a setting\n\n`llm` has code for the type, but does not \
             know these settings:\n\n| Model | Type | Settings |\n|---|---|---|\n";
    for model in all().filter(|m| m.contains_key("unknown_settings")) {
        let settings = list(&model["unknown_settings"]).join("`, `");
        let (name, page, kind) = (&model["name"], &model["page"], &model["type"]);
        writeln!(
            text,
            "| [{name}](https://huggingface.co/{page}) | `{kind}` | `{settings}` |"
        )
        .unwrap();
    }

    let mut types: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for model in all().filter(|m| m["support"] == "planned") {
        if let Some(kind) = model
            .get("type")
            .filter(|_| !model.contains_key("unknown_settings"))
        {
            types.entry(kind).or_default().push(&model["name"]);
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
        writeln!(
            text,
            "| `{kind}` | {} | {} |",
            names.len(),
            names.join(", ")
        )
        .unwrap();
    }

    text += "\n## Publishers\n\n| Publisher | Models | Newest | Added |\n|---|---|---|---|\n";
    for Publisher {
        file, name, models, ..
    } in publishers
    {
        let newest = &models[0];
        writeln!(
            text,
            "| [{name}]({file}) | {} | {} | {} |",
            models.len(),
            newest["name"],
            newest["added"]
        )
        .unwrap();
    }
    text
}
