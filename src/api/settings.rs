use std::path::Path;

use serde_json::Value;

use crate::{Error, Result, chat};

/// How the publisher recommends to choose tokens, from `generation_config.json`
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Settings {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
}

const FILE: &str = "generation_config.json";

/// Settings that change the result, and what they are when they do nothing
const UNSUPPORTED: &[(&str, f64)] = &[
    ("no_repeat_ngram_size", 0.0),
    ("typical_p", 1.0),
    ("epsilon_cutoff", 0.0),
    ("eta_cutoff", 0.0),
];

impl Settings {
    pub fn open(folder: &Path) -> Result<Self> {
        Self::read(&chat::read_json(folder, FILE)?)
    }

    fn read(file: &Value) -> Result<Self> {
        for (name, neutral) in UNSUPPORTED {
            if number(file, name)?.is_some_and(|value| value != *neutral) {
                let message = format!("{FILE}: `{name}` is not supported");
                return Err(Error::Settings(message));
            }
        }
        // This one counts without `do_sample` too.
        let repetition_penalty = number(file, "repetition_penalty")?.unwrap_or(1.0) as f32;
        if file["do_sample"] != true {
            return Ok(Self {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty,
            });
        }
        Ok(Self {
            temperature: number(file, "temperature")?.unwrap_or(1.0) as f32,
            top_k: number(file, "top_k")?.unwrap_or(0.0) as usize,
            top_p: number(file, "top_p")?.unwrap_or(1.0) as f32,
            min_p: number(file, "min_p")?.unwrap_or(0.0) as f32,
            repetition_penalty,
        })
    }
}

fn number(file: &Value, name: &str) -> Result<Option<f64>> {
    match &file[name] {
        Value::Null => Ok(None),
        value => value.as_f64().map(Some).ok_or_else(|| {
            let message = format!("{FILE}: `{name}` has to be a number, not {value}");
            Error::Settings(message)
        }),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn takes_the_recommended_settings() {
        let read = |file| Settings::read(&file);
        let settings = |temperature, top_k, top_p| Settings {
            temperature,
            top_k,
            top_p,
            min_p: 0.0,
            repetition_penalty: 1.0,
        };
        let qwen = json!({"do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95});
        assert_eq!(read(qwen).unwrap(), settings(0.6, 20, 0.95));
        let gpt_oss = json!({"do_sample": true, "eos_token_id": [200002]});
        assert_eq!(read(gpt_oss).unwrap(), settings(1.0, 0, 1.0));
        // Transformers ignores the others without `do_sample`.
        let greedy = json!({"temperature": 0.7, "repetition_penalty": 1.0});
        assert_eq!(read(greedy).unwrap(), settings(0.0, 0, 1.0));
        assert_eq!(read(Value::Null).unwrap(), settings(0.0, 0, 1.0));
        let penalty = read(json!({"repetition_penalty": 1.1})).unwrap();
        assert_eq!(penalty.repetition_penalty, 1.1);
        let lfm = read(json!({"do_sample": true, "temperature": 0.3, "min_p": 0.15}));
        assert_eq!(lfm.unwrap().min_p, 0.15);
        assert!(read(json!({"typical_p": 0.5})).is_err());
        assert!(read(json!({"do_sample": true, "top_p": "high"})).is_err());
    }
}
