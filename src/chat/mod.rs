//! Messages in, parts of an answer out.

mod answer;
mod format;
mod message;
mod stop;
mod tags;
mod template;

pub(crate) use answer::{Answer, Piece};
pub(crate) use format::{Format, OpenFormat, Part, Reader, TokenReader, between, tags, think};
pub use message::{Message, Messages, Role};
pub(crate) use stop::StopWords;
pub(crate) use tags::Tags;
pub(crate) use template::{Arguments, Template, json};

#[cfg(test)]
pub(crate) mod testing {
    use std::fs;

    use serde_json::json;
    use tokenizer::Tokenizer;

    /// A tokenizer with one token for each character, and these control tokens. Those with
    /// `think` can be seen, as in real models.
    pub fn tokenizer(control: &[&str]) -> Tokenizer {
        let letters = ('!'..='~').chain(['Ġ', 'Ċ']);
        let vocab = letters
            .enumerate()
            .map(|(id, char)| (char.to_string(), id.into()));
        let vocab: serde_json::Map<_, _> = vocab.collect();
        let added = control.iter().enumerate().map(|(index, token)| {
            json!({"id": vocab.len() + index, "content": token,
                "special": !token.contains("think")})
        });
        let file = json!({
            "added_tokens": added.collect::<Vec<_>>(),
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": vocab, "merges": [], "unk_token": "?"},
        });
        let config = json!({"chat_template": control.concat()});
        let folder = tempfile::tempdir().unwrap();
        fs::write(folder.path().join("tokenizer.json"), file.to_string()).unwrap();
        let path = folder.path().join("tokenizer_config.json");
        fs::write(path, config.to_string()).unwrap();
        Tokenizer::open(folder.path()).unwrap()
    }

    /// The reasoning and the text of an answer. A stop word ends it.
    pub fn read(
        tokenizer: &Tokenizer,
        format: super::OpenFormat,
        (prompt, answer): (&str, &str),
        stop: &[&str],
    ) -> (String, String) {
        let ids = |text| tokenizer.encode_prompt(text).unwrap();
        let stop = super::StopWords::new(stop.iter().map(|&word| word.into()).collect());
        let reader = format(tokenizer).reader(&ids(prompt));
        let mut answers = super::Answer::new(tokenizer, reader, stop);
        let mut pieces = Vec::new();
        let is_end = ids(answer).iter().any(|&id| answers.push(id, &mut pieces));
        if !is_end {
            answers.finish(&mut pieces);
        }
        assert!(pieces.iter().all(|(_, text)| !text.is_empty()));
        let part = |wanted| {
            let texts = pieces.iter().filter(|(part, _)| *part == wanted);
            texts.map(|(_, text)| text.as_str()).collect()
        };
        (part(super::Part::Reasoning), part(super::Part::Text))
    }
}
