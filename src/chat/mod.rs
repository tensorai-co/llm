//! Messages in, parts of an answer out.

mod answer;
mod answers;
mod calls;
mod effort;
mod format;
mod message;
mod messages;
mod stop;
mod tags;
mod template;
mod tool;

pub(crate) use answer::{Answer, Piece};
pub(crate) use answers::{Answers, Text, mark, some_space, until};
pub(crate) use calls::{Calls, ToolUse, Writing, marks};
pub use effort::ReasoningEffort;
pub(crate) use effort::Thinking;
pub(crate) use format::{
    Format, OpenFormat, Part, Reader, TokenReader, between, between_any, between_first,
    between_with_text, some_tags, tags, think,
};
pub use message::{Content, Message, Messages, Role};
pub(crate) use messages::{CallHeader, Headers, messages};
pub(crate) use stop::StopWords;
pub(crate) use tags::Tags;
pub(crate) use template::{Arguments, Prompt, Template, ToolStyle, read_json};
#[cfg(feature = "schemars")]
pub(crate) use tool::schema_of;
pub use tool::{Tool, ToolCall, ToolChoice};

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
        let (mut reasoning, mut text) = (String::new(), String::new());
        for piece in &pieces {
            let (all, piece) = match piece {
                super::Piece::Reasoning(piece) => (&mut reasoning, piece),
                super::Piece::Text(piece) => (&mut text, piece),
                super::Piece::Call(_) => panic!("nobody asked for calls"),
            };
            assert!(!piece.is_empty());
            all.push_str(piece);
        }
        (reasoning, text)
    }
}
