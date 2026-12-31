use tokenizer::Tokenizer;

use super::Tags;

/// A part of an answer
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Reasoning,
    Text,
}

/// How a model separates the parts of its answers.
pub(crate) trait Format: Send + Sync {
    /// Reads the answer to this prompt.
    fn reader(&self, prompt: &[u32]) -> Reader;
}

/// Finds the parts of one answer.
pub(crate) enum Reader {
    /// By tokens that are only for this
    Tokens(Box<dyn TokenReader>),
    /// By tags in the text
    Text(Tags),
}

pub(crate) trait TokenReader: Send + Sync {
    /// Which part the next token belongs to. `None` for those between the parts.
    fn read(&mut self, token: u32) -> Option<Part>;
}

/// Finds the tokens of a format. They are looked up only once for each model.
pub(crate) type OpenFormat = fn(&Tokenizer) -> Box<dyn Format>;

/// `<think>` and `</think>` around the reasoning, as in Qwen3 and DeepSeek-R1. Models
/// without these tokens have no reasoning.
pub(crate) fn think(tokenizer: &Tokenizer) -> Box<dyn Format> {
    between(tokenizer, ["<think>", "</think>"], false)
}

/// The same for models with other tokens around the reasoning. With `has_title`, it
/// starts with a line that only says that it is reasoning.
pub(crate) fn between(
    tokenizer: &Tokenizer,
    [start, end]: [&str; 2],
    has_title: bool,
) -> Box<dyn Format> {
    let id = |token| tokenizer.token_to_id(token);
    Box::new(Think {
        tokens: id(start).zip(id(end)),
        marks: [start, end].map(str::to_owned),
        has_title,
        tokenizer: tokenizer.clone(),
    })
}

struct Think {
    tokens: Option<(u32, u32)>,
    /// What these tokens say. Some models write them as normal text.
    marks: [String; 2],
    has_title: bool,
    tokenizer: Tokenizer,
}

struct ThinkReader {
    tokens: Option<(u32, u32)>,
    has_title: bool,
    tokenizer: Tokenizer,
    state: State,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Nothing but spaces so far
    Start,
    /// The line before the reasoning
    Title,
    Reasoning,
    Text,
}

/// Whether a token is nothing but spaces and line breaks.
fn is_space(tokenizer: &Tokenizer, token: u32) -> bool {
    let bytes = tokenizer.token_bytes(token).unwrap_or_default();
    bytes.trim_ascii().is_empty()
}

/// Whether a prompt ends with this tag, in any number of tokens.
fn ends_with(tokenizer: &Tokenizer, prompt: &[u32], tag: &str) -> bool {
    // No token is empty, and some space can follow.
    let last = &prompt[prompt.len().saturating_sub(2 * tag.len())..];
    let bytes = last.iter().filter_map(|&id| tokenizer.token_bytes(id));
    let bytes: Vec<_> = bytes.flat_map(|bytes| bytes.to_vec()).collect();
    bytes.trim_ascii_end().ends_with(tag.as_bytes())
}

/// Tags in the text around the reasoning, and around the answer after it.
pub(crate) fn tags(tokenizer: &Tokenizer, think: [&str; 2], answer: [&str; 2]) -> Box<dyn Format> {
    Box::new(InText {
        think: think.map(str::to_owned),
        answer: answer.map(str::to_owned),
        tokenizer: tokenizer.clone(),
    })
}

struct InText {
    think: [String; 2],
    answer: [String; 2],
    tokenizer: Tokenizer,
}

impl Format for InText {
    fn reader(&self, prompt: &[u32]) -> Reader {
        let is_open = ends_with(&self.tokenizer, prompt, &self.think[0]);
        let answer = Some(self.answer.clone());
        Reader::Text(Tags::new(self.think.clone(), answer, is_open))
    }
}

impl Format for Think {
    fn reader(&self, prompt: &[u32]) -> Reader {
        if self.tokens.is_none() && ends_with(&self.tokenizer, prompt, &self.marks[0]) {
            return Reader::Text(Tags::new(self.marks.clone(), None, true));
        }
        // Some templates already write `<think>` and a line break, or the title.
        let mut last = prompt.iter().rev();
        let mut last = last
            .by_ref()
            .filter(|token| !is_space(&self.tokenizer, **token));
        let last = last.nth(usize::from(self.has_title));
        let is_open = self.tokens.is_some_and(|(start, _)| last == Some(&start));
        Reader::Tokens(Box::new(ThinkReader {
            tokens: self.tokens,
            has_title: self.has_title,
            tokenizer: self.tokenizer.clone(),
            state: if is_open {
                State::Reasoning
            } else {
                State::Start
            },
        }))
    }
}

impl TokenReader for ThinkReader {
    fn read(&mut self, token: u32) -> Option<Part> {
        // Anywhere else, the model only writes about these tokens.
        match (self.state, self.tokens) {
            (State::Start, Some((start, _))) if token == start => {
                self.state = if self.has_title {
                    State::Title
                } else {
                    State::Reasoning
                };
                None
            }
            (State::Title, tokens) if tokens.is_none_or(|(_, end)| token != end) => {
                let bytes = self.tokenizer.token_bytes(token).unwrap_or_default();
                if bytes.contains(&b'\n') {
                    self.state = State::Reasoning;
                }
                None
            }
            (State::Reasoning | State::Title, Some((_, end))) if token == end => {
                self.state = State::Text;
                None
            }
            (State::Reasoning, _) => Some(Part::Reasoning),
            (State::Start, Some(_)) if is_space(&self.tokenizer, token) => Some(Part::Text),
            _ => {
                self.state = State::Text;
                Some(Part::Text)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::testing;

    const TOKENS: [&str; 4] = ["<|user|>", "<|model|>", "<think>", "</think>"];

    fn read(prompt: &str, answer: &str) -> (String, String) {
        testing::read(&testing::tokenizer(&TOKENS), think, (prompt, answer), &[])
    }

    fn parts(reasoning: &str, text: &str) -> (String, String) {
        (reasoning.into(), text.into())
    }

    #[test]
    fn separates_reasoning() {
        let prompt = "<|user|>Hi<|model|>";
        let answer = "<think>\nA greeting.\n\nEasy.\n</think>\n\nHello! \n";
        let expected = parts("A greeting.\n\nEasy.", "Hello! \n");
        assert_eq!(read(prompt, answer), expected);
        // Without reasoning, nothing is left out.
        assert_eq!(read(prompt, " Hello!"), parts("", " Hello!"));
        assert_eq!(read(prompt, "<think>\n\n</think>\n\nHi"), parts("", "Hi"));
        // It had no time to answer.
        assert_eq!(read(prompt, "<think>\nA gree"), parts("A gree", ""));
    }

    #[test]
    fn the_prompt_can_begin_the_reasoning() {
        let answer = "Easy.\n</think>\nHello!";
        let expected = parts("Easy.", "Hello!");
        assert_eq!(read("<|user|>Hi<|model|><think>\n", answer), expected);
        // The prompt can also turn it off.
        let prompt = "<|user|>Hi<|model|><think>\n\n</think>\n\n";
        assert_eq!(read(prompt, "Hello!"), parts("", "Hello!"));
    }

    #[test]
    fn the_reasoning_can_have_a_title() {
        let tokens = ["<|turn>", "<|channel>", "<channel|>"];
        let open = |tokenizer: &Tokenizer| between(tokenizer, ["<|channel>", "<channel|>"], true);
        let tokenizer = testing::tokenizer(&tokens);
        let read = |prompt, answer| testing::read(&tokenizer, open, (prompt, answer), &[]);
        let answer = "<|channel>x\nEasy.\n<channel|>Hello!";
        assert_eq!(read("<|turn>\n", answer), parts("Easy.", "Hello!"));
        assert_eq!(
            read("<|turn>\n", "<|channel>x\n<channel|>Hi"),
            parts("", "Hi")
        );
        assert_eq!(read("<|turn>\n", "<|channel><channel|>Hi"), parts("", "Hi"));
        assert_eq!(read("<|turn>\n", "x\nHi"), parts("", "x\nHi"));
        let prompt = "<|turn>\n<|channel>x\n";
        assert_eq!(read(prompt, "Easy.<channel|>Hi"), parts("Easy.", "Hi"));
    }

    #[test]
    fn the_answer_can_be_about_these_tokens() {
        let answer = "Put it between <think> and </think>.";
        assert_eq!(read("<|model|>", answer), parts("", answer));
        let thinks = "<think>Use <think>.</think>Between <think> and </think>.";
        let expected = parts("Use <think>.", "Between <think> and </think>.");
        assert_eq!(read("<|model|>", thinks), expected);
    }

    #[test]
    fn stop_words_do_not_count_in_reasoning() {
        let tokenizer = testing::tokenizer(&TOKENS);
        let answer = "<think>One. Two.</think>Three. Four. Five.";
        let answer = testing::read(&tokenizer, think, ("", answer), &[" T", ". F"]);
        assert_eq!(answer, parts("One. Two.", "Three"));
    }

    #[test]
    fn the_end_of_the_reasoning_can_be_text() {
        // As in Nemotron Nano 2, which has no tokens for this
        let tokenizer = testing::tokenizer(&["<|user|>", "<|model|>"]);
        let read = |prompt, answer| testing::read(&tokenizer, think, (prompt, answer), &[]);
        let open = "<|user|>Hi<|model|><think>\n";
        let answer = "Is 1 < 2? </yes>\n</think>\n\nHello! </think>";
        let expected = parts("Is 1 < 2? </yes>", "Hello! </think>");
        assert_eq!(read(open, answer), expected);
        assert_eq!(read(open, "Hm </thi"), parts("Hm </thi", ""));
        let closed = "<|user|>Hi<|model|><think></think>";
        assert_eq!(read(closed, "Hello!"), parts("", "Hello!"));
    }

    #[test]
    fn both_parts_can_have_tags_in_the_text() {
        // As in Hunyuan
        let open = |tokenizer: &Tokenizer| {
            tags(
                tokenizer,
                ["<think>", "</think>"],
                ["<answer>", "</answer>"],
            )
        };
        // In some of its models, these are tokens, but they have text.
        for tokens in [&["<user>"][..], &["<user>", "<think>", "</think>"]] {
            let tokenizer = testing::tokenizer(tokens);
            let read = |prompt, answer| testing::read(&tokenizer, open, (prompt, answer), &[]);
            let answer = "<think>\nEasy.\n</think>\n<answer>\nHello!\nBye.\n</answer>\n";
            assert_eq!(read("<user>Hi", answer), parts("Easy.", "Hello!\nBye."));
            let closed = "<user>Hi<think>\n\n</think>\n";
            let answer = "<answer>\nIs 1 < 2?\n\n</b></answer>";
            assert_eq!(read(closed, answer), parts("", "Is 1 < 2?\n\n</b>"));
            assert_eq!(read(closed, "Hello! <think>"), parts("", "Hello! <think>"));
            let answer = "Easy.</think><answer>Hello!";
            assert_eq!(read("Hi<think>\n", answer), parts("Easy.", "Hello!"));
            // It had no time for the rest.
            assert_eq!(read("Hi", "<think>Hm </thi"), parts("Hm </thi", ""));
            assert_eq!(read("Hi", "<think></think><ans"), parts("", "<ans"));
            assert_eq!(read("Hi", "<answer>Hello!</ans"), parts("", "Hello!</ans"));
        }
        let tokenizer = testing::tokenizer(&[]);
        let answer = "<think>One. Two.</think><answer>Three. Four.</answer>";
        let answer = testing::read(&tokenizer, open, ("", answer), &[" T", ". F"]);
        assert_eq!(answer, parts("One. Two.", "Three"));
    }

    #[test]
    fn models_without_these_tokens_have_no_reasoning() {
        let tokenizer = testing::tokenizer(&["<|user|>"]);
        let answer = "<think>Hm</think> Hi";
        let read = testing::read(&tokenizer, think, ("<|user|>", answer), &[]);
        assert_eq!(read, parts("", answer));
    }
}
