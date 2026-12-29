use tokenizer::Tokenizer;

/// A part of an answer
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Reasoning,
    Text,
}

/// How a model separates the parts of its answers.
pub(crate) trait Format: Send + Sync {
    /// Reads the answer to this prompt.
    fn reader(&self, prompt: &[u32]) -> Box<dyn Reader>;
}

/// Reads one answer.
pub(crate) trait Reader: Send + Sync {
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
        has_title,
        tokenizer: tokenizer.clone(),
    })
}

struct Think {
    tokens: Option<(u32, u32)>,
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

fn is_space(tokenizer: &Tokenizer, token: u32) -> bool {
    let bytes = tokenizer.token_bytes(token).unwrap_or_default();
    bytes.trim_ascii().is_empty()
}

impl Format for Think {
    fn reader(&self, prompt: &[u32]) -> Box<dyn Reader> {
        // Some templates already write `<think>` and a line break, or the title.
        let mut last = prompt.iter().rev();
        let mut last = last
            .by_ref()
            .filter(|token| !is_space(&self.tokenizer, **token));
        let last = last.nth(usize::from(self.has_title));
        let is_open = self.tokens.is_some_and(|(start, _)| last == Some(&start));
        Box::new(ThinkReader {
            tokens: self.tokens,
            has_title: self.has_title,
            tokenizer: self.tokenizer.clone(),
            state: if is_open {
                State::Reasoning
            } else {
                State::Start
            },
        })
    }
}

impl Reader for ThinkReader {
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
    fn models_without_these_tokens_have_no_reasoning() {
        let tokenizer = testing::tokenizer(&["<|user|>"]);
        let answer = "<think>Hm</think> Hi";
        let read = testing::read(&tokenizer, think, ("<|user|>", answer), &[]);
        assert_eq!(read, parts("", answer));
    }
}
