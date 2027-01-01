use tokenizer::Tokenizer;

use super::{Answers, Tags, Text, mark, marks, some_space, until};
use crate::{
    Result,
    grammar::{Id, Nodes},
};

/// A part of an answer
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Reasoning,
    Text,
    /// A message for a tool
    Call,
}

/// How a model separates the parts of its answers.
pub(crate) trait Format: Send + Sync {
    /// Reads the answer to this prompt.
    fn reader(&self, prompt: &[u32]) -> Reader;

    /// The rules for the whole answer to this prompt. Reasoning is free, and `answers` are for
    /// what comes after it.
    fn rules(&self, prompt: &[u32], nodes: &mut Nodes, answers: &Answers) -> Result<Id>;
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

    /// Who the current message is for, if it is a call and its header says so
    fn tool(&self) -> Option<&str> {
        None
    }

    /// A call begins with the next token, whatever comes before it.
    fn call(&mut self) {}
}

/// Finds the tokens of a format. They are looked up only once for each model.
pub(crate) type OpenFormat = fn(&Tokenizer) -> Box<dyn Format>;

/// `<think>` and `</think>` around the reasoning, as in Qwen3 and DeepSeek-R1. Models without
/// these tokens can still write them as text.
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
        text: None,
        tokenizer: tokenizer.clone(),
    })
}

/// The same for models that also have tokens around the text.
pub(crate) fn between_with_text(
    tokenizer: &Tokenizer,
    [start, end]: [&str; 2],
    text: [&'static str; 2],
) -> Box<dyn Format> {
    let id = |token| tokenizer.token_to_id(token);
    Box::new(Think {
        tokens: id(start).zip(id(end)),
        marks: [start, end].map(str::to_owned),
        has_title: false,
        text: Some(text),
        tokenizer: tokenizer.clone(),
    })
}

/// The same for models with several pairs of tokens. The prompt has already begun one of them.
pub(crate) fn between_any(tokenizer: &Tokenizer, pairs: &[[&str; 2]]) -> Box<dyn Format> {
    let starts = pairs.iter().map(|[start, _]| (*start).to_owned());
    let pairs = pairs.iter().map(|&marks| between(tokenizer, marks, false));
    Box::new(AnyThink {
        starts: starts.collect(),
        pairs: pairs.collect(),
        tokenizer: tokenizer.clone(),
    })
}

/// The same for models that have only one of these pairs, which is the first one that the
/// tokenizer knows.
pub(crate) fn between_first(tokenizer: &Tokenizer, pairs: &[[&str; 2]]) -> Box<dyn Format> {
    let is_known = |pair: &&[&str; 2]| tokenizer.token_to_id(pair[0]).is_some();
    let pair = pairs.iter().find(is_known).unwrap_or(&pairs[0]);
    between(tokenizer, *pair, false)
}

struct AnyThink {
    starts: Vec<String>,
    pairs: Vec<Box<dyn Format>>,
    tokenizer: Tokenizer,
}

impl AnyThink {
    fn pair(&self, prompt: &[u32]) -> &dyn Format {
        let is_open = |start: &String| ends_with(&self.tokenizer, prompt, start);
        let open = self.starts.iter().position(is_open);
        &*self.pairs[open.unwrap_or(0)]
    }
}

impl Format for AnyThink {
    fn reader(&self, prompt: &[u32]) -> Reader {
        self.pair(prompt).reader(prompt)
    }

    fn rules(&self, prompt: &[u32], nodes: &mut Nodes, answers: &Answers) -> Result<Id> {
        self.pair(prompt).rules(prompt, nodes, answers)
    }
}

struct Think {
    tokens: Option<(u32, u32)>,
    /// What these tokens say. Some models write them as normal text.
    marks: [String; 2],
    has_title: bool,
    /// The tokens around the text, if there are any
    text: Option<[&'static str; 2]>,
    tokenizer: Tokenizer,
}

struct ThinkReader {
    tokens: Option<(u32, u32)>,
    /// The tokens around the text. They are not a part of it.
    text: Vec<u32>,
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

/// The same for models that only sometimes write such tags, in one of several forms. They are
/// free to leave them out.
pub(crate) fn some_tags(think: &[[&str; 2]], answer: [&str; 2]) -> Box<dyn Format> {
    let think = think.iter().map(|tags| tags.map(str::to_owned));
    Box::new(SomeInText {
        think: think.collect(),
        answer: answer.map(str::to_owned),
    })
}

struct SomeInText {
    think: Vec<[String; 2]>,
    answer: [String; 2],
}

impl Format for SomeInText {
    fn reader(&self, _: &[u32]) -> Reader {
        let answer = Some(self.answer.clone());
        Reader::Text(Tags::new(self.think.clone(), answer, false))
    }

    fn rules(&self, _: &[u32], nodes: &mut Nodes, answers: &Answers) -> Result<Id> {
        Ok(answers.whole(nodes))
    }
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
        Reader::Text(Tags::new([self.think.clone()], answer, is_open))
    }

    fn rules(&self, prompt: &[u32], nodes: &mut Nodes, answers: &Answers) -> Result<Id> {
        let tokenizer = &self.tokenizer;
        let mut parts = Vec::new();
        // The tags are only around a text.
        if let Some(text) = answers.text {
            let only = Answers {
                text: Some(text),
                calls: None,
                tools: Vec::new(),
                is_parallel: false,
            };
            let text = match text {
                Text::Any => nodes.without(&marks(tokenizer, &self.answer[1])?),
                Text::Rule(_) => only.whole(nodes),
            };
            let [start, end] = &self.answer;
            let (start, end) = (mark(tokenizer, nodes, start)?, mark(tokenizer, nodes, end)?);
            let space = some_space(nodes);
            parts.push(nodes.sequence([start, space, text, space, end]));
        }
        if let Some((start, rest)) = &answers.calls {
            let start = nodes.text(start);
            parts.push(nodes.sequence([start, *rest]));
        }
        let answer = nodes.choice(parts);
        after_reasoning(tokenizer, prompt, nodes, &self.think, answer)
    }
}

/// Reasoning between two marks, and then the answer
fn after_reasoning(
    tokenizer: &Tokenizer,
    prompt: &[u32],
    nodes: &mut Nodes,
    [start, end]: &[String; 2],
    answer: Id,
) -> Result<Id> {
    let rest = until(tokenizer, nodes, end)?;
    let space = some_space(nodes);
    let rest = nodes.sequence([rest, space, answer]);
    if ends_with(tokenizer, prompt, start) {
        return Ok(rest);
    }
    if ends_with(tokenizer, prompt, end) {
        return Ok(nodes.sequence([space, answer]));
    }
    let start = mark(tokenizer, nodes, start)?;
    let with_reasoning = nodes.sequence([space, start, rest]);
    Ok(nodes.choice([answer, with_reasoning]))
}

impl Think {
    /// Whether the prompt has already begun the reasoning
    fn is_open(&self, prompt: &[u32]) -> bool {
        // Some templates already write `<think>` and a line break, or the title.
        let is_space = |token: &&u32| is_space(&self.tokenizer, **token);
        let mut last = prompt.iter().rev().filter(|token| !is_space(token));
        let last = last.nth(usize::from(self.has_title));
        self.tokens.is_some_and(|(start, _)| last == Some(&start))
    }
}

impl Format for Think {
    fn reader(&self, prompt: &[u32]) -> Reader {
        if self.tokens.is_none() {
            let is_open = ends_with(&self.tokenizer, prompt, &self.marks[0]);
            return Reader::Text(Tags::new([self.marks.clone()], None, is_open));
        }
        let text = self.text.iter().flatten();
        Reader::Tokens(Box::new(ThinkReader {
            tokens: self.tokens,
            text: text
                .filter_map(|mark| self.tokenizer.token_to_id(mark))
                .collect(),
            has_title: self.has_title,
            tokenizer: self.tokenizer.clone(),
            state: if self.is_open(prompt) {
                State::Reasoning
            } else {
                State::Start
            },
        }))
    }

    fn rules(&self, prompt: &[u32], nodes: &mut Nodes, answers: &Answers) -> Result<Id> {
        let answer = match (self.text, answers.text) {
            (Some([start, end]), Some(Text::Rule(text))) => {
                let start = mark(&self.tokenizer, nodes, start)?;
                let end = mark(&self.tokenizer, nodes, end)?;
                let text = Some(Text::Rule(nodes.sequence([start, text, end])));
                answers.with_text(text).whole(nodes)
            }
            _ => answers.whole(nodes),
        };
        // Without control tokens, the model does not use the marks.
        let is_control = |id| self.tokenizer.is_control(id);
        let can_reason = |(start, end)| is_control(start) && is_control(end);
        if !self.tokens.is_some_and(can_reason)
            && !ends_with(&self.tokenizer, prompt, &self.marks[0])
        {
            return Ok(answer);
        }
        if self.is_open(prompt) {
            let reasoning = until(&self.tokenizer, nodes, &self.marks[1])?;
            let space = some_space(nodes);
            return Ok(nodes.sequence([reasoning, space, answer]));
        }
        after_reasoning(&self.tokenizer, prompt, nodes, &self.marks, answer)
    }
}

impl TokenReader for ThinkReader {
    fn call(&mut self) {
        // Some models do not end their reasoning before it.
        self.state = State::Text;
    }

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
            _ if self.text.contains(&token) => {
                self.state = State::Text;
                None
            }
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
    fn marks_around_the_text_are_not_part_of_it() {
        let tokenizer = testing::tokenizer(&["<think>", "</think>", "<thinktext>", "</thinktext>"]);
        let open = |tokenizer: &Tokenizer| {
            let text = ["<thinktext>", "</thinktext>"];
            between_with_text(tokenizer, ["<think>", "</think>"], text)
        };
        let read = |answer| testing::read(&tokenizer, open, ("", answer), &[]);
        let answer = "<think>Easy.</think><thinktext>Hello!</thinktext>";
        assert_eq!(read(answer), parts("Easy.", "Hello!"));
        assert_eq!(read("<thinktext>Hi</thinktext>"), parts("", "Hi"));
        assert_eq!(read("Hi"), parts("", "Hi"));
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
    fn the_start_of_the_reasoning_can_be_text() {
        // As in MiMo and MiniCPM4.1
        let tokenizer = testing::tokenizer(&["<user>"]);
        let read = |answer| testing::read(&tokenizer, think, ("<user>Hi", answer), &[]);
        assert_eq!(read("<think>\nHm.</think>\nYes."), parts("Hm.", "Yes."));
        assert_eq!(read("Yes. <think>"), parts("", "Yes. <think>"));
    }

    #[test]
    fn tags_can_have_several_forms() {
        // As in Granite 3.3, and in Granite 3.2
        const FORMS: [[&str; 2]; 2] = [
            ["<think>", "</think>"],
            ["Here is my thought process:", "Here is my response:"],
        ];
        let open = |_: &Tokenizer| some_tags(&FORMS, ["<response>", "</response>"]);
        let tokenizer = testing::tokenizer(&["<user>"]);
        let read = |answer| testing::read(&tokenizer, open, ("<user>Hi", answer), &[]);
        let answer = "<think>Hm.</think>\n<response>Yes.</response>";
        assert_eq!(read(answer), parts("Hm.", "Yes."));
        let answer = "Here is my thought process:\nHm.\n\nHere is my response:\nYes.";
        assert_eq!(read(answer), parts("Hm.", "Yes."));
        assert_eq!(read("Here is my answer."), parts("", "Here is my answer."));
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
}
