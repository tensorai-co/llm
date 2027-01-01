use tokenizer::Tokenizer;

use super::{Arguments, Message, Prompt, Template, ToolStyle};

/// How much a model should think before it answers.
///
/// Many models only know on and off. For them, everything but [`None`](Self::None) is on.
/// Others know some of these levels, and get the closest one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum ReasoningEffort {
    /// It answers at once.
    None,
    /// As little as possible
    Minimal,
    /// A little
    Low,
    /// The usual amount
    Medium,
    /// A lot
    High,
    /// As much as possible
    XHigh,
}

/// What a chat template knows about reasoning, found by trying it out
#[derive(Debug, Default)]
pub(crate) struct Thinking {
    /// The value that turns it on and off
    switch: Option<&'static str>,
    /// The levels that change something, the lowest first
    levels: Vec<(ReasoningEffort, &'static str)>,
}

const LEVEL: &str = "reasoning_effort";

impl Thinking {
    pub fn find(template: &Template, tokenizer: &Tokenizer) -> Self {
        let messages = [Message::user("Hi")];
        let render = |name: &str, value: serde_json::Value| {
            let prompt = Prompt {
                messages: &messages,
                tools: &[],
                arguments: &Arguments::from([(name.to_owned(), value)]),
                style: ToolStyle::default(),
            };
            template.render(&prompt, tokenizer).ok()
        };
        let switch = ["enable_thinking", "thinking", "reasoning"]
            .into_iter()
            .find(|name| {
                let [on, off] = [true, false].map(|value| render(name, value.into()));
                on.is_some() && off.is_some() && on != off
            });
        let levels = [
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::XHigh, "xhigh"),
        ];
        // Some templates take any text, so this one has to be mentioned.
        let known = levels
            .iter()
            .filter(|(_, name)| *name != "xhigh" || template.mentions(name));
        let texts = known.filter_map(|&level| Some((level, render(LEVEL, level.1.into())?)));
        let texts: Vec<_> = texts.collect();
        let changes = texts.windows(2).any(|pair| pair[0].1 != pair[1].1);
        let levels = texts.into_iter().map(|(level, _)| level);
        Self {
            switch,
            levels: levels.filter(|_| changes).collect(),
        }
    }

    /// Whether the template says something about reasoning
    pub fn is_known(&self) -> bool {
        self.switch.is_some() || !self.levels.is_empty()
    }

    /// The values for the template. `None` if it cannot turn reasoning off.
    pub fn arguments(&self, effort: ReasoningEffort) -> Option<Arguments> {
        let mut arguments = Arguments::new();
        let is_on = effort != ReasoningEffort::None;
        match self.switch {
            Some(switch) => {
                arguments.insert(switch.into(), is_on.into());
            }
            None if !is_on => return None,
            None => {}
        }
        let mut levels = self.levels.iter();
        let level = levels
            .find(|(level, _)| *level >= effort)
            .or(self.levels.last());
        if let (true, Some((_, name))) = (is_on, level) {
            arguments.insert(LEVEL.into(), (*name).into());
        }
        Some(arguments)
    }
}
