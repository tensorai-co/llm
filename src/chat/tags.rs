use super::{Part, StopWords};

/// A piece of an answer
type Piece = (Part, String);

/// Finds the parts of an answer by tags in its text, such as `<think>`. This is for models
/// that write them as normal text, and not as tokens of their own.
pub(crate) struct Tags {
    /// Around the reasoning. A model can have several forms, and uses one of them.
    think: Vec<[String; 2]>,
    /// Around the text. Not all models have them, or always write them.
    answer: Option<[String; 2]>,
    place: Place,
    /// What was not read yet
    held: String,
    /// The end of this part
    end: StopWords,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Start,
    /// In this form
    Reasoning(usize),
    /// After the reasoning
    Between,
    /// After the tag before the text
    Opened,
    Text,
    End,
}

impl Tags {
    /// With `is_open`, the answer already starts with reasoning.
    /// This is then the first form.
    pub fn new(
        think: impl Into<Vec<[String; 2]>>,
        answer: Option<[String; 2]>,
        is_open: bool,
    ) -> Self {
        let mut tags = Self {
            think: think.into(),
            answer,
            place: Place::Start,
            held: String::new(),
            end: StopWords::default(),
        };
        if is_open {
            tags.go(Place::Reasoning(0));
        }
        tags
    }

    fn go(&mut self, place: Place) {
        let words = match (place, &self.answer) {
            (Place::Reasoning(form), _) => vec![self.think[form][1].clone()],
            // The line break belongs to the tag.
            (Place::Opened, Some([_, end])) => vec![format!("\n{end}"), end.clone()],
            (Place::Opened, None) | (Place::Start | Place::Between | Place::End, _) => vec![],
            // It keeps the end from before, if there is one.
            (Place::Text, _) => {
                self.place = place;
                return;
            }
        };
        self.end = StopWords::new(words);
        self.place = place;
    }

    /// Adds more text. It does not matter how it is split.
    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        self.held.push_str(text);
        let mut pieces = Vec::new();
        while self.step(&mut pieces) {}
        pieces
    }

    /// Returns whether there could be more to read.
    fn step(&mut self, pieces: &mut Vec<Piece>) -> bool {
        let next = match self.place {
            Place::Start | Place::Between => return self.find_start(),
            Place::Opened => {
                self.held = self.held.trim_start().into();
                if self.held.is_empty() {
                    return false;
                }
                self.go(Place::Text);
                return true;
            }
            Place::End => {
                self.held.clear();
                return false;
            }
            Place::Reasoning(_) => Place::Between,
            Place::Text => Place::End,
        };
        let (text, is_end) = self.end.push(&std::mem::take(&mut self.held));
        pieces.push((self.part(), text));
        if is_end {
            self.held = self.end.after();
            self.go(next);
        }
        is_end
    }

    /// Finds the tag before a part. Any other text is already the answer.
    fn find_start(&mut self) -> bool {
        let forms = self.think.iter().enumerate();
        let forms = forms.filter(|_| self.place == Place::Start);
        let think = forms.map(|(form, [start, _])| (start, Place::Reasoning(form)));
        let answer = self.answer.iter().map(|[start, _]| (start, Place::Opened));
        let starts: Vec<_> = think.chain(answer).collect();
        let text = self.held.trim_start();
        let found = starts
            .iter()
            .find_map(|&(start, next)| Some((text.strip_prefix(start.as_str())?, next)));
        if let Some((rest, next)) = found {
            self.held = rest.into();
            self.go(next);
            return true;
        }
        if starts.iter().any(|(start, _)| start.starts_with(text)) {
            return false;
        }
        self.go(Place::Text);
        true
    }

    /// The rest, when no more text comes.
    pub fn finish(&mut self) -> Piece {
        let text = std::mem::take(&mut self.held) + &self.end.finish();
        (self.part(), text)
    }

    fn part(&self) -> Part {
        match self.place {
            Place::Reasoning(_) => Part::Reasoning,
            _ => Part::Text,
        }
    }
}
