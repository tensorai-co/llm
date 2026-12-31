//! Rules for what a model may write, such as a JSON schema.
//!
//! Everything here is about bytes. The rules are a tree of [`Node`]s that can also point back,
//! so lists in lists have no limit. [`state`] follows them one byte after the other, and
//! [`tokens`] finds out which tokens may come next. Nothing here knows about models.

mod number;
mod pattern;
mod schema;
mod state;
#[cfg(test)]
mod tests;
mod tokens;

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use self::state::{DEAD, Machine, Set};
pub(crate) use self::{
    schema::{Style, Values, any_object, compile},
    tokens::Vocabulary,
};

/// The place of a node in [`Nodes`]
pub(crate) type Id = u32;

/// Bytes that a rule allows
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Bytes([u64; 4]);

impl Bytes {
    fn of(ranges: &[(u8, u8)]) -> Self {
        let mut bytes = Self::default();
        for &(first, last) in ranges {
            for byte in first..=last {
                bytes.0[usize::from(byte / 64)] |= 1 << (byte % 64);
            }
        }
        bytes
    }

    fn has(&self, byte: u8) -> bool {
        self.0[usize::from(byte / 64)] >> (byte % 64) & 1 == 1
    }
}

/// One rule
#[derive(Debug)]
enum Node {
    /// Exactly these bytes
    Text(Box<[u8]>),
    /// One byte of these
    Byte(Bytes),
    /// One after the other
    Sequence(Box<[Id]>),
    /// Any one of these. Nothing fits if there are none.
    Choice(Box<[Id]>),
    /// The same several times. The last number is `u32::MAX` if there is no limit.
    Repeat(Id, u32, u32),
    /// Another rule, which can be one that this is a part of
    Rule(Id),
    /// Everything up to this mark, and the mark
    Until(Mark),
    /// Everything that does not have this mark. It can end anywhere.
    Without(Mark),
    /// What fits to both
    Both(Id, Id),
    /// What fits to the first, but not to the second
    Except(Id, Id),
    /// Decimal numbers that are a multiple of `step / 10^decimals`
    Multiple { step: u32, decimals: u32 },
}

/// Bytes to look for
#[derive(Debug)]
struct Mark {
    bytes: Box<[u8]>,
    /// How much still fits after a wrong byte, for each number of bytes that did
    /// (Knuth, Morris and Pratt)
    back: Box<[u32]>,
}

impl Mark {
    fn new(bytes: &[u8]) -> Self {
        let mut back = vec![0u32; bytes.len() + 1];
        let mut fit = 0;
        for at in 1..bytes.len() {
            while fit > 0 && bytes[at] != bytes[fit] {
                fit = back[fit] as usize;
            }
            fit += usize::from(bytes[at] == bytes[fit]);
            back[at + 1] = fit as u32;
        }
        Self {
            bytes: bytes.into(),
            back: back.into(),
        }
    }

    /// How many bytes of the mark there are after one more byte
    fn next(&self, mut fit: usize, byte: u8) -> usize {
        while fit > 0 && self.bytes[fit] != byte {
            fit = self.back[fit] as usize;
        }
        fit + usize::from(self.bytes[fit] == byte)
    }
}

/// Collects rules.
#[derive(Debug, Default)]
pub(crate) struct Nodes {
    all: Vec<Node>,
    /// Ends of patterns where the rest of the text does not matter
    ends: Vec<Id>,
}

impl Nodes {
    fn add(&mut self, node: Node) -> Id {
        self.all.push(node);
        (self.all.len() - 1) as Id
    }

    pub fn len(&self) -> usize {
        self.all.len()
    }

    pub fn text(&mut self, text: impl AsRef<[u8]>) -> Id {
        self.add(Node::Text(text.as_ref().into()))
    }

    /// Nothing at all, which always fits
    pub fn empty(&mut self) -> Id {
        self.text("")
    }

    /// Nothing fits.
    pub fn never(&mut self) -> Id {
        self.choice([])
    }

    pub fn byte(&mut self, ranges: &[(u8, u8)]) -> Id {
        self.add(Node::Byte(Bytes::of(ranges)))
    }

    pub fn sequence(&mut self, parts: impl IntoIterator<Item = Id>) -> Id {
        self.add(Node::Sequence(parts.into_iter().collect()))
    }

    pub fn choice(&mut self, parts: impl IntoIterator<Item = Id>) -> Id {
        let parts: Vec<_> = parts.into_iter().collect();
        match parts[..] {
            [only] => only,
            _ => self.add(Node::Choice(parts.into())),
        }
    }

    pub fn repeat(&mut self, part: Id, least: u32, most: Option<u32>) -> Id {
        let most = most.unwrap_or(u32::MAX);
        if least > most {
            return self.never();
        }
        self.add(Node::Repeat(part, least, most))
    }

    pub fn optional(&mut self, part: Id) -> Id {
        self.repeat(part, 0, Some(1))
    }

    pub fn until(&mut self, mark: &[u8]) -> Id {
        self.add(Node::Until(Mark::new(mark)))
    }

    pub fn without(&mut self, mark: &[u8]) -> Id {
        self.add(Node::Without(Mark::new(mark)))
    }

    fn both(&mut self, first: Id, second: Id) -> Id {
        self.add(Node::Both(first, second))
    }

    fn except(&mut self, first: Id, second: Id) -> Id {
        self.add(Node::Except(first, second))
    }

    /// A rule that is known later. Until [`set`](Self::set), nothing fits.
    fn later(&mut self) -> Id {
        self.add(Node::Choice(Box::default()))
    }

    fn set(&mut self, later: Id, rule: Id) {
        self.all[later as usize] = Node::Rule(rule);
    }
}

/// Finished rules. Clones share what they have learned.
#[derive(Clone)]
pub(crate) struct Grammar {
    machine: Arc<Mutex<Machine>>,
    vocabulary: Arc<Vocabulary>,
}

impl Grammar {
    /// Returns nothing if no text fits to the rules.
    pub fn new(nodes: Nodes, root: Id, vocabulary: Arc<Vocabulary>) -> Option<Self> {
        let machine = Machine::new(nodes, root);
        (machine.start() != DEAD).then(|| Self {
            machine: Arc::new(Mutex::new(machine)),
            vocabulary,
        })
    }

    fn lock(&self) -> MutexGuard<'_, Machine> {
        self.machine.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn matcher(&self) -> Matcher {
        let machine = self.lock();
        Matcher {
            state: machine.start(),
            round: machine.round(),
            grammar: self.clone(),
            seen: Vec::new(),
        }
    }
}

impl std::fmt::Debug for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Grammar")
    }
}

/// Follows one answer.
#[derive(Debug, Clone)]
pub(crate) struct Matcher {
    grammar: Grammar,
    state: Set,
    /// The machine sometimes forgets its states. Then this is an old number.
    round: u32,
    /// All tokens so far
    seen: Vec<u32>,
}

impl Matcher {
    /// Takes the next token. Returns whether it was allowed.
    pub fn push(&mut self, token: u32) -> bool {
        let grammar = self.grammar.clone();
        let mut machine = grammar.lock();
        self.catch_up(&mut machine);
        self.seen.push(token);
        let bytes = grammar.vocabulary.bytes(token);
        self.state = if bytes.is_empty() {
            DEAD
        } else {
            machine.follow(self.state, bytes)
        };
        self.state != DEAD
    }

    fn catch_up(&mut self, machine: &mut Machine) {
        if self.round != machine.round() {
            self.round = machine.round();
            self.state = self.seen.iter().fold(machine.start(), |state, &token| {
                machine.follow(state, self.grammar.vocabulary.bytes(token))
            });
        }
    }

    /// Whether the answer can end here.
    pub fn can_end(&mut self) -> bool {
        let grammar = self.grammar.clone();
        let mut machine = grammar.lock();
        self.catch_up(&mut machine);
        machine.can_end(self.state)
    }

    /// Whether nothing more can follow.
    pub fn is_done(&mut self) -> bool {
        let grammar = self.grammar.clone();
        let mut machine = grammar.lock();
        self.catch_up(&mut machine);
        machine.is_done(self.state)
    }

    /// Which tokens may come next, one bit for each
    pub fn allowed(&mut self) -> Arc<[u64]> {
        let grammar = self.grammar.clone();
        let mut machine = grammar.lock();
        machine.clean();
        self.catch_up(&mut machine);
        grammar.vocabulary.allowed(&mut machine, self.state)
    }
}
