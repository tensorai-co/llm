use std::{
    collections::{HashMap, HashSet, VecDeque},
    ops::RangeInclusive,
    sync::Arc,
};

use super::{Id, Node, Nodes, tokens::is_plain};

/// All places in the rules where the text could be, as the number of a list in [`Machine`]
pub(super) type Set = u32;

/// No place is left, so the text does not fit.
pub(super) const DEAD: Set = 0;
/// The transition is not known yet.
const UNKNOWN: Set = u32::MAX;
/// Below all frames. Who gets here is at the end.
const END: u32 = 0;
/// More states than this are forgotten.
const MOST_SETS: usize = if cfg!(test) { 4_000 } else { 40_000 };
/// More bytes of masks than this, too
const MOST_MASKS: usize = 48 << 20;
/// How many states to look through before believing that there is a way to the end, for one
/// search and for all
const MOST_SEARCHED: usize = if cfg!(test) { 1_000 } else { 5_000 };
const MOST_SEARCHED_IN_ALL: usize = 4 * MOST_SEARCHED;

/// Where the text is in one rule, and what comes after this rule
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Frame {
    node: Id,
    /// What this means depends on the rule.
    at: u32,
    next: u32,
}

/// What is left to do to find the next places
enum Go {
    /// Into a rule, with what comes after it
    Enter(Id, u32),
    /// On after a rule has ended
    Leave(u32),
}

/// Follows the rules. It keeps every state that it has seen, so the next time is fast.
pub(super) struct Machine {
    nodes: Nodes,
    /// Whether there is a text that fits to each node
    is_possible: Vec<bool>,
    root: Id,
    start: Set,
    round: u32,
    frames: Vec<Frame>,
    known_frames: HashMap<Frame, u32>,
    /// Each one is sorted.
    sets: Vec<Box<[u32]>>,
    known_sets: HashMap<Box<[u32]>, Set>,
    steps: Vec<[Set; 256]>,
    /// The states inside of `Both` and `Except`
    pairs: Vec<(Set, Set)>,
    known_pairs: HashMap<(Set, Set), u32>,
    /// Whether there is a way to the end, for a node and a pair
    can_finish: HashMap<(Id, u32), bool>,
    searched: usize,
    /// States where everything fits, by one of their frames. More places make no difference.
    everything: HashMap<u32, Box<[u32]>>,
    masks: HashMap<Set, Arc<[u64]>>,
    after_plain: HashMap<Set, Option<Set>>,
}

impl Machine {
    pub fn new(nodes: Nodes, root: Id) -> Self {
        let mut machine = Self {
            is_possible: vec![true; nodes.len()],
            nodes,
            root,
            start: DEAD,
            round: 0,
            frames: Vec::new(),
            known_frames: HashMap::new(),
            sets: Vec::new(),
            known_sets: HashMap::new(),
            steps: Vec::new(),
            pairs: Vec::new(),
            known_pairs: HashMap::new(),
            can_finish: HashMap::new(),
            searched: 0,
            everything: HashMap::new(),
            masks: HashMap::new(),
            after_plain: HashMap::new(),
        };
        machine.reset();
        machine.find_possible();
        machine.reset();
        machine.start = machine.enter_all(root);
        machine
    }

    fn reset(&mut self) {
        self.frames.clear();
        self.known_frames.clear();
        self.sets.clear();
        self.known_sets.clear();
        self.steps.clear();
        self.pairs.clear();
        self.known_pairs.clear();
        self.can_finish.clear();
        self.everything.clear();
        self.masks.clear();
        self.after_plain.clear();
        // The first ones are `END` and `DEAD`.
        self.frames.push(Frame {
            node: 0,
            at: 0,
            next: 0,
        });
        self.set(Vec::new());
        for at in 0..self.nodes.ends.len() {
            let set = self.enter_all(self.nodes.ends[at]);
            let frames = self.sets[set as usize].clone();
            if let Some(&last) = frames.last() {
                self.everything.insert(last, frames);
            }
        }
    }

    /// Finds rules that no text can fit to. What needs them is one, too.
    fn find_possible(&mut self) {
        let mut possible = vec![false; self.nodes.len()];
        loop {
            let mut has_changed = false;
            for id in 0..possible.len() {
                if possible[id] {
                    continue;
                }
                let is = |id: &Id| possible[*id as usize];
                let found = match &self.nodes.all[id] {
                    Node::Text(_) | Node::Until(_) | Node::Without(_) | Node::Multiple { .. } => {
                        true
                    }
                    Node::Byte(bytes) => bytes.0 != [0; 4],
                    Node::Sequence(parts) => parts.iter().all(is),
                    Node::Choice(parts) => parts.iter().any(is),
                    Node::Repeat(part, least, _) => *least == 0 || is(part),
                    Node::Rule(rule) => is(rule),
                    Node::Both(first, second) => is(first) && is(second),
                    Node::Except(first, _) => is(first),
                };
                possible[id] = found;
                has_changed |= found;
            }
            if !has_changed {
                break;
            }
        }
        self.is_possible = possible;
        // These can only be tried, and this can make more rules impossible.
        let mut is_final = true;
        for id in 0..self.nodes.len() {
            let is_pair = matches!(self.nodes.all[id], Node::Both(..) | Node::Except(..));
            if is_pair && self.is_possible[id] && self.enter_all(id as Id) == DEAD {
                self.nodes.all[id] = Node::Choice(Box::default());
                is_final = false;
            }
        }
        if !is_final {
            self.reset();
            self.find_possible();
        }
    }

    pub fn start(&self) -> Set {
        self.start
    }

    /// Changes when all states were forgotten.
    pub fn round(&self) -> u32 {
        self.round
    }

    /// Forgets everything if it is too much.
    pub fn clean(&mut self) {
        let mask = self
            .masks
            .values()
            .next()
            .map_or(0, |mask| size_of_val(&**mask));
        if self.sets.len() > MOST_SETS || self.masks.len() * mask > MOST_MASKS {
            self.reset();
            self.start = self.enter_all(self.root);
            self.round += 1;
        }
    }

    pub fn can_end(&self, set: Set) -> bool {
        self.sets[set as usize].first() == Some(&END)
    }

    pub fn is_done(&self, set: Set) -> bool {
        *self.sets[set as usize] == [END]
    }

    pub fn follow(&mut self, set: Set, bytes: &[u8]) -> Set {
        bytes.iter().fold(set, |set, &byte| self.step(set, byte))
    }

    pub fn mask(&self, set: Set) -> Option<Arc<[u64]>> {
        self.masks.get(&set).cloned()
    }

    pub fn keep_mask(&mut self, set: Set, mask: Arc<[u64]>) {
        self.masks.insert(set, mask);
    }

    /// The state after one more byte
    pub fn step(&mut self, set: Set, byte: u8) -> Set {
        let known = self.steps[set as usize][usize::from(byte)];
        if known != UNKNOWN {
            return known;
        }
        let mut found = Vec::new();
        for at in 0..self.sets[set as usize].len() {
            let frame = self.sets[set as usize][at];
            if frame != END {
                self.advance(self.frames[frame as usize], byte, &mut found);
            }
        }
        let next = self.set(found);
        self.steps[set as usize][usize::from(byte)] = next;
        next
    }

    /// The state after one more plain character, if it is the same for all of them
    pub fn after_plain(&mut self, set: Set) -> Option<Set> {
        if let Some(&known) = self.after_plain.get(&set) {
            return known;
        }
        let found = self.find_after_plain(set);
        self.after_plain.insert(set, found);
        found
    }

    fn find_after_plain(&mut self, set: Set) -> Option<Set> {
        let next = self.step(set, b'a');
        let is_same = |machine: &mut Self, set: Set, bytes: RangeInclusive<u8>| {
            let mut bytes = bytes.filter(|&byte| is_plain(byte));
            bytes.all(|byte| machine.step(set, byte) == next)
        };
        if !is_same(self, set, 0..=0x7f) {
            return None;
        }
        // All characters of UTF-8 with more than one byte, by how they begin
        let mut known: Vec<(Set, u8, RangeInclusive<u8>)> = Vec::new();
        for first in 0xc2..=0xf4 {
            let (count, second) = match first {
                0xe0 => (2, 0xa0..=0xbf),
                0xed => (2, 0x80..=0x9f),
                0xf0 => (3, 0x90..=0xbf),
                0xf4 => (3, 0x80..=0x8f),
                ..0xe0 => (1, 0x80..=0xbf),
                0xe1..0xf0 => (2, 0x80..=0xbf),
                _ => (3, 0x80..=0xbf),
            };
            let start = (self.step(set, first), count, second);
            if known.contains(&start) {
                continue;
            }
            let mut states = vec![start.0];
            for left in (0..count).rev() {
                let bytes = if left + 1 == count {
                    start.2.clone()
                } else {
                    0x80..=0xbf
                };
                if left == 0 {
                    let all = states.iter();
                    if !all.copied().all(|set| is_same(self, set, bytes.clone())) {
                        return None;
                    }
                    break;
                }
                let mut after = Vec::new();
                for &set in &states {
                    after.extend(bytes.clone().map(|byte| self.step(set, byte)));
                }
                after.sort_unstable();
                after.dedup();
                states = after;
            }
            known.push(start);
        }
        Some(next)
    }

    fn set(&mut self, mut frames: Vec<u32>) -> Set {
        frames.sort_unstable();
        frames.dedup();
        if !self.everything.is_empty() {
            let known = frames.iter().filter_map(|frame| self.everything.get(frame));
            let mut known = known.map(|all| &**all);
            let is_part = |all: &&[u32]| {
                all.len() < frames.len() && all.iter().all(|it| frames.binary_search(it).is_ok())
            };
            if let Some(all) = known.find(is_part) {
                frames = all.to_vec();
            }
        }
        if let Some(&set) = self.known_sets.get(&*frames) {
            return set;
        }
        let set = self.sets.len() as Set;
        let is_dead = frames.is_empty();
        let frames: Box<[u32]> = frames.into();
        self.sets.push(frames.clone());
        self.known_sets.insert(frames, set);
        self.steps.push([if is_dead { DEAD } else { UNKNOWN }; 256]);
        set
    }

    fn frame(&mut self, node: Id, at: u32, next: u32) -> u32 {
        let frame = Frame { node, at, next };
        let count = self.frames.len() as u32;
        let id = *self.known_frames.entry(frame).or_insert(count);
        if id == count {
            self.frames.push(frame);
        }
        id
    }

    fn enter_all(&mut self, node: Id) -> Set {
        let mut found = Vec::new();
        self.go(vec![Go::Enter(node, END)], &mut found);
        self.set(found)
    }

    /// Takes one byte in the rule at the top.
    fn advance(&mut self, frame: Frame, byte: u8, found: &mut Vec<u32>) {
        let Frame { node, at, next } = frame;
        let position = at as usize;
        let same = |at: usize| (at as u32, false);
        let (at, is_end) = match &self.nodes.all[node as usize] {
            Node::Text(text) if text[position] == byte => (at + 1, position + 1 == text.len()),
            Node::Byte(bytes) if bytes.has(byte) => (0, true),
            Node::Until(mark) => {
                let fit = mark.next(position, byte);
                (fit as u32, fit == mark.bytes.len())
            }
            Node::Without(mark) => {
                let fit = mark.next(position, byte);
                if fit == mark.bytes.len() {
                    return;
                }
                // It can go on, and it can end.
                self.leave(next, found);
                same(fit)
            }
            &Node::Both(first, second) | &Node::Except(first, second) => {
                return self.advance_pair((node, first, second), frame, byte, found);
            }
            &Node::Multiple { step, decimals } => match multiple(at, byte, step, decimals) {
                Some((at, can_end)) => {
                    if can_end {
                        self.leave(next, found);
                    }
                    (at, false)
                }
                None => return,
            },
            _ => return,
        };
        if is_end {
            self.leave(next, found);
        } else {
            let frame = self.frame(node, at, next);
            found.push(frame);
        }
    }

    fn advance_pair(
        &mut self,
        (node, ..): (Id, Id, Id),
        frame: Frame,
        byte: u8,
        found: &mut Vec<u32>,
    ) {
        let (first, second) = self.pairs[frame.at as usize];
        let pair = (self.step(first, byte), self.step(second, byte));
        if self.go_to_pair(node, pair, frame.next, found) {
            self.leave(frame.next, found);
        }
    }

    /// Returns whether it can end here.
    fn go_to_pair(&mut self, node: Id, pair: (Set, Set), next: u32, found: &mut Vec<u32>) -> bool {
        let is_except = matches!(self.nodes.all[node as usize], Node::Except(..));
        let pair = self.pair(pair);
        if !self.can_finish(node, pair, is_except) {
            return false;
        }
        let frame = self.frame(node, pair, next);
        found.push(frame);
        self.pair_can_end(pair, is_except)
    }

    fn pair(&mut self, pair: (Set, Set)) -> u32 {
        let count = self.pairs.len() as u32;
        let id = *self.known_pairs.entry(pair).or_insert(count);
        if id == count {
            self.pairs.push(pair);
        }
        id
    }

    fn pair_can_end(&self, pair: u32, is_except: bool) -> bool {
        let (first, second) = self.pairs[pair as usize];
        self.can_end(first) && self.can_end(second) != is_except
    }

    /// Whether any text leads from here to an end. Without this, a model could get lost.
    fn can_finish(&mut self, node: Id, start: u32, is_except: bool) -> bool {
        if let Some(&known) = self.can_finish.get(&(node, start)) {
            return known;
        }
        let mut from: HashMap<u32, u32> = HashMap::from([(start, start)]);
        let mut queue = VecDeque::from([start]);
        let mut end = None;
        while let Some(pair) = queue.pop_front() {
            let is_known = self.can_finish.get(&(node, pair)) == Some(&true);
            if is_known || self.pair_can_end(pair, is_except) {
                end = Some(pair);
                break;
            }
            self.searched += 1;
            if from.len() > MOST_SEARCHED || self.searched > MOST_SEARCHED_IN_ALL {
                let all = from.keys().map(|&pair| ((node, pair), true));
                self.can_finish.extend(all);
                return true;
            }
            let (first, second) = self.pairs[pair as usize];
            for byte in 0..=u8::MAX {
                let next = (self.step(first, byte), self.step(second, byte));
                if next.0 == DEAD || next.1 == DEAD && !is_except {
                    continue;
                }
                let next = self.pair(next);
                if self.can_finish.get(&(node, next)) != Some(&false) && !from.contains_key(&next) {
                    from.insert(next, pair);
                    queue.push_back(next);
                }
            }
        }
        match end {
            Some(mut pair) => {
                while self.can_finish.insert((node, pair), true) != Some(true) && pair != start {
                    pair = from[&pair];
                }
                self.can_finish.insert((node, start), true);
            }
            // All of them were visited, and none leads to an end.
            None => {
                let all = from.keys().map(|&pair| ((node, pair), false));
                self.can_finish.extend(all);
            }
        }
        end.is_some()
    }

    /// Goes on after a rule has ended.
    fn leave(&mut self, frame: u32, found: &mut Vec<u32>) {
        self.go(vec![Go::Leave(frame)], found);
    }

    /// Finds the places where the next byte can be. A list of what is left to do needs no deep
    /// stack, even for a schema with thousands of properties.
    fn go(&mut self, mut open: Vec<Go>, found: &mut Vec<u32>) {
        let mut visited = HashSet::new();
        while let Some(next) = open.pop() {
            match next {
                Go::Enter(node, next) if self.is_possible[node as usize] => {
                    self.enter(node, next, found, &mut visited, &mut open);
                }
                Go::Enter(..) => {}
                Go::Leave(END) => found.push(END),
                Go::Leave(frame) => {
                    if visited.insert(frame) {
                        self.go_on(frame, &mut open);
                    }
                }
            }
        }
    }

    /// Finds the first bytes of a rule.
    fn enter(
        &mut self,
        node: Id,
        next: u32,
        found: &mut Vec<u32>,
        visited: &mut HashSet<u32>,
        open: &mut Vec<Go>,
    ) {
        match &self.nodes.all[node as usize] {
            Node::Text(text) if text.is_empty() => open.push(Go::Leave(next)),
            Node::Text(_) | Node::Byte(_) | Node::Until(_) | Node::Multiple { .. } => {
                let frame = self.frame(node, 0, next);
                found.push(frame);
            }
            Node::Without(_) => {
                let frame = self.frame(node, 0, next);
                found.push(frame);
                open.push(Go::Leave(next));
            }
            Node::Sequence(_) | Node::Repeat(..) => {
                let frame = self.frame(node, 0, next);
                open.push(Go::Leave(frame));
            }
            Node::Choice(_) => {
                // A rule can be a choice that has itself as a part.
                let frame = self.frame(node, 0, next);
                if let (true, Node::Choice(parts)) =
                    (visited.insert(frame), &self.nodes.all[node as usize])
                {
                    open.extend(parts.iter().map(|&part| Go::Enter(part, next)));
                }
            }
            &Node::Rule(rule) => open.push(Go::Enter(rule, next)),
            &Node::Both(first, second) | &Node::Except(first, second) => {
                let pair = (self.enter_all(first), self.enter_all(second));
                if self.go_to_pair(node, pair, next, found) {
                    open.push(Go::Leave(next));
                }
            }
        }
    }

    /// Finds what follows in a rule after one of its parts.
    fn go_on(&mut self, frame: u32, open: &mut Vec<Go>) {
        let Frame { node, at, next } = self.frames[frame as usize];
        match &self.nodes.all[node as usize] {
            Node::Sequence(parts) => match parts.get(at as usize) {
                None => open.push(Go::Leave(next)),
                Some(&part) => {
                    // After the last part, it goes on after the sequence.
                    let after = if at as usize + 1 == parts.len() {
                        next
                    } else {
                        self.frame(node, at + 1, next)
                    };
                    open.push(Go::Enter(part, after));
                }
            },
            &Node::Repeat(part, least, most) => {
                if at < most {
                    // Without a limit, only the least number has to be counted.
                    let count = if most == u32::MAX {
                        (at + 1).min(least)
                    } else {
                        at + 1
                    };
                    let after = self.frame(node, count, next);
                    open.push(Go::Enter(part, after));
                }
                if at >= least {
                    open.push(Go::Leave(next));
                }
            }
            _ => {}
        }
    }
}

/// `at` is the remainder of the digits so far, times the number of decimals, plus one. 0 is
/// before the first digit.
fn multiple(at: u32, byte: u8, step: u32, decimals: u32) -> Option<(u32, bool)> {
    // Decimals so far, plus one after the point
    let places = decimals + 2;
    let (rest, place) = match at {
        0 => (0, 0),
        at => ((at - 1) / places, (at - 1) % places),
    };
    let (rest, place) = match byte {
        b'-' if at == 0 => return Some((0, false)),
        b'.' if at > 0 && place == 0 && decimals > 0 => (rest, 1),
        b'0'..=b'9' if place <= decimals => {
            let digit = u64::from(byte - b'0');
            let rest = (u64::from(rest) * 10 + digit) % u64::from(step);
            (rest as u32, if place == 0 { 0 } else { place + 1 })
        }
        _ => return None,
    };
    let missing = decimals - place.saturating_sub(1);
    let whole = u64::from(rest) * 10u64.pow(missing) % u64::from(step);
    Some((rest * places + place + 1, whole == 0 && byte != b'.'))
}
