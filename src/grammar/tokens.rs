use std::sync::Arc;

use super::state::{DEAD, Machine, Set};

/// Before the number of a control token. No text has this byte.
const CONTROL: u8 = 0xff;

/// Whether a byte has a meaning in some kind of string. All other characters are plain.
pub(super) fn is_plain(byte: u8) -> bool {
    !byte.is_ascii_control() && !matches!(byte, b'"' | b'\'' | b'\\' | b'<')
}

pub(crate) struct Vocabulary {
    tokens: Vec<Box<[u8]>>,
    all: Tree,
    /// Those that are not in `plain`
    others: Tree,
    /// The tokens that are plain characters, and up to 1, 2, 3 and so on of them. Most tokens
    /// are, and in a string, they don't have to be looked at one by one.
    plain: Vec<Box<[u64]>>,
}

/// Tokens as a tree of their bytes, in one list: after each byte, all that can follow it.
struct Tree {
    branches: Vec<Branch>,
    /// The tokens of the branches, one branch after the other
    ends: Vec<u32>,
    deepest: usize,
}

struct Branch {
    byte: u8,
    depth: u16,
    /// Where the next branch is that does not begin with this one
    next: u32,
    /// Its first token in `ends`. The last one is before that of the next branch in the list.
    ends: u32,
}

impl Vocabulary {
    /// Takes the bytes of every token, and whether it is a control token. Those only fit
    /// where the rules ask for them.
    pub fn new(tokens: impl IntoIterator<Item = (Vec<u8>, bool)>) -> Self {
        let tokens = tokens.into_iter().enumerate();
        let tokens: Vec<Box<[u8]>> = tokens
            .map(|(id, (bytes, is_control))| match is_control {
                true => Self::control(id as u32).into(),
                false => bytes.into(),
            })
            .collect();
        let mut order: Vec<_> = (0..tokens.len() as u32).collect();
        order.retain(|&id| !tokens[id as usize].is_empty());
        order.sort_by_key(|&id| &tokens[id as usize]);

        let length = |id: u32| {
            let text = str::from_utf8(&tokens[id as usize]).ok()?;
            text.bytes().all(is_plain).then(|| text.chars().count())
        };
        let mut plain: Vec<Box<[u64]>> = Vec::new();
        let (mut by_length, others): (Vec<_>, Vec<_>) = order
            .iter()
            .map(|&id| (length(id), id))
            .partition(|(length, _)| length.is_some());
        by_length.sort_unstable();
        let mut mask = vec![0; tokens.len().div_ceil(64)];
        for (length, id) in by_length {
            while plain.len() + 1 < length.unwrap_or(0) {
                plain.push(mask.clone().into());
            }
            add(&mut mask, id);
        }
        plain.push(mask.into());
        let others = Tree::new(&tokens, others.into_iter().map(|(_, id)| id));
        Self {
            all: Tree::new(&tokens, order.into_iter()),
            others,
            plain,
            tokens,
        }
    }

    /// The bytes that stand for a control token in the rules
    pub fn control(id: u32) -> [u8; 4] {
        let part = |shift: u32| (id >> shift & 0x7f) as u8;
        [CONTROL, part(14), part(7), part(0)]
    }

    pub fn bytes(&self, token: u32) -> &[u8] {
        self.tokens.get(token as usize).map_or(&[], |bytes| bytes)
    }

    /// Which tokens may come next, one bit for each
    pub(super) fn allowed(&self, machine: &mut Machine, set: Set) -> Arc<[u64]> {
        if let Some(mask) = machine.mask(set) {
            return mask;
        }
        // How many plain characters fit, up to the longest token. If they don't all lead to
        // the same place, each token has to be tried.
        let (mut count, mut last) = (0, set);
        let is_text = loop {
            match machine.after_plain(last) {
                Some(DEAD) => break true,
                Some(next) if next == last => {
                    count = self.plain.len();
                    break true;
                }
                Some(next) => (count, last) = (count + 1, next),
                None => break false,
            }
            if count == self.plain.len() {
                break true;
            }
        };
        let mut mask = if is_text && count > 0 {
            self.plain[count - 1].to_vec()
        } else {
            vec![0; self.tokens.len().div_ceil(64)]
        };
        let tree = if is_text { &self.others } else { &self.all };
        tree.find(machine, set, &mut mask);
        let mask: Arc<[u64]> = mask.into();
        machine.keep_mask(set, mask.clone());
        mask
    }
}

fn add(mask: &mut [u64], token: u32) {
    mask[token as usize / 64] |= 1 << (token % 64);
}

impl Tree {
    /// The tokens have to be sorted by their bytes.
    fn new(tokens: &[Box<[u8]>], order: impl Iterator<Item = u32>) -> Self {
        let (mut branches, mut ends) = (Vec::<Branch>::new(), Vec::new());
        // The branches that lead to the last one
        let mut open: Vec<usize> = Vec::new();
        for id in order {
            let bytes = &tokens[id as usize];
            let path = open.iter().zip(&**bytes);
            let same = path.take_while(|(at, byte)| branches[**at].byte == **byte);
            let same = same.count();
            for at in open.drain(same..) {
                branches[at].next = branches.len() as u32;
            }
            for (depth, &byte) in bytes.iter().enumerate().skip(same) {
                open.push(branches.len());
                branches.push(Branch {
                    byte,
                    depth: depth as u16,
                    next: 0,
                    ends: ends.len() as u32,
                });
            }
            ends.push(id);
        }
        for at in open {
            branches[at].next = branches.len() as u32;
        }
        let depths = branches.iter().map(|branch| branch.depth);
        let deepest = depths.max().map_or(0, usize::from);
        Self {
            branches,
            ends,
            deepest,
        }
    }

    /// Adds the tokens that fit.
    fn find(&self, machine: &mut Machine, set: Set, mask: &mut [u64]) {
        let mut states = vec![DEAD; self.deepest + 2];
        states[0] = set;
        let mut at = 0;
        while let Some(branch) = self.branches.get(at) {
            let depth = usize::from(branch.depth);
            let state = machine.step(states[depth], branch.byte);
            if state == DEAD {
                at = branch.next as usize;
                continue;
            }
            states[depth + 1] = state;
            at += 1;
            let next = self.branches.get(at);
            let end = next.map_or(self.ends.len(), |next| next.ends as usize);
            for &token in &self.ends[branch.ends as usize..end] {
                add(mask, token);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{super::Nodes, *};

    #[test]
    fn finds_all_tokens_that_fit() {
        let words = ["a", "ab", "abc", "b", "ab", "", "c", "abd", "xa", "<end>"];
        let vocabulary = words.map(|word| (word.as_bytes().to_vec(), word == "<end>"));
        let vocabulary = Vocabulary::new(vocabulary);
        let mut nodes = Nodes::default();
        let (text, end) = (nodes.text("abab"), nodes.text(Vocabulary::control(9)));
        let root = nodes.sequence([text, end]);
        let mut machine = Machine::new(nodes, root);
        let start = machine.start();
        let mut allowed = |text: &str| {
            let state = machine.follow(start, text.as_bytes());
            let mask = vocabulary.allowed(&mut machine, state);
            (0..10)
                .filter(|id| mask[0] >> id & 1 == 1)
                .collect::<Vec<_>>()
        };
        assert_eq!(allowed(""), [0, 1, 4]);
        assert_eq!(allowed("a"), [3]);
        assert_eq!(allowed("abab"), [9]);
        assert!(allowed("abab<end>").is_empty());
    }

    #[test]
    fn plain_characters_need_no_search() {
        let words = [
            "a",
            "é",
            "a\"",
            "abc",
            "aéx",
            "\"",
            "\\n",
            "\n",
            "'",
            "<b",
            "漢字漢字",
            "x,",
            "\",",
            "\\",
        ];
        let mut tokens: Vec<_> = words.map(|word| (word.as_bytes().to_vec(), false)).into();
        // Parts of characters
        tokens.extend([vec![0xc3], vec![0xa9, b'a'], vec![0xe6, 0xbc]].map(|part| (part, false)));
        let vocabulary = Vocabulary::new(tokens);
        assert_eq!(vocabulary.others.ends.len(), 11);
        let schemas = [
            r#"{"type": "string"}"#,
            r#"{"type": "string", "maxLength": 3}"#,
            r#"{"type": "string", "pattern": "^a[a-zé]{2,}$"}"#,
            r#"{"type": "array", "items": {"type": "string", "minLength": 2}}"#,
        ];
        for schema in schemas {
            let mut nodes = Nodes::default();
            let schema = serde_json::from_str(schema).unwrap();
            let root = super::super::compile(&mut nodes, &schema, &super::super::Style::Json, None);
            let mut machine = Machine::new(nodes, root.unwrap());
            for text in [
                "", "\"", "\"a", "\"ab", "\"aé", "\"aéx", "\"\\", "[\"", "[\"a", "[\"abc\"",
            ] {
                let start = machine.start();
                let state = machine.follow(start, text.as_bytes());
                let mask = vocabulary.allowed(&mut machine, state);
                let mut each = vec![0; mask.len()];
                vocabulary.all.find(&mut machine, state, &mut each);
                assert_eq!(*mask, *each, "{schema} after {text}");
            }
        }
    }
}
