/// Ends a text before one of these words.
#[derive(Debug, Default)]
pub(crate) struct StopWords {
    words: Vec<String>,
    /// The end of the text, if it could be the beginning of a word
    held: String,
    /// What came after the word, in the same piece
    rest: String,
}

impl StopWords {
    /// Empty words are not allowed.
    pub fn new(words: Vec<String>) -> Self {
        debug_assert!(words.iter().all(|word| !word.is_empty()));
        Self {
            words,
            held: String::new(),
            rest: String::new(),
        }
    }

    /// Adds more text. Returns what is certain now, and whether a word was found.
    ///
    /// The word that is complete first counts. So the result does not depend on how
    /// the text was split.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        self.held.push_str(text);
        let places = self.words.iter().filter_map(|word| {
            let start = self.held.find(word)?;
            Some((start + word.len(), start))
        });
        if let Some((end, start)) = places.min() {
            self.rest = self.held.split_off(end);
            self.held.truncate(start);
            return (self.finish(), true);
        }
        let could_begin = |&start: &usize| {
            let rest = &self.held[start..];
            self.words.iter().any(|word| word.starts_with(rest))
        };
        let mut starts = self.held.char_indices().map(|(start, _)| start);
        let keep = starts.find(could_begin).unwrap_or(self.held.len());
        let held = self.held.split_off(keep);
        (std::mem::replace(&mut self.held, held), false)
    }

    /// What came after the word, if one was found.
    pub fn after(&mut self) -> String {
        std::mem::take(&mut self.rest)
    }

    /// The rest, when no more text comes.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(words: &[&str], pieces: &[&str]) -> (String, bool) {
        let mut stop = StopWords::new(words.iter().map(|&word| word.into()).collect());
        let mut all = String::new();
        for piece in pieces {
            let (text, is_end) = stop.push(piece);
            all += &text;
            if is_end {
                return (all, true);
            }
        }
        (all + &stop.finish(), false)
    }

    #[test]
    fn ends_before_a_word() {
        assert_eq!(
            run(&["END"], &["one E", "N", "D two"]),
            ("one ".into(), true)
        );
        assert_eq!(
            run(&["END"], &["one E", "N", "E"]),
            ("one ENE".into(), false)
        );
        assert_eq!(run(&["\n\n", "é!"], &["é", "é", "!"]), ("é".into(), true));
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), false));
    }

    #[test]
    fn does_not_depend_on_the_pieces() {
        let text = "aabacabcababcbbacaabcacbbabc";
        for words in [
            &["abcab"][..],
            &["abc", "b"],
            &["cababcb", "babc"],
            &["bb", "acbb", "caabcac"],
            &["d"],
        ] {
            let whole = {
                let letters: Vec<_> = text.split("").collect();
                run(words, &letters)
            };
            for size in 1..text.len() {
                let pieces: Vec<_> = (0..text.len())
                    .step_by(size)
                    .map(|at| &text[at..text.len().min(at + size)])
                    .collect();
                assert_eq!(run(words, &pieces), whole, "{words:?} {size}");
            }
        }
    }

    #[test]
    fn holds_only_what_is_needed() {
        let mut stop = StopWords::new(vec!["\nUser:".into()]);
        assert_eq!(stop.push("Hello\n"), ("Hello".into(), false));
        assert_eq!(stop.push("Us"), (String::new(), false));
        assert_eq!(stop.push("ually"), ("\nUsually".into(), false));
    }
}
