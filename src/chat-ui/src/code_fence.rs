//! Shared syntax for top-level Markdown code fences. Callers handle line endings.
#![forbid(unsafe_code)]

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fence {
    pub(crate) ch: u8,
    pub(crate) len: usize,
}

pub(crate) fn unindent(line: &str) -> Option<&str> {
    let indent = line
        .bytes()
        .take(4)
        .take_while(|&byte| byte == b' ')
        .count();
    (indent <= 3).then_some(&line[indent..])
}

impl Fence {
    // Continuation also needs to recognize a marker before deciding whether its
    // trailing text is an opening language tag, a repeated tag, or literal text.
    pub(crate) fn run(line: &str) -> Option<(Self, &str)> {
        let rest = unindent(line)?;
        let ch = *rest.as_bytes().first()?;
        if !matches!(ch, b'`' | b'~') {
            return None;
        }
        let len = rest.bytes().take_while(|&byte| byte == ch).count();
        (len >= 3).then_some((Self { ch, len }, &rest[len..]))
    }

    pub(crate) fn opening(line: &str) -> Option<(Self, &str)> {
        Self::run(line).filter(|(marker, info)| marker.ch == b'~' || !info.contains('`'))
    }

    pub(crate) fn closes(self, line: &str) -> bool {
        Self::run(line).is_some_and(|(marker, tail)| {
            marker.ch == self.ch
                && marker.len >= self.len
                && tail.bytes().all(|byte| matches!(byte, b' ' | b'\t'))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_fences_preserve_indentation_length_and_info_rules() -> Result<(), &'static str> {
        assert!(Fence::opening("    ~~~").is_none());
        assert!(Fence::opening("\t~~~").is_none());
        assert!(Fence::opening("```foo`bar").is_none());
        let Some((marker, info)) = Fence::opening("   ~~~~foo`bar") else {
            return Err("expected a tilde fence");
        };
        assert_eq!(info, "foo`bar");
        assert!(!marker.closes("~~~"));
        assert!(!marker.closes("````"));
        assert!(!marker.closes("    ~~~~"));
        assert!(!marker.closes("~~~~ \u{a0}"));
        assert!(marker.closes("   ~~~~~ \t"));
        Ok(())
    }
}
