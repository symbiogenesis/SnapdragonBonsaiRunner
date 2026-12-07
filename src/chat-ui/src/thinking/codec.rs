//! Lossless, human-readable Markdown form of a [`Ledger`].
//!
//! The block is self-delimiting so it can live inside a larger text (an answer's
//! reasoning, a pasted message or a file) and be found again. A checksum over its
//! non-whitespace bytes detects truncation or edits while tolerating whitespace
//! normalization by editors and prompt compaction.

use super::ledger::{
    ItemKey, Ledger, MAX_THOUGHTS, Move, Section, StateItem, Thought, ThoughtId, Tombstone,
};
use std::fmt::Write as _;

const START: &str = "<!-- bonsai-thinking v1 -->";
const END_PREFIX: &str = "<!-- /bonsai-thinking fnv1a64=";
const END_SUFFIX: &str = " -->";
const TITLE: &str = "## Thinking ledger";
const LEGEND: &str = "Moves: OBSERVE, DECOMPOSE, HYPOTHESIZE, TEST, REVISE, BRANCH, MERGE, DECIDE. \
State ids: C constraint, F fact, H hypothesis, D decision, U open question. \
Thoughts are append-only; rejected ideas stay listed so they are not retried.";

/// Encode the complete ledger as one delimited Markdown block ending in a newline.
pub(crate) fn encode(ledger: &Ledger) -> String {
    let body = body(ledger);
    format!(
        "{START}\n{body}{END_PREFIX}{:016x}{END_SUFFIX}\n",
        checksum(&body)
    )
}

/// Byte length of [`encode`] without retaining the text.
pub(crate) fn encoded_len(ledger: &Ledger) -> usize {
    START.len() + 1 + body(ledger).len() + END_PREFIX.len() + 16 + END_SUFFIX.len() + 1
}

fn body(ledger: &Ledger) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{TITLE}");
    let _ = writeln!(out, "{LEGEND}");
    let _ = writeln!(out, "episode: {}", ledger.episode);
    let _ = write!(out, "next: T{:03}", ledger.next_thought.max(1));
    for section in Section::ALL {
        let _ = write!(
            out,
            " {}{}",
            section.prefix(),
            ledger.next_item[section.index()].max(1)
        );
    }
    out.push('\n');
    out.push_str("### State\n");
    for item in &ledger.items {
        let _ = writeln!(
            out,
            "- {} \u{b7} {} \u{b7} e{}: {}",
            item.key,
            item.source,
            item.episode,
            one_line(&item.text)
        );
    }
    out.push_str("### Rejected\n");
    for dead in &ledger.tombstones {
        let _ = writeln!(
            out,
            "- {} \u{b7} {} \u{b7} e{}: {}",
            dead.key,
            dead.source,
            dead.episode,
            one_line(&dead.text)
        );
        let _ = writeln!(out, "  because: {}", one_line(&dead.reason));
    }
    out.push_str("### Trace\n");
    for thought in &ledger.thoughts {
        let _ = write!(out, "#### {} {}", thought.id, thought.mv);
        if let Some(target) = thought.target {
            let _ = write!(out, " \u{b7} re {target}");
        }
        let _ = write!(out, " \u{b7} e{}", thought.episode);
        if thought.archived {
            out.push_str(" \u{b7} archived");
        }
        out.push('\n');
        let _ = writeln!(out, "summary: {}", one_line(&thought.summary));
        for line in thought.content.lines() {
            let line = line.trim_end();
            if line.is_empty() {
                out.push_str(">\n");
            } else {
                let _ = writeln!(out, "> {line}");
            }
        }
    }
    out
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// FNV-1a over non-whitespace bytes, so whitespace normalization keeps it valid.
fn checksum(body: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in body.bytes().filter(|byte| !byte.is_ascii_whitespace()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Decode the last complete ledger block in `text`, if any.
pub(crate) fn decode(text: &str) -> Option<Ledger> {
    let start = text.rfind(START)?;
    let after = &text[start + START.len()..];
    let end = after.find(END_PREFIX)?;
    let body = after[..end].trim_start_matches(['\r', '\n']);
    let tail = &after[end + END_PREFIX.len()..];
    let digest = tail.get(..16)?;
    if !tail[16..].starts_with(END_SUFFIX) {
        return None;
    }
    let expected = u64::from_str_radix(digest, 16).ok()?;
    let mut ledger = parse_body(body)?;
    ledger.edited = checksum(body) != expected;
    Some(ledger)
}

/// Remove every complete ledger block from `text` while preserving surrounding text.
pub(crate) fn strip(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut stripped_any = false;
    while let Some(rel_start) = text[cursor..].find(START) {
        let start = cursor + rel_start;
        let after_start = &text[start + START.len()..];
        let Some(rel_end) = after_start.find(END_PREFIX) else {
            break;
        };
        if let Some(inner_start) = after_start[..rel_end].find(START) {
            out.push_str(&text[cursor..start + START.len() + inner_start]);
            cursor = start + START.len() + inner_start;
            continue;
        }
        let tail = &after_start[rel_end + END_PREFIX.len()..];
        let valid_tail = tail
            .get(..16)
            .is_some_and(|digest| digest.bytes().all(|byte| byte.is_ascii_hexdigit()))
            && tail[16..].starts_with(END_SUFFIX);
        if !valid_tail {
            out.push_str(&text[cursor..start + START.len()]);
            cursor = start + START.len();
            continue;
        }
        let before = &text[cursor..start];
        append_kept_segment(&mut out, before, stripped_any);
        stripped_any = true;
        cursor = start + START.len() + rel_end + END_PREFIX.len() + 16 + END_SUFFIX.len();
    }
    append_kept_segment(&mut out, &text[cursor..], stripped_any);
    out.trim().to_owned()
}

fn append_kept_segment(out: &mut String, segment: &str, after_stripped: bool) {
    if !after_stripped {
        out.push_str(segment);
        return;
    }
    let trimmed = segment.trim_start_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return;
    }
    let prefix_trimmed = out.trim_end();
    if prefix_trimmed.is_empty() {
        out.clear();
        out.push_str(trimmed);
        return;
    }
    out.truncate(prefix_trimmed.len());
    out.push_str("\n\n");
    out.push_str(trimmed);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Header,
    State,
    Rejected,
    Trace,
}

fn parse_body(body: &str) -> Option<Ledger> {
    let mut ledger = Ledger::default();
    let mut part = Part::Header;
    let mut titled = false;
    let mut episode_seen = false;
    let mut content: Option<Vec<String>> = None;
    for raw in body.lines() {
        let line = raw.trim_end();
        if part == Part::Trace
            && let Some(quoted) = line.trim_start().strip_prefix('>')
        {
            let lines = content.get_or_insert_with(Vec::new);
            lines.push(quoted.strip_prefix(' ').unwrap_or(quoted).to_owned());
            continue;
        }
        flush_content(&mut ledger, &mut content);
        let trimmed = line.trim();
        match trimmed {
            "" => continue,
            TITLE => {
                titled = true;
                continue;
            }
            "### State" => {
                part = Part::State;
                continue;
            }
            "### Rejected" => {
                part = Part::Rejected;
                continue;
            }
            "### Trace" => {
                part = Part::Trace;
                continue;
            }
            _ => {}
        }
        match part {
            Part::Header => {
                if let Some(value) = trimmed.strip_prefix("episode:") {
                    ledger.episode = value.trim().parse().ok()?;
                    episode_seen = true;
                } else if let Some(value) = trimmed.strip_prefix("next:") {
                    parse_next(&mut ledger, value);
                }
            }
            Part::State => {
                if let Some((key, source, episode, text)) = parse_item(trimmed) {
                    ledger.items.push(StateItem {
                        key,
                        text,
                        source,
                        episode,
                    });
                }
            }
            Part::Rejected => {
                if let Some(reason) = trimmed.strip_prefix("because:") {
                    if let Some(dead) = ledger.tombstones.last_mut() {
                        reason.trim().clone_into(&mut dead.reason);
                    }
                } else if let Some((key, source, episode, text)) = parse_item(trimmed) {
                    ledger.tombstones.push(Tombstone {
                        key,
                        text,
                        reason: String::new(),
                        source,
                        episode,
                    });
                }
            }
            Part::Trace => {
                if let Some(heading) = trimmed.strip_prefix("#### ") {
                    let thought = parse_heading(heading)?;
                    if ledger
                        .thoughts
                        .last()
                        .is_some_and(|last| last.id >= thought.id)
                        || ledger.thoughts.len() >= MAX_THOUGHTS
                    {
                        return None;
                    }
                    ledger.thoughts.push(thought);
                } else if let Some(summary) = trimmed.strip_prefix("summary:")
                    && let Some(thought) = ledger.thoughts.last_mut()
                {
                    summary.trim().clone_into(&mut thought.summary);
                }
            }
        }
    }
    flush_content(&mut ledger, &mut content);
    if !titled || !episode_seen {
        return None;
    }
    repair_counters(&mut ledger);
    Some(ledger)
}

fn flush_content(ledger: &mut Ledger, content: &mut Option<Vec<String>>) {
    if let Some(lines) = content.take()
        && let Some(thought) = ledger.thoughts.last_mut()
    {
        if !thought.content.is_empty() {
            thought.content.push('\n');
        }
        thought.content.push_str(&lines.join("\n"));
    }
}

fn parse_next(ledger: &mut Ledger, value: &str) {
    for token in value.split_whitespace() {
        if let Some(id) = ThoughtId::parse(token) {
            ledger.next_thought = id.0;
        } else if let Some(key) = ItemKey::parse(token) {
            ledger.next_item[key.section.index()] = key.number;
        }
    }
}

fn parse_item(line: &str) -> Option<(ItemKey, ThoughtId, u32, String)> {
    let rest = line.strip_prefix("- ")?;
    let (meta, text) = rest.split_once(": ")?;
    let mut fields = meta.split('\u{b7}').map(str::trim);
    let key = ItemKey::parse(fields.next()?)?;
    let source = ThoughtId::parse(fields.next()?)?;
    let episode = fields.next()?.strip_prefix('e')?.parse().ok()?;
    Some((key, source, episode, text.trim().to_owned()))
}

fn parse_heading(heading: &str) -> Option<Thought> {
    let mut fields = heading.split('\u{b7}').map(str::trim);
    let mut first = fields.next()?.split_whitespace();
    let id = ThoughtId::parse(first.next()?)?;
    let mv = Move::parse(first.next()?)?;
    let mut thought = Thought {
        id,
        episode: 0,
        mv,
        target: None,
        summary: String::new(),
        content: String::new(),
        archived: false,
    };
    for field in fields {
        if let Some(target) = field.strip_prefix("re ") {
            thought.target = ThoughtId::parse(target);
        } else if field == "archived" {
            thought.archived = true;
        } else if let Some(episode) = field.strip_prefix('e') {
            thought.episode = episode.parse().ok()?;
        }
    }
    Some(thought)
}

/// Keep identifiers unique even when a document was hand-edited.
fn repair_counters(ledger: &mut Ledger) {
    if let Some(max) = ledger.thoughts.iter().map(|thought| thought.id.0).max() {
        ledger.next_thought = ledger.next_thought.max(max.saturating_add(1));
    }
    ledger.next_thought = ledger.next_thought.max(1);
    let keys = ledger
        .items
        .iter()
        .map(|item| item.key)
        .chain(ledger.tombstones.iter().map(|dead| dead.key));
    for key in keys {
        let slot = &mut ledger.next_item[key.section.index()];
        *slot = (*slot).max(key.number.saturating_add(1));
    }
    for slot in &mut ledger.next_item {
        *slot = (*slot).max(1);
    }
    if let Some(max) = ledger.thoughts.iter().map(|thought| thought.episode).max() {
        ledger.episode = ledger.episode.max(max);
    }
}
