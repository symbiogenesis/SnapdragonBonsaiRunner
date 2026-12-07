//! Tolerant parser for one structured thinking step produced by the model.

use super::ledger::{ItemKey, Move, Section, StateOp, ThoughtId, clip_line};
use std::fmt;

/// One parsed step. Content and summaries are clipped later by the ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub(crate) mv: Move,
    pub(crate) target: Option<ThoughtId>,
    pub(crate) summary: String,
    pub(crate) ops: Vec<StateOp>,
    pub(crate) recall: Option<String>,
    pub(crate) fetch: Vec<ThoughtId>,
    /// The model asked to stop thinking (`NEXT: decide` or a DECIDE move).
    pub(crate) decide: bool,
    pub(crate) content: String,
    pub(crate) warnings: Vec<String>,
}

/// Why a reply could not be recorded as a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StepError {
    MissingMove,
    UnknownMove(String),
    Empty,
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingMove => f.write_str("the reply had no MOVE line."),
            Self::UnknownMove(word) => write!(
                f,
                "\"{}\" is not a move; use one of OBSERVE, DECOMPOSE, HYPOTHESIZE, TEST, \
                 REVISE, BRANCH, MERGE or DECIDE.",
                clip_line(word, 40)
            ),
            Self::Empty => f.write_str("the reply had neither a SUMMARY nor a THOUGHT."),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    Move,
    Summary,
    State,
    Recall,
    Get,
    Next,
    Thought,
}

fn field_header(line: &str) -> Option<(Field, &str)> {
    let cleaned = line
        .trim()
        .trim_start_matches(|c: char| matches!(c, '#' | '*' | '_' | '`') || c.is_whitespace());
    let (name, rest) = cleaned.split_once(':')?;
    let name = name
        .trim()
        .trim_matches(|c: char| matches!(c, '*' | '_' | '`'));
    let field = match name.trim().to_ascii_uppercase().as_str() {
        "MOVE" => Field::Move,
        "SUMMARY" => Field::Summary,
        "STATE" | "STATE CHANGES" | "STATE UPDATES" => Field::State,
        "RECALL" | "SEARCH" => Field::Recall,
        "GET" | "FETCH" => Field::Get,
        "NEXT" => Field::Next,
        "THOUGHT" | "REASONING" => Field::Thought,
        _ => return None,
    };
    let value = rest
        .trim()
        .trim_matches(|c: char| matches!(c, '*' | '_' | '`'))
        .trim();
    Some((field, value))
}

fn is_none(value: &str) -> bool {
    let value = value
        .trim()
        .trim_matches(|c: char| !c.is_ascii_alphanumeric())
        .to_ascii_lowercase();
    matches!(
        value.as_str(),
        "" | "none" | "n/a" | "na" | "no change" | "no changes" | "nothing"
    )
}

fn parse_next(value: &str) -> Option<bool> {
    let word = value
        .split(|c: char| !c.is_ascii_alphabetic())
        .find(|word| !word.is_empty())?
        .to_ascii_lowercase();
    match word.as_str() {
        "continue" | "more" | "next" | "keep" => Some(false),
        "decide" | "done" | "stop" | "final" | "finish" | "answer" => Some(true),
        _ => None,
    }
}

fn parse_op(line: &str) -> Option<StateOp> {
    let line = line.trim().trim_start_matches(['*', '\u{2022}']).trim();
    let mut chars = line.chars();
    let sign = chars.next()?;
    let rest = chars.as_str().trim();
    match sign {
        '+' => {
            let (name, text) = rest.split_once(':')?;
            let section = Section::parse(name.split_whitespace().next()?)?;
            let text = text.trim();
            (!text.is_empty()).then(|| StateOp::Add {
                section,
                text: text.to_owned(),
            })
        }
        '~' | '=' => {
            let (key, text) = rest.split_once(':')?;
            let key = ItemKey::parse(key.split_whitespace().next()?)?;
            Some(StateOp::Update {
                key,
                text: text.trim().to_owned(),
            })
        }
        // A Markdown bullet in front of an operation.
        '-' if rest.starts_with(['+', '~', '=']) => parse_op(rest),
        '-' | '\u{2212}' => {
            let (key, reason) = rest.split_once(':').unwrap_or((rest, ""));
            let key = ItemKey::parse(key.split_whitespace().next()?)?;
            Some(StateOp::Remove {
                key,
                reason: reason.trim().to_owned(),
            })
        }
        _ => None,
    }
}

/// Parse one model reply. Unknown lines before THOUGHT are ignored; THOUGHT runs
/// to the end except for a trailing `NEXT:` line.
pub(crate) fn parse_step(text: &str) -> Result<Step, StepError> {
    let text = text.replace("\r\n", "\n");
    let mut current: Option<Field> = None;
    let mut in_thought = false;
    let mut move_value: Option<String> = None;
    let mut summary = String::new();
    let mut state_lines: Vec<&str> = Vec::new();
    let mut recall: Option<String> = None;
    let mut fetch = Vec::new();
    let mut next: Option<bool> = None;
    let mut content: Vec<&str> = Vec::new();
    for line in text.lines() {
        if in_thought {
            if let Some((Field::Next, value)) = field_header(line)
                && let Some(decide) = parse_next(value)
            {
                next = Some(decide);
                continue;
            }
            content.push(line);
            continue;
        }
        if let Some((field, value)) = field_header(line) {
            current = Some(field);
            match field {
                Field::Move => {
                    if move_value.is_none() {
                        move_value = Some(value.to_owned());
                    }
                }
                Field::Summary => value.clone_into(&mut summary),
                Field::State => {
                    if !is_none(value) {
                        state_lines.push(value);
                    }
                }
                Field::Recall => {
                    recall = (!is_none(value)).then(|| value.to_owned());
                }
                Field::Get => fetch = ThoughtId::scan(value),
                Field::Next => next = parse_next(value),
                Field::Thought => {
                    in_thought = true;
                    if !value.is_empty() {
                        content.push(value);
                    }
                }
            }
            continue;
        }
        match current {
            Some(Field::State) if !line.trim().is_empty() => state_lines.push(line),
            Some(Field::Summary) if summary.is_empty() => line.trim().clone_into(&mut summary),
            _ => {}
        }
    }

    let move_value = move_value.ok_or(StepError::MissingMove)?;
    let word = move_value
        .split(|c: char| !c.is_ascii_alphabetic())
        .find(|word| !word.is_empty())
        .unwrap_or_default();
    let mv = Move::parse(word).ok_or_else(|| StepError::UnknownMove(move_value.clone()))?;
    let target = ThoughtId::scan(&move_value).into_iter().next();

    let content = content.join("\n").trim().to_owned();
    if summary.trim().is_empty() {
        let first = content.lines().find(|line| !line.trim().is_empty());
        let Some(first) = first else {
            return Err(StepError::Empty);
        };
        summary = first
            .split_whitespace()
            .take(20)
            .collect::<Vec<_>>()
            .join(" ");
    }

    let mut ops = Vec::new();
    let mut warnings = Vec::new();
    for line in state_lines {
        if is_none(line) {
            continue;
        }
        match parse_op(line) {
            Some(op) => ops.push(op),
            None => warnings.push(format!(
                "ignored state line \"{}\" (use + section: text, ~ id: text or - id: reason)",
                clip_line(line, 60)
            )),
        }
    }

    Ok(Step {
        mv,
        target,
        summary,
        ops,
        recall,
        fetch,
        decide: mv == Move::Decide || next == Some(true),
        content,
        warnings,
    })
}
