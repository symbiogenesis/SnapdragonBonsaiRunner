//! Pure checks for the ledger, step parser, codec and controller.

use super::codec::{decode, encode, encoded_len, strip};
use super::controller::{Accepted, Finish, Limits, Session};
use super::ledger::{Entry, ItemKey, Ledger, Move, Section, StateOp, ThoughtId, ViewOptions};
use super::step::{StepError, parse_step};

type Result = std::result::Result<(), String>;

fn step(mv: &str, summary: &str, state: &[&str], thought: &str) -> String {
    let mut text = format!("MOVE: {mv}\nSUMMARY: {summary}\nSTATE:\n");
    for line in state {
        text.push_str(line);
        text.push('\n');
    }
    text.push_str("NEXT: continue\nTHOUGHT:\n");
    text.push_str(thought);
    text
}

fn entry(mv: Move, summary: &str, ops: Vec<StateOp>) -> Entry {
    Entry {
        mv,
        target: None,
        summary: summary.to_owned(),
        content: format!("Body of {summary}"),
        ops,
    }
}

fn key(text: &str) -> std::result::Result<ItemKey, String> {
    ItemKey::parse(text).ok_or_else(|| format!("bad key {text}"))
}

#[test]
fn parses_the_exact_reply_format() -> Result {
    let parsed = parse_step(
        "MOVE: REVISE T002\nSUMMARY: The tide fact was wrong\nSTATE:\n+ fact: The tide is low at dawn\n\
         ~ H1: Open with the harbor\n- F1: contradicted by the task\nRECALL: tide harbor\nGET: T001, t2\n\
         NEXT: continue\nTHOUGHT:\nLine one.\n\nLine three: with a colon.",
    )
    .map_err(|error| error.to_string())?;
    assert_eq!(parsed.mv, Move::Revise);
    assert_eq!(parsed.target, Some(ThoughtId(2)));
    assert_eq!(parsed.summary, "The tide fact was wrong");
    assert_eq!(
        parsed.ops,
        vec![
            StateOp::Add {
                section: Section::Fact,
                text: "The tide is low at dawn".to_owned()
            },
            StateOp::Update {
                key: key("H1")?,
                text: "Open with the harbor".to_owned()
            },
            StateOp::Remove {
                key: key("F1")?,
                reason: "contradicted by the task".to_owned()
            },
        ]
    );
    assert_eq!(parsed.recall.as_deref(), Some("tide harbor"));
    assert_eq!(parsed.fetch, vec![ThoughtId(1), ThoughtId(2)]);
    assert!(!parsed.decide);
    assert_eq!(parsed.content, "Line one.\n\nLine three: with a colon.");
    assert!(parsed.warnings.is_empty());
    Ok(())
}

#[test]
fn tolerates_markdown_decoration_bullets_and_trailing_next() -> Result {
    let parsed = parse_step(
        "Sure, here is my step.\n**MOVE:** test\n**Summary**: Check H1 against the word limit\n\
         **STATE:**\n- + fact: The draft fits in 120 words\n* - H2: too long\nnonsense line\n\
         THOUGHT: Counting words.\nIt fits.\nNEXT: decide",
    )
    .map_err(|error| error.to_string())?;
    assert_eq!(parsed.mv, Move::Test);
    assert_eq!(parsed.summary, "Check H1 against the word limit");
    assert_eq!(parsed.ops.len(), 2);
    assert_eq!(parsed.warnings.len(), 1);
    assert!(parsed.decide);
    assert_eq!(parsed.content, "Counting words.\nIt fits.");
    Ok(())
}

#[test]
fn derives_a_missing_summary_and_reports_unusable_replies() -> Result {
    let parsed = parse_step("MOVE: OBSERVE\nTHOUGHT:\nThe task asks for a quiet scene.")
        .map_err(|error| error.to_string())?;
    assert_eq!(parsed.summary, "The task asks for a quiet scene.");
    assert_eq!(parse_step("Just prose."), Err(StepError::MissingMove));
    assert!(matches!(
        parse_step("MOVE: PONDER\nSUMMARY: x"),
        Err(StepError::UnknownMove(_))
    ));
    assert_eq!(parse_step("MOVE: TEST\nSTATE: none"), Err(StepError::Empty));
    Ok(())
}

#[test]
fn ledger_keeps_rejected_ideas_and_blocks_their_return() -> Result {
    let mut ledger = Ledger::default();
    ledger.begin_episode();
    let first = ledger.record(entry(
        Move::Hypothesize,
        "Open at the harbor",
        vec![
            StateOp::Add {
                section: Section::Hypothesis,
                text: "Open the scene at the busy harbor market".to_owned(),
            },
            StateOp::Add {
                section: Section::Unknown,
                text: "Which season is it".to_owned(),
            },
        ],
    ));
    assert_eq!(first.applied, vec!["added H1", "added U1"]);
    assert!(!first.evidence);
    let second = ledger.record(entry(
        Move::Test,
        "The market is not quiet",
        vec![
            StateOp::Remove {
                key: key("H1")?,
                reason: "a busy market is not quiet".to_owned(),
            },
            StateOp::Remove {
                key: key("U1")?,
                reason: String::new(),
            },
            StateOp::Add {
                section: Section::Hypothesis,
                text: "Open the scene at the busy harbor market at noon".to_owned(),
            },
            StateOp::Update {
                key: key("D9")?,
                text: "missing".to_owned(),
            },
        ],
    ));
    assert_eq!(second.applied, vec!["rejected H1", "resolved U1"]);
    assert_eq!(second.rejected.len(), 2);
    assert!(second.rejected[0].contains("repeats rejected H1"));
    assert!(second.evidence);
    assert_eq!(ledger.tombstones.len(), 1);
    assert!(ledger.items.is_empty());

    let view = ledger.render_view(ViewOptions {
        recent: 1,
        recent_content_bytes: 64,
        max_bytes: 4096,
    });
    assert!(
        view.contains("Rejected, do not retry:\n- H1: Open the scene at the busy harbor market")
    );
    assert!(view.contains("T002 TEST: The market is not quiet"));
    assert!(!view.contains("T001 HYPOTHESIZE"));
    assert!(view.contains("Stored but not shown: 1 earlier thought(s)"));

    let duplicate = ledger.record(entry(
        Move::Observe,
        "Facts",
        vec![
            StateOp::Add {
                section: Section::Fact,
                text: "The sea is green".to_owned(),
            },
            StateOp::Add {
                section: Section::Fact,
                text: "the sea is GREEN".to_owned(),
            },
        ],
    ));
    assert_eq!(duplicate.rejected, vec!["already recorded as F1"]);
    Ok(())
}

#[test]
fn recall_ranks_summaries_above_bodies_and_honors_exclusions() {
    let mut ledger = Ledger::default();
    ledger.begin_episode();
    for summary in ["Harbor opening", "Tide timing", "Harbor closing image"] {
        let _ = ledger.record(entry(Move::Hypothesize, summary, Vec::new()));
    }
    let hits = ledger.recall("harbor", 5, &[]);
    let ids: Vec<ThoughtId> = hits.iter().map(|thought| thought.id).collect();
    assert_eq!(ids, vec![ThoughtId(3), ThoughtId(1)]);
    let hits = ledger.recall("harbor T002", 5, &[ThoughtId(3)]);
    let ids: Vec<ThoughtId> = hits.iter().map(|thought| thought.id).collect();
    assert_eq!(ids, vec![ThoughtId(2), ThoughtId(1)]);
}

fn sample_ledger() -> Ledger {
    let mut ledger = Ledger::default();
    ledger.begin_episode();
    let _ = ledger.record(Entry {
        mv: Move::Observe,
        target: None,
        summary: "Read the task".to_owned(),
        content:
            "> quoted line\n\n  indented \u{96e8} `code`\n#### not a heading\nsummary: not a field"
                .to_owned(),
        ops: vec![
            StateOp::Add {
                section: Section::Constraint,
                text: "Keep it under 100 words: strictly".to_owned(),
            },
            StateOp::Add {
                section: Section::Hypothesis,
                text: "Use a lighthouse".to_owned(),
            },
        ],
    });
    let _ = ledger.record(Entry {
        mv: Move::Revise,
        target: Some(ThoughtId(1)),
        summary: "Lighthouse is a clich\u{e9}".to_owned(),
        content: "Prefer the tide.".to_owned(),
        ops: vec![StateOp::Remove {
            key: ItemKey {
                section: Section::Hypothesis,
                number: 1,
            },
            reason: "clich\u{e9}".to_owned(),
        }],
    });
    ledger
}

#[test]
fn codec_round_trips_losslessly_inside_surrounding_text() -> Result {
    let mut ledger = sample_ledger();
    ledger.thoughts[1].archived = true;
    ledger.thoughts[1].content.clear();
    let text = encode(&ledger);
    assert_eq!(text.len(), encoded_len(&ledger));
    let wrapped = format!("Earlier reasoning.\n\n{text}\nMore reasoning after.");
    let decoded = decode(&wrapped).ok_or("ledger did not decode")?;
    assert_eq!(decoded, ledger);
    assert_eq!(encode(&decoded), text);
    Ok(())
}

#[test]
fn codec_tolerates_whitespace_but_flags_edits_and_rejects_truncation() -> Result {
    let text = encode(&sample_ledger());
    let normalized = text.replace('\n', "  \r\n");
    let decoded = decode(&normalized).ok_or("normalized ledger did not decode")?;
    assert!(!decoded.edited);

    let edited = text.replace("Use a lighthouse", "Use a harbor");
    let decoded = decode(&edited).ok_or("edited ledger did not decode")?;
    assert!(decoded.edited);
    assert_eq!(decoded.tombstones[0].text, "Use a harbor");

    let cut = text
        .char_indices()
        .map(|(index, _)| index)
        .find(|&index| index >= text.len() / 2)
        .unwrap_or_default();
    assert!(decode(text.get(..cut).unwrap_or_default()).is_none());
    assert!(decode("no ledger here").is_none());

    let mut newer = sample_ledger();
    newer.begin_episode();
    let both = format!("{text}\n{}", encode(&newer));
    assert_eq!(decode(&both).map(|ledger| ledger.episode), Some(2));
    Ok(())
}

fn limits(max_steps: usize) -> Limits {
    Limits {
        max_steps,
        ..Limits::default()
    }
}

#[test]
fn session_forces_evidence_after_two_stalled_steps() {
    let mut session = Session::begin(None, limits(10));
    for summary in ["Idea one about boats", "Idea two about gulls"] {
        let reply = step(
            "HYPOTHESIZE",
            summary,
            &[&format!("+ hypothesis: {summary}")],
            "Speculation.",
        );
        assert!(matches!(session.accept(&reply), Accepted::Recorded(_)));
    }
    let prompt = session.prompt();
    assert!(
        prompt
            .instruction
            .contains("This move must be TEST or BRANCH.")
    );
    assert!(prompt.ledger_view.contains("- H2: Idea two about gulls"));
    let reply = step("OBSERVE", "Ignored the requirement", &[], "No test.");
    assert!(matches!(session.accept(&reply), Accepted::Recorded(_)));
    assert!(
        session
            .prompt()
            .instruction
            .contains("That step had to be TEST or BRANCH but was OBSERVE")
    );
}

#[test]
fn session_defers_an_untested_decision_once() {
    let mut session = Session::begin(None, limits(10));
    let decide = step(
        "DECIDE",
        "Go with the tide",
        &["+ decision: Use the tide"],
        "Done.",
    );
    assert!(matches!(session.accept(&decide), Accepted::Recorded(_)));
    assert!(
        session
            .prompt()
            .instruction
            .contains("No TEST has checked the decision yet. This move must be TEST.")
    );
    let test = step("TEST", "Tide fits the constraints", &[], "Checked.");
    assert!(matches!(session.accept(&test), Accepted::Recorded(_)));
    let decide = step("DECIDE", "Tide it is", &[], "Final.");
    assert_eq!(session.accept(&decide), Accepted::Finished(Finish::Decided));
    assert_eq!(session.finish(), Some(Finish::Decided));
    let material = session.answer_material();
    assert!(material.contains("because a decision was reached"));
    assert!(material.contains("- D1: Use the tide"));
    assert!(material.contains("Decisive thought T003 DECIDE: Tide it is"));
}

#[test]
fn session_retries_a_malformed_reply_once() {
    let mut session = Session::begin(None, limits(10));
    assert_eq!(session.accept("rambling"), Accepted::Retry);
    assert!(
        session
            .prompt()
            .instruction
            .contains("could not be recorded: the reply had no MOVE line.")
    );
    assert_eq!(
        session.accept("still rambling"),
        Accepted::Finished(Finish::Malformed)
    );
    assert_eq!(session.recorded(), 0);

    let mut session = Session::begin(None, limits(10));
    assert_eq!(session.accept("rambling"), Accepted::Retry);
    let reply = step("OBSERVE", "Recovered", &[], "Fine.");
    assert!(matches!(session.accept(&reply), Accepted::Recorded(_)));
    assert_eq!(session.accept("rambling"), Accepted::Retry);
}

#[test]
fn session_stops_at_the_step_budget_and_links_revisions() {
    let mut session = Session::begin(None, limits(2));
    let reply = step("OBSERVE", "First look", &["+ fact: It rains"], "Rain.");
    assert!(matches!(session.accept(&reply), Accepted::Recorded(_)));
    assert!(
        session
            .prompt()
            .instruction
            .contains("This is the last step")
    );
    let reply = step("REVISE T099", "Correct the first look", &[], "Drizzle.");
    assert_eq!(
        session.accept(&reply),
        Accepted::Finished(Finish::StepBudget)
    );
    let revision = &session.ledger().thoughts[1];
    assert_eq!(revision.target, Some(ThoughtId(1)));
    assert_eq!(session.calls(), 2);
}

#[test]
fn session_serves_two_stage_recall_in_the_next_prompt() {
    let mut session = Session::begin(None, limits(10));
    for summary in [
        "Harbor at dawn",
        "Gulls overhead",
        "Fog rolls in",
        "Boats return",
    ] {
        let reply = step(
            "OBSERVE",
            summary,
            &[&format!("+ fact: {summary}")],
            summary,
        );
        let _ = session.accept(&reply);
    }
    let reply =
        "MOVE: OBSERVE\nSUMMARY: Look back\nRECALL: harbor\nGET: T002\nTHOUGHT:\nRecalling.";
    let _ = session.accept(reply);
    let prompt = session.prompt();
    let retrieved = prompt.retrieved.unwrap_or_default();
    assert!(retrieved.contains("RECALL \"harbor\":\n- T001 OBSERVE: Harbor at dawn"));
    assert!(retrieved.contains("GET T002 OBSERVE: Gulls overhead\n  Gulls overhead"));
    assert!(!prompt.ledger_view.contains("T001 OBSERVE"));
    assert!(session.prompt().retrieved.is_some());
}

#[test]
fn documents_resume_as_a_new_episode_within_their_bound() -> Result {
    let mut session = Session::begin(None, limits(10));
    let reply = step(
        "OBSERVE",
        "Read the task",
        &["+ constraint: Under 100 words"],
        &"Long body line.\n".repeat(400),
    );
    let _ = session.accept(&reply);
    let document = session.document();
    let resumed = decode(&document).ok_or("document did not decode")?;
    assert_eq!(resumed.episode, 1);

    let mut next = Session::begin(Some(resumed), limits(10));
    assert!(
        next.prompt()
            .ledger_view
            .contains("- C1: Under 100 words (earlier turn)")
    );
    let reply = step("TEST", "Check length", &[], "Fits.");
    assert_eq!(next.accept(&reply), Accepted::Recorded(ThoughtId(2)));

    let mut tight = Session::begin(
        decode(&next.document()),
        Limits {
            document_bytes: 1_200,
            ..limits(10)
        },
    );
    let document = tight.document();
    assert!(document.len() <= 1_200, "{} bytes", document.len());
    let compacted = decode(&document).ok_or("compacted document did not decode")?;
    assert_eq!(compacted.episode, 3);
    assert!(compacted.thoughts[0].archived && compacted.thoughts[0].content.is_empty());
    Ok(())
}

#[test]
fn strip_removes_complete_ledger_blocks_and_preserves_surrounding_text() {
    let block = encode(&sample_ledger());
    assert_eq!(strip(&block), "");

    let single = format!("First reasoning.\n\n{block}\n\nAfter ledger.");
    assert_eq!(strip(&single), "First reasoning.\n\nAfter ledger.");

    let mut second = sample_ledger();
    second.begin_episode();
    let multiple = format!(
        "Alpha.\n\n{block}\nMiddle reasoning.\n{}\nOmega.",
        encode(&second)
    );
    assert_eq!(strip(&multiple), "Alpha.\n\nMiddle reasoning.\n\nOmega.");

    let cut = block
        .char_indices()
        .map(|(index, _)| index)
        .find(|&index| index >= block.len() / 2)
        .unwrap_or_default();
    let incomplete = format!("Prefix.\n{}", block.get(..cut).unwrap_or_default());
    assert_eq!(strip(&incomplete), incomplete.trim());

    let broken_and_valid = format!("<!-- bonsai-thinking v1 -->\nPartial\n\n{block}\nKept.");
    assert_eq!(
        strip(&broken_and_valid),
        "<!-- bonsai-thinking v1 -->\nPartial\n\nKept."
    );
}
