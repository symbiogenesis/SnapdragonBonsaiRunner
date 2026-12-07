//! Step controller: builds each prompt from the ledger, validates replies and
//! enforces the protocol's guardrails. It performs no I/O.

use super::codec;
use super::ledger::{Entry, Ledger, Move, Thought, ThoughtId, ViewOptions, clip_block};
use super::step::parse_step;
use std::fmt::Write as _;

/// Fixed bounds for one thinking session.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// Model calls, including a format retry.
    pub(crate) max_steps: usize,
    /// Latest thoughts shown in full in each step's view.
    pub(crate) recent: usize,
    pub(crate) recent_content_bytes: usize,
    pub(crate) view_bytes: usize,
    pub(crate) retrieval_bytes: usize,
    pub(crate) recall_limit: usize,
    pub(crate) fetch_limit: usize,
    /// Encoded ledger bound retained with the answer.
    pub(crate) document_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_steps: MAX_STEPS,
            recent: 3,
            recent_content_bytes: 1_200,
            view_bytes: 8 * 1024,
            retrieval_bytes: 4 * 1024,
            recall_limit: 5,
            fetch_limit: 3,
            document_bytes: 48 * 1024,
        }
    }
}

/// Default and largest step budget.
pub(crate) const MAX_STEPS: usize = 10;

/// Why thinking ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Finish {
    Decided,
    StepBudget,
    Malformed,
    Capacity,
}

impl Finish {
    const fn describe(self) -> &'static str {
        match self {
            Self::Decided => "a decision was reached",
            Self::StepBudget => "the step budget ran out before an explicit decision",
            Self::Malformed => "a step could not be recorded",
            Self::Capacity => "the context filled before an explicit decision",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Force {
    TestOrBranch,
    Test,
}

impl Force {
    const fn allows(self, mv: Move) -> bool {
        match self {
            Self::TestOrBranch => matches!(mv, Move::Test | Move::Branch),
            Self::Test => matches!(mv, Move::Test),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::TestOrBranch => "TEST or BRANCH",
            Self::Test => "TEST",
        }
    }
}

/// Result of one accepted model reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Accepted {
    Recorded(ThoughtId),
    Retry,
    Finished(Finish),
}

/// Material for one step request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepPrompt {
    /// Trusted controller instructions.
    pub(crate) instruction: String,
    /// Model-generated ledger view, to be framed as reference data.
    pub(crate) ledger_view: String,
    /// Thoughts the model asked to recall or read, if any.
    pub(crate) retrieved: Option<String>,
}

/// One bounded thinking episode over a persistent ledger.
pub(crate) struct Session {
    ledger: Ledger,
    limits: Limits,
    calls: usize,
    feedback: Vec<String>,
    retrieved: Option<String>,
    stalls: usize,
    force: Option<Force>,
    tested: bool,
    gate_used: bool,
    retry_pending: bool,
    finish: Option<Finish>,
}

impl Session {
    /// Continue `prior` (or start a fresh ledger) with a new episode.
    pub(crate) fn begin(prior: Option<Ledger>, limits: Limits) -> Self {
        let mut ledger = prior.unwrap_or_default();
        ledger.begin_episode();
        Self {
            ledger,
            limits: Limits {
                max_steps: limits.max_steps.clamp(1, MAX_STEPS),
                ..limits
            },
            calls: 0,
            feedback: Vec::new(),
            retrieved: None,
            stalls: 0,
            force: None,
            tested: false,
            gate_used: false,
            retry_pending: false,
            finish: None,
        }
    }

    /// Model calls made so far.
    pub(crate) const fn calls(&self) -> usize {
        self.calls
    }

    pub(crate) const fn finish(&self) -> Option<Finish> {
        self.finish
    }

    /// Thoughts recorded in this episode.
    pub(crate) fn recorded(&self) -> usize {
        self.ledger.episode_thoughts().count()
    }

    #[cfg(test)]
    pub(crate) const fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// End thinking early, for example when the context is full.
    pub(crate) fn stop(&mut self, finish: Finish) {
        self.finish.get_or_insert(finish);
    }

    fn view_options(&self) -> ViewOptions {
        ViewOptions {
            recent: self.limits.recent,
            recent_content_bytes: self.limits.recent_content_bytes,
            max_bytes: self.limits.view_bytes,
        }
    }

    /// Build the next step request.
    pub(crate) fn prompt(&self) -> StepPrompt {
        let step = self.calls + 1;
        let max = self.limits.max_steps;
        let mut instruction = format!(
            "Sequential thinking, step {step} of at most {max}. Work on the original task one move \
             at a time. Your earlier steps are stored outside your context in a thinking ledger; \
             the ledger view below is your memory of them. Rejected ideas stay listed so you do \
             not retry them.\n\nChoose exactly one move:\n"
        );
        for mv in Move::ALL {
            let _ = writeln!(instruction, "- {mv}: {}", mv.purpose());
        }
        instruction.push_str(
            "\nReply in exactly this format and nothing else:\n\
             MOVE: <one move; add the thought id for REVISE or BRANCH>\n\
             SUMMARY: <one line, at most 20 words>\n\
             STATE:\n\
             + <constraint|fact|hypothesis|decision|unknown>: <new item>\n\
             ~ <item id>: <replacement text>\n\
             - <item id>: <why it is rejected or resolved>\n\
             RECALL: <optional keywords to search all stored thoughts>\n\
             GET: <optional thought ids to read in full, e.g. T002 T005>\n\
             NEXT: continue or decide\n\
             THOUGHT:\n\
             <your reasoning for this one move, at most 200 words>\n\n\
             Leave STATE empty when nothing changes. Record a fact only when the task states it \
             or a TEST established it. Use DECIDE, with a decision item, when the approach is \
             settled.",
        );
        let remaining = max.saturating_sub(step);
        if remaining == 0 {
            instruction.push_str(
                "\n\nThis is the last step: use DECIDE and record the decision you will answer with.",
            );
        } else if remaining <= 2 {
            let _ = write!(
                instruction,
                "\n\nOnly {remaining} step(s) remain after this one; converge on a decision."
            );
        }
        if let Some(force) = self.force
            && remaining != 0
        {
            let reason = match force {
                Force::TestOrBranch => "The last two steps added no new evidence.",
                Force::Test => "No TEST has checked the decision yet.",
            };
            let _ = write!(
                instruction,
                "\n\n{reason} This move must be {}.",
                force.label()
            );
        }
        if !self.feedback.is_empty() {
            instruction.push_str("\n\nLedger notes from your previous step:");
            for note in &self.feedback {
                let _ = write!(instruction, "\n- {note}");
            }
        }
        StepPrompt {
            instruction,
            ledger_view: self.ledger.render_view(self.view_options()),
            retrieved: self.retrieved.clone(),
        }
    }

    /// Record one model reply and decide whether thinking continues.
    pub(crate) fn accept(&mut self, output: &str) -> Accepted {
        if let Some(finish) = self.finish {
            return Accepted::Finished(finish);
        }
        self.calls += 1;
        self.feedback.clear();
        self.retrieved = None;
        let last_call = self.calls >= self.limits.max_steps;
        let step = match parse_step(output) {
            Ok(step) => step,
            Err(error) => {
                if self.retry_pending || last_call {
                    self.finish = Some(Finish::Malformed);
                    return Accepted::Finished(Finish::Malformed);
                }
                self.retry_pending = true;
                self.feedback.push(format!(
                    "Your previous reply could not be recorded: {error} Use the exact reply format."
                ));
                return Accepted::Retry;
            }
        };
        self.retry_pending = false;

        let mut target = step.target.filter(|&id| self.ledger.thought(id).is_some());
        if step.mv.links_earlier() && target.is_none() {
            target = self.ledger.last_id();
            match (step.target, target) {
                (Some(asked), Some(latest)) => self.feedback.push(format!(
                    "{asked} does not exist; {} was linked to {latest}.",
                    step.mv
                )),
                (None, Some(latest)) => self
                    .feedback
                    .push(format!("{} named no thought; linked to {latest}.", step.mv)),
                (_, None) => self.feedback.push(format!(
                    "{} needs an earlier thought; none exists yet.",
                    step.mv
                )),
            }
        }
        if let Some(force) = self.force.take()
            && !force.allows(step.mv)
        {
            self.feedback.push(format!(
                "That step had to be {} but was {}; it was still recorded.",
                force.label(),
                step.mv
            ));
        }

        let repeated = self.ledger.repeats_summary(&step.summary);
        let recorded = self.ledger.record(Entry {
            mv: step.mv,
            target,
            summary: step.summary,
            content: step.content,
            ops: step.ops,
        });
        self.feedback.extend(step.warnings);
        if !recorded.applied.is_empty() {
            self.feedback
                .push(format!("Applied: {}.", recorded.applied.join(", ")));
        }
        for note in recorded.rejected {
            self.feedback.push(format!("Not applied: {note}."));
        }
        if repeated {
            self.feedback
                .push("That summary repeats an earlier thought for this task.".to_owned());
        }
        if step.mv == Move::Test {
            self.tested = true;
        }

        let evidence = matches!(
            step.mv,
            Move::Test | Move::Branch | Move::Merge | Move::Decide
        ) || recorded.evidence;
        if evidence && !repeated {
            self.stalls = 0;
        } else {
            self.stalls += 1;
        }
        if self.stalls >= 2 {
            self.stalls = 0;
            self.force = Some(Force::TestOrBranch);
        }

        self.retrieved = self.retrieve(step.recall.as_deref(), &step.fetch);

        if step.decide {
            if !self.tested && !self.gate_used && !last_call {
                self.gate_used = true;
                self.force = Some(Force::Test);
                self.feedback.push(
                    "Decision deferred: TEST it against the task constraints first.".to_owned(),
                );
                return Accepted::Recorded(recorded.id);
            }
            self.finish = Some(Finish::Decided);
            return Accepted::Finished(Finish::Decided);
        }
        if last_call {
            self.finish = Some(Finish::StepBudget);
            return Accepted::Finished(Finish::StepBudget);
        }
        Accepted::Recorded(recorded.id)
    }

    fn retrieve(&self, recall: Option<&str>, fetch: &[ThoughtId]) -> Option<String> {
        let mut out = String::new();
        if let Some(query) = recall {
            let shown: Vec<ThoughtId> = self
                .ledger
                .episode_thoughts()
                .rev()
                .take(self.limits.recent)
                .map(|thought| thought.id)
                .collect();
            let hits = self.ledger.recall(query, self.limits.recall_limit, &shown);
            let _ = writeln!(out, "RECALL \"{query}\":");
            if hits.is_empty() {
                out.push_str("- no matching stored thoughts\n");
            }
            for thought in hits {
                let _ = writeln!(out, "- {}: {}", thought.heading(), thought.summary);
            }
        }
        for &id in fetch.iter().take(self.limits.fetch_limit) {
            match self.ledger.thought(id) {
                Some(thought) => {
                    let _ = writeln!(out, "GET {}: {}", thought.heading(), thought.summary);
                    if thought.archived {
                        out.push_str("  (archived: only the summary was kept)\n");
                    }
                    for line in thought.content.lines() {
                        let _ = writeln!(out, "  {line}");
                    }
                }
                None => {
                    let _ = writeln!(out, "GET {id}: no such thought");
                }
            }
        }
        (!out.is_empty()).then(|| clip_block(&out, self.limits.retrieval_bytes))
    }

    /// Working material for the final answer: state plus the decisive thought.
    pub(crate) fn answer_material(&self) -> String {
        let finish = self.finish.unwrap_or(Finish::StepBudget);
        let mut out = format!(
            "Thinking ended after {} step(s) because {}.\n",
            self.calls,
            finish.describe()
        );
        self.ledger.render_state(&mut out);
        let decisive: Option<&Thought> = self
            .ledger
            .episode_thoughts()
            .rev()
            .find(|thought| thought.mv == Move::Decide)
            .or_else(|| self.ledger.episode_thoughts().next_back());
        if let Some(thought) = decisive {
            let _ = writeln!(
                out,
                "Decisive thought {}: {}",
                thought.heading(),
                thought.summary
            );
            for line in thought.content.lines() {
                let _ = writeln!(out, "  {line}");
            }
        }
        clip_block(&out, self.limits.view_bytes)
    }

    /// Compact the ledger to its document bound and encode it.
    pub(crate) fn document(&mut self) -> String {
        let limit = self.limits.document_bytes;
        self.ledger.compact(self.limits.recent, |ledger| {
            codec::encoded_len(ledger) <= limit
        });
        codec::encode(&self.ledger)
    }
}
