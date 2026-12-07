//! Append-only thought trace plus mutable working state and rejected ideas.

use std::fmt::{self, Write as _};

/// Longest single-line thought summary retained, in characters.
pub(crate) const MAX_SUMMARY_CHARS: usize = 240;
/// Longest thought body retained, in bytes.
pub(crate) const MAX_CONTENT_BYTES: usize = 4 * 1024;
/// Longest working-state item or rejection reason, in characters.
pub(crate) const MAX_ITEM_CHARS: usize = 400;
/// Active working-state items retained across episodes.
pub(crate) const MAX_STATE_ITEMS: usize = 48;
/// Rejected ideas retained so they are not retried.
pub(crate) const MAX_TOMBSTONES: usize = 32;
/// Thoughts retained before the oldest are evicted.
pub(crate) const MAX_THOUGHTS: usize = 512;

/// One reasoning move. Each step records exactly one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Move {
    Observe,
    Decompose,
    Hypothesize,
    Test,
    Revise,
    Branch,
    Merge,
    Decide,
}

impl Move {
    /// Every move in protocol order.
    pub(crate) const ALL: [Self; 8] = [
        Self::Observe,
        Self::Decompose,
        Self::Hypothesize,
        Self::Test,
        Self::Revise,
        Self::Branch,
        Self::Merge,
        Self::Decide,
    ];

    /// Upper-case protocol keyword.
    pub(crate) const fn keyword(self) -> &'static str {
        match self {
            Self::Observe => "OBSERVE",
            Self::Decompose => "DECOMPOSE",
            Self::Hypothesize => "HYPOTHESIZE",
            Self::Test => "TEST",
            Self::Revise => "REVISE",
            Self::Branch => "BRANCH",
            Self::Merge => "MERGE",
            Self::Decide => "DECIDE",
        }
    }

    /// One-line protocol description shown to the model.
    pub(crate) const fn purpose(self) -> &'static str {
        match self {
            Self::Observe => "extract a relevant fact or constraint from the task",
            Self::Decompose => "split the problem into smaller questions",
            Self::Hypothesize => "propose a candidate approach or answer",
            Self::Test => "check a hypothesis against the task, the facts or a worked example",
            Self::Revise => {
                "correct an earlier thought, naming it (REVISE T003); the original stays"
            }
            Self::Branch => "explore an alternative to an earlier thought (BRANCH T002)",
            Self::Merge => "combine or choose between explored alternatives",
            Self::Decide => "commit to the final approach; this ends thinking",
        }
    }

    /// Parse a keyword case-insensitively.
    pub(crate) fn parse(word: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|candidate| candidate.keyword().eq_ignore_ascii_case(word))
    }

    /// Whether the move refers to an earlier thought.
    pub(crate) const fn links_earlier(self) -> bool {
        matches!(self, Self::Revise | Self::Branch)
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.keyword())
    }
}

/// Stable, never-reused thought identifier rendered as `T001`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ThoughtId(pub(crate) u32);

impl ThoughtId {
    /// Parse `T7`, `t007` or `T007`, ignoring surrounding punctuation.
    pub(crate) fn parse(token: &str) -> Option<Self> {
        let token = token.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        let digits = token.strip_prefix(['T', 't'])?;
        if digits.is_empty() || digits.len() > 9 || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        digits.parse().ok().filter(|&number| number > 0).map(Self)
    }

    /// Every distinct identifier mentioned in free text, in order of appearance.
    pub(crate) fn scan(text: &str) -> Vec<Self> {
        let mut ids = Vec::new();
        for token in text.split(|c: char| !c.is_ascii_alphanumeric()) {
            if let Some(id) = Self::parse(token)
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        ids
    }
}

impl fmt::Display for ThoughtId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "T{:03}", self.0)
    }
}

/// Working-state section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Section {
    Constraint,
    Fact,
    Hypothesis,
    Decision,
    Unknown,
}

impl Section {
    /// Every section in rendering order.
    pub(crate) const ALL: [Self; 5] = [
        Self::Constraint,
        Self::Fact,
        Self::Hypothesis,
        Self::Decision,
        Self::Unknown,
    ];

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Constraint => 0,
            Self::Fact => 1,
            Self::Hypothesis => 2,
            Self::Decision => 3,
            Self::Unknown => 4,
        }
    }

    /// Single-letter item prefix.
    pub(crate) const fn prefix(self) -> char {
        match self {
            Self::Constraint => 'C',
            Self::Fact => 'F',
            Self::Hypothesis => 'H',
            Self::Decision => 'D',
            Self::Unknown => 'U',
        }
    }

    /// Human-readable heading.
    pub(crate) const fn heading(self) -> &'static str {
        match self {
            Self::Constraint => "Constraints",
            Self::Fact => "Facts",
            Self::Hypothesis => "Hypotheses",
            Self::Decision => "Decisions",
            Self::Unknown => "Open questions",
        }
    }

    /// Protocol keyword used in `+ keyword: text` operations.
    pub(crate) const fn keyword(self) -> &'static str {
        match self {
            Self::Constraint => "constraint",
            Self::Fact => "fact",
            Self::Hypothesis => "hypothesis",
            Self::Decision => "decision",
            Self::Unknown => "unknown",
        }
    }

    /// Parse a keyword, plural, common synonym or single-letter prefix.
    pub(crate) fn parse(word: &str) -> Option<Self> {
        let word = word
            .trim_matches(|c: char| !c.is_ascii_alphanumeric())
            .to_ascii_lowercase();
        Some(match word.as_str() {
            "c" | "constraint" | "constraints" | "requirement" | "requirements" => Self::Constraint,
            "f" | "fact" | "facts" | "evidence" => Self::Fact,
            "h" | "hypothesis" | "hypotheses" | "idea" | "candidate" => Self::Hypothesis,
            "d" | "decision" | "decisions" => Self::Decision,
            "u" | "unknown" | "unknowns" | "question" | "questions" => Self::Unknown,
            _ => return None,
        })
    }

    pub(crate) fn from_prefix(prefix: char) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|section| section.prefix() == prefix.to_ascii_uppercase())
    }

    /// Removed items leave a tombstone unless they were open questions.
    pub(crate) const fn tombstones(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    /// Additions that count as new evidence rather than speculation.
    pub(crate) const fn is_evidence(self) -> bool {
        matches!(self, Self::Constraint | Self::Fact | Self::Decision)
    }
}

/// Working-state item key rendered as `H2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ItemKey {
    pub(crate) section: Section,
    pub(crate) number: u32,
}

impl ItemKey {
    /// Parse `H2` or `h2`, ignoring surrounding punctuation.
    pub(crate) fn parse(token: &str) -> Option<Self> {
        let token = token.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        let mut chars = token.chars();
        let section = Section::from_prefix(chars.next()?)?;
        let digits = chars.as_str();
        if digits.is_empty() || digits.len() > 9 || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let number = digits.parse().ok().filter(|&number| number > 0)?;
        Some(Self { section, number })
    }
}

impl fmt::Display for ItemKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.section.prefix(), self.number)
    }
}

/// Active working-state entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StateItem {
    pub(crate) key: ItemKey,
    pub(crate) text: String,
    pub(crate) source: ThoughtId,
    pub(crate) episode: u32,
}

/// Rejected idea retained so that it is not proposed again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tombstone {
    pub(crate) key: ItemKey,
    pub(crate) text: String,
    pub(crate) reason: String,
    pub(crate) source: ThoughtId,
    pub(crate) episode: u32,
}

/// Immutable trace entry. Only compaction may later drop its body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Thought {
    pub(crate) id: ThoughtId,
    pub(crate) episode: u32,
    pub(crate) mv: Move,
    pub(crate) target: Option<ThoughtId>,
    pub(crate) summary: String,
    pub(crate) content: String,
    pub(crate) archived: bool,
}

impl Thought {
    /// `T004 REVISE re T002` style heading.
    pub(crate) fn heading(&self) -> String {
        match self.target {
            Some(target) => format!("{} {} re {target}", self.id, self.mv),
            None => format!("{} {}", self.id, self.mv),
        }
    }
}

/// Working-state mutation requested by one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StateOp {
    Add { section: Section, text: String },
    Update { key: ItemKey, text: String },
    Remove { key: ItemKey, reason: String },
}

/// A validated step ready to append.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) mv: Move,
    pub(crate) target: Option<ThoughtId>,
    pub(crate) summary: String,
    pub(crate) content: String,
    pub(crate) ops: Vec<StateOp>,
}

/// Result of appending one thought.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Recorded {
    pub(crate) id: ThoughtId,
    pub(crate) applied: Vec<String>,
    pub(crate) rejected: Vec<String>,
    /// A fact, constraint or decision was added, or an item was rejected or resolved.
    pub(crate) evidence: bool,
}

/// Rendering bounds for the working view.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ViewOptions {
    pub(crate) recent: usize,
    pub(crate) recent_content_bytes: usize,
    pub(crate) max_bytes: usize,
}

/// External chain-of-thought store: append-only trace plus current state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ledger {
    /// Current episode; each user turn that thinks starts a new one.
    pub(crate) episode: u32,
    pub(crate) next_thought: u32,
    pub(crate) next_item: [u32; 5],
    pub(crate) thoughts: Vec<Thought>,
    pub(crate) items: Vec<StateItem>,
    pub(crate) tombstones: Vec<Tombstone>,
    /// The decoded document's checksum did not match; it was edited outside Bonsai.
    pub(crate) edited: bool,
}

impl Default for Ledger {
    fn default() -> Self {
        Self {
            episode: 0,
            next_thought: 1,
            next_item: [1; 5],
            thoughts: Vec::new(),
            items: Vec::new(),
            tombstones: Vec::new(),
            edited: false,
        }
    }
}

impl Ledger {
    /// Start a new episode while keeping the store, state and rejected ideas.
    pub(crate) fn begin_episode(&mut self) {
        self.episode = self.episode.saturating_add(1);
    }

    pub(crate) fn thought(&self, id: ThoughtId) -> Option<&Thought> {
        self.thoughts.iter().find(|thought| thought.id == id)
    }

    pub(crate) fn last_id(&self) -> Option<ThoughtId> {
        self.thoughts.last().map(|thought| thought.id)
    }

    /// Thoughts recorded during the current episode.
    pub(crate) fn episode_thoughts(&self) -> impl DoubleEndedIterator<Item = &Thought> {
        self.thoughts
            .iter()
            .filter(move |thought| thought.episode == self.episode)
    }

    /// Whether `summary` restates a thought already recorded this episode.
    pub(crate) fn repeats_summary(&self, summary: &str) -> bool {
        let query = terms(summary);
        !query.is_empty()
            && self
                .episode_thoughts()
                .any(|thought| similar(&query, &terms(&thought.summary), 8))
    }

    /// Append one thought and apply its state operations individually.
    pub(crate) fn record(&mut self, entry: Entry) -> Recorded {
        let id = ThoughtId(self.next_thought.max(1));
        self.next_thought = id.0.saturating_add(1);
        let target = entry
            .target
            .filter(|&target| self.thought(target).is_some());
        self.thoughts.push(Thought {
            id,
            episode: self.episode,
            mv: entry.mv,
            target,
            summary: clip_line(&entry.summary, MAX_SUMMARY_CHARS),
            content: clip_block(&entry.content, MAX_CONTENT_BYTES),
            archived: false,
        });
        let mut recorded = Recorded {
            id,
            applied: Vec::new(),
            rejected: Vec::new(),
            evidence: false,
        };
        for op in entry.ops {
            match self.apply(op, id) {
                Ok((note, evidence)) => {
                    recorded.evidence |= evidence;
                    recorded.applied.push(note);
                }
                Err(note) => recorded.rejected.push(note),
            }
        }
        if self.thoughts.len() > MAX_THOUGHTS {
            let excess = self.thoughts.len() - MAX_THOUGHTS;
            drop(self.thoughts.drain(..excess));
        }
        recorded
    }

    fn apply(&mut self, op: StateOp, source: ThoughtId) -> Result<(String, bool), String> {
        match op {
            StateOp::Add { section, text } => self.add(section, &text, source),
            StateOp::Update { key, text } => {
                let text = clip_line(&text, MAX_ITEM_CHARS);
                if text.is_empty() {
                    return Err(format!("empty replacement for {key} ignored"));
                }
                let episode = self.episode;
                let item = self
                    .items
                    .iter_mut()
                    .find(|item| item.key == key)
                    .ok_or_else(|| format!("{key} is not in the working state"))?;
                item.text = text;
                item.source = source;
                item.episode = episode;
                Ok((format!("updated {key}"), key.section.is_evidence()))
            }
            StateOp::Remove { key, reason } => {
                let index = self
                    .items
                    .iter()
                    .position(|item| item.key == key)
                    .ok_or_else(|| format!("{key} is not in the working state"))?;
                let item = self.items.remove(index);
                if !key.section.tombstones() {
                    return Ok((format!("resolved {key}"), true));
                }
                let reason = clip_line(&reason, MAX_ITEM_CHARS);
                self.tombstones.push(Tombstone {
                    key,
                    text: item.text,
                    reason: if reason.is_empty() {
                        "no reason given".to_owned()
                    } else {
                        reason
                    },
                    source,
                    episode: self.episode,
                });
                if self.tombstones.len() > MAX_TOMBSTONES {
                    let excess = self.tombstones.len() - MAX_TOMBSTONES;
                    drop(self.tombstones.drain(..excess));
                }
                Ok((format!("rejected {key}"), true))
            }
        }
    }

    fn add(
        &mut self,
        section: Section,
        text: &str,
        source: ThoughtId,
    ) -> Result<(String, bool), String> {
        let text = clip_line(text, MAX_ITEM_CHARS);
        if text.is_empty() {
            return Err(format!("empty {} ignored", section.keyword()));
        }
        let new_terms = terms(&text);
        if section.tombstones()
            && let Some(dead) = self.tombstones.iter().rev().find(|dead| {
                dead.key.section.tombstones() && similar(&new_terms, &terms(&dead.text), 6)
            })
        {
            return Err(format!(
                "\"{}\" repeats rejected {} ({}); not added",
                clip_line(&text, 60),
                dead.key,
                clip_line(&dead.reason, 80)
            ));
        }
        if let Some(existing) = self
            .items
            .iter()
            .find(|item| item.key.section == section && similar(&new_terms, &terms(&item.text), 9))
        {
            return Err(format!("already recorded as {}", existing.key));
        }
        if self.items.len() >= MAX_STATE_ITEMS {
            match self
                .items
                .iter()
                .position(|item| item.episode < self.episode)
            {
                Some(index) => drop(self.items.remove(index)),
                None => {
                    return Err("working state is full; remove or update an item first".to_owned());
                }
            }
        }
        let slot = &mut self.next_item[section.index()];
        let number = (*slot).max(1);
        *slot = number.saturating_add(1);
        let key = ItemKey { section, number };
        self.items.push(StateItem {
            key,
            text,
            source,
            episode: self.episode,
        });
        Ok((format!("added {key}"), section.is_evidence()))
    }

    /// Render the working state and rejected ideas without the trace.
    pub(crate) fn render_state(&self, out: &mut String) {
        if self.edited {
            out.push_str(
                "Note: this ledger was edited outside Bonsai; verify it against the task.\n",
            );
        }
        if self.items.is_empty() && self.tombstones.is_empty() {
            out.push_str("Working state: empty.\n");
            return;
        }
        for section in Section::ALL {
            let mut items = self
                .items
                .iter()
                .filter(|item| item.key.section == section)
                .peekable();
            if items.peek().is_none() {
                continue;
            }
            let _ = writeln!(out, "{}:", section.heading());
            for item in items {
                let earlier = if item.episode < self.episode {
                    " (earlier turn)"
                } else {
                    ""
                };
                let _ = writeln!(out, "- {}: {}{earlier}", item.key, item.text);
            }
        }
        if !self.tombstones.is_empty() {
            out.push_str("Rejected, do not retry:\n");
            for dead in &self.tombstones {
                let _ = writeln!(
                    out,
                    "- {}: {} (because: {})",
                    dead.key, dead.text, dead.reason
                );
            }
        }
    }

    /// Bounded working view: state, rejected ideas and the latest thoughts.
    pub(crate) fn render_view(&self, options: ViewOptions) -> String {
        let mut out = String::new();
        self.render_state(&mut out);
        let episode: Vec<&Thought> = self.episode_thoughts().collect();
        let shown = episode.len().min(options.recent);
        let hidden_now = episode.len() - shown;
        let hidden_before = self.thoughts.len() - episode.len();
        if shown == 0 {
            out.push_str("No thoughts recorded yet for this task.\n");
        } else {
            out.push_str("Latest thoughts:\n");
            for thought in &episode[episode.len() - shown..] {
                let _ = writeln!(out, "{}: {}", thought.heading(), thought.summary);
                if !thought.content.is_empty() {
                    for line in clip_block(&thought.content, options.recent_content_bytes).lines() {
                        let _ = writeln!(out, "  {line}");
                    }
                }
            }
        }
        if hidden_now != 0 || hidden_before != 0 {
            let _ = writeln!(
                out,
                "Stored but not shown: {hidden_now} earlier thought(s) for this task and \
                 {hidden_before} from earlier turns. Use RECALL or GET to read them."
            );
        }
        clip_block(&out, options.max_bytes)
    }

    /// Keyword search over stored thoughts. Returns the best matches, newest first on ties.
    pub(crate) fn recall(&self, query: &str, limit: usize, exclude: &[ThoughtId]) -> Vec<&Thought> {
        let query_terms = terms(query);
        let named = ThoughtId::scan(query);
        let mut scored: Vec<(usize, &Thought)> = self
            .thoughts
            .iter()
            .filter(|thought| !exclude.contains(&thought.id))
            .filter_map(|thought| {
                let summary = terms(&thought.summary);
                let content = terms(&thought.content);
                let mut score = 0_usize;
                for term in &query_terms {
                    if summary.binary_search(term).is_ok() {
                        score += 3;
                    }
                    if content.binary_search(term).is_ok() {
                        score += 1;
                    }
                    if term.eq_ignore_ascii_case(thought.mv.keyword()) {
                        score += 2;
                    }
                }
                if named.contains(&thought.id) {
                    score += 10;
                }
                (score != 0).then_some((score, thought))
            })
            .collect();
        scored.sort_by(|left, right| right.0.cmp(&left.0).then(right.1.id.cmp(&left.1.id)));
        scored
            .into_iter()
            .take(limit)
            .map(|(_, thought)| thought)
            .collect()
    }

    /// Shrink the store until `fits` accepts it: archive old bodies first, then
    /// evict the oldest earlier-turn thoughts, rejected ideas and state items.
    pub(crate) fn compact(&mut self, protected_recent: usize, mut fits: impl FnMut(&Self) -> bool) {
        if fits(self) {
            return;
        }
        let protected: Vec<ThoughtId> = {
            let mut ids: Vec<ThoughtId> = self
                .episode_thoughts()
                .rev()
                .take(protected_recent)
                .map(|thought| thought.id)
                .collect();
            ids.extend(
                self.episode_thoughts()
                    .filter(|thought| thought.mv == Move::Decide)
                    .map(|thought| thought.id),
            );
            ids
        };
        let current = self.episode;
        for pass in 0..2 {
            loop {
                let Some(thought) = self.thoughts.iter_mut().find(|thought| {
                    !thought.archived
                        && !thought.content.is_empty()
                        && (pass == 1 || !protected.contains(&thought.id))
                }) else {
                    break;
                };
                thought.content.clear();
                thought.archived = true;
                if fits(self) {
                    return;
                }
            }
            if pass == 0 {
                while let Some(index) = self
                    .thoughts
                    .iter()
                    .position(|thought| thought.episode < current)
                {
                    drop(self.thoughts.remove(index));
                    if fits(self) {
                        return;
                    }
                }
                while !self.tombstones.is_empty() {
                    drop(self.tombstones.remove(0));
                    if fits(self) {
                        return;
                    }
                }
                while let Some(index) = self.items.iter().position(|item| item.episode < current) {
                    drop(self.items.remove(index));
                    if fits(self) {
                        return;
                    }
                }
            }
        }
        while self.thoughts.len() > 1 && !fits(self) {
            drop(self.thoughts.remove(0));
        }
    }
}

/// Collapse whitespace to one line and clip to `max_chars` characters.
pub(crate) fn clip_line(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    let mut out: String = collapsed
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    out.truncate(out.trim_end().len());
    out.push('…');
    out
}

/// Normalize line endings, trim trailing whitespace per line, collapse blank
/// runs and clip to `max_bytes` on a character boundary.
pub(crate) fn clip_block(text: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    let mut blank = false;
    for line in text.trim().lines() {
        let line = line.trim_end();
        if line.is_empty() {
            if blank {
                continue;
            }
            blank = true;
        } else {
            blank = false;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
    }
    if out.len() <= max_bytes {
        return out;
    }
    const MARK: &str = "\n[truncated]";
    let mut end = max_bytes.saturating_sub(MARK.len());
    while end > 0 && !out.is_char_boundary(end) {
        end -= 1;
    }
    out.truncate(end);
    out.truncate(out.trim_end().len());
    out.push_str(MARK);
    out
}

/// Sorted, deduplicated lower-case terms of at least three characters.
pub(crate) fn terms(text: &str) -> Vec<String> {
    let mut terms: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| word.chars().count() >= 3)
        .map(str::to_lowercase)
        .collect();
    terms.sort_unstable();
    terms.dedup();
    terms
}

/// Jaccard similarity of sorted term sets is at least `tenths` / 10.
fn similar(left: &[String], right: &[String], tenths: usize) -> bool {
    if left.is_empty() || right.is_empty() {
        return false;
    }
    let (mut i, mut j, mut shared) = (0, 0, 0_usize);
    while let (Some(a), Some(b)) = (left.get(i), right.get(j)) {
        match a.cmp(b) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = left.len() + right.len() - shared;
    shared * 10 >= union * tenths
}
