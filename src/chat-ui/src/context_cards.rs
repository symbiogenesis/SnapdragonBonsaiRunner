//! Deterministic, prefix-stable persistent instructions and keyword-triggered context cards.

use crate::client::Message;
use crate::context::{text_units, units_to_tokens};
pub(crate) use crate::prompt_compact::contains_control_tokens;

pub(crate) const MAX_CARDS: usize = 64;
pub(crate) const MAX_INSTRUCTIONS_CHARS: usize = 2_048;
pub(crate) const MAX_CARD_TITLE_CHARS: usize = 64;
pub(crate) const MAX_CARD_CONTENT_CHARS: usize = 1_536;
pub(crate) const MAX_CARD_TRIGGERS: usize = 16;
pub(crate) const MAX_CARD_TRIGGER_CHARS: usize = 64;
pub(crate) const MIN_TOKEN_BUDGET: usize = 128;
pub(crate) const DEFAULT_TOKEN_BUDGET: usize = 1_024;
pub(crate) const MAX_TOKEN_BUDGET: usize = 4_096;
pub(crate) const SCAN_HISTORY_MESSAGES: usize = 4;

const fn default_token_budget() -> usize {
    DEFAULT_TOKEN_BUDGET
}

const fn default_true() -> bool {
    true
}

/// User-authored persistent memory card injected deterministically when pinned or triggered.
#[derive(Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ContextCard {
    pub(crate) id: u64,
    pub(crate) title: String,
    #[serde(default)]
    pub(crate) triggers: Vec<String>,
    pub(crate) content: String,
    #[serde(default)]
    pub(crate) pinned: bool,
    #[serde(default = "default_true")]
    pub(crate) enabled: bool,
}

impl ContextCard {
    pub(crate) fn has_control_tokens(&self) -> bool {
        contains_control_tokens(&self.title) || contains_control_tokens(&self.content)
    }

    fn valid(&self) -> bool {
        self.title.chars().count() <= MAX_CARD_TITLE_CHARS
            && self.content.chars().count() <= MAX_CARD_CONTENT_CHARS
            && self.triggers.len() <= MAX_CARD_TRIGGERS
            && self
                .triggers
                .iter()
                .all(|trigger| trigger.chars().count() <= MAX_CARD_TRIGGER_CHARS)
    }
}

/// Device workspace memory preferences, standing instructions and bounded card deck.
#[derive(Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MemoryStore {
    #[serde(default)]
    pub(crate) persistent_instructions: String,
    #[serde(default)]
    pub(crate) cards: Vec<ContextCard>,
    #[serde(default = "default_token_budget")]
    pub(crate) token_budget: usize,
    #[serde(default)]
    pub(crate) next_card_id: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) search_conversations: bool,
}

impl Default for MemoryStore {
    fn default() -> Self {
        Self {
            persistent_instructions: String::new(),
            cards: Vec::new(),
            token_budget: DEFAULT_TOKEN_BUDGET,
            next_card_id: 0,
            search_conversations: false,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CardDecision {
    IncludedPinned,
    IncludedMatched(String),
    SkippedDisabled,
    SkippedEmpty,
    SkippedNoMatch,
    SkippedControlToken,
    SkippedBudgetExceeded,
}

impl CardDecision {
    pub(crate) fn describe(&self) -> String {
        match self {
            Self::IncludedPinned => "Included (pinned)".to_owned(),
            Self::IncludedMatched(trigger) => format!("Included (matched \"{trigger}\")"),
            Self::SkippedDisabled => "Skipped (disabled)".to_owned(),
            Self::SkippedEmpty => "Skipped (empty)".to_owned(),
            Self::SkippedNoMatch => "Skipped (no keyword match)".to_owned(),
            Self::SkippedControlToken => "Blocked (contains reserved control token)".to_owned(),
            Self::SkippedBudgetExceeded => "Skipped (memory token budget full)".to_owned(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CardReport {
    pub(crate) card_id: u64,
    pub(crate) title: String,
    pub(crate) decision: CardDecision,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ResolvedMemory {
    /// Persistent instructions and pinned cards kept immutable in the system prompt.
    pub(crate) pinned_appendix: Option<String>,
    /// Keyword-triggered cards attached only to the current user turn on the wire.
    pub(crate) triggered_appendix: Option<String>,
    pub(crate) estimated_tokens: usize,
    pub(crate) instructions_included: bool,
    pub(crate) instructions_rejected_control: bool,
    pub(crate) instructions_rejected_budget: bool,
    pub(crate) reports: Vec<CardReport>,
}

#[derive(Default)]
struct MemoryAppendix {
    text: Option<String>,
    units: usize,
}

impl MemoryAppendix {
    fn estimated_tokens(&self) -> usize {
        units_to_tokens(self.units)
    }

    fn append_with_budget(&mut self, section: &str, budget: usize) -> bool {
        let separator = if self.text.is_some() { "\n\n" } else { "" };
        let units = self
            .units
            .saturating_add(text_units(separator))
            .saturating_add(text_units(section));
        if units_to_tokens(units) > budget {
            return false;
        }
        let text = self.text.get_or_insert_with(String::new);
        text.push_str(separator);
        text.push_str(section);
        self.units = units;
        true
    }
}

fn fold_unicode_case(text: &str) -> String {
    let lower = text.to_lowercase();
    if lower.contains('ß') {
        lower.replace('ß', "ss")
    } else {
        lower
    }
}

fn find_word_boundary_match(haystack_folded: &str, trigger: &str) -> bool {
    let trimmed = trigger.trim();
    if trimmed.is_empty() {
        return false;
    }
    let needle = fold_unicode_case(trimmed);
    let starts_alnum = needle.chars().next().is_some_and(char::is_alphanumeric);
    let ends_alnum = needle
        .chars()
        .next_back()
        .is_some_and(char::is_alphanumeric);
    for (start, _) in haystack_folded.match_indices(&needle) {
        let end = start.saturating_add(needle.len());
        let start_ok = !starts_alnum
            || haystack_folded[..start]
                .chars()
                .next_back()
                .is_none_or(|ch| !ch.is_alphanumeric());
        let end_ok = !ends_alnum
            || haystack_folded[end..]
                .chars()
                .next()
                .is_none_or(|ch| !ch.is_alphanumeric());
        if start_ok && end_ok {
            return true;
        }
    }
    false
}

fn format_card_section(card: &ContextCard) -> String {
    let title = card.title.trim();
    let body = crate::prompt_compact::compact_prompt_text(&card.content);
    if title.is_empty() {
        body
    } else {
        format!("[Context: {title}]\n{body}")
    }
}

impl MemoryStore {
    pub(crate) fn is_default_empty(&self) -> bool {
        self.persistent_instructions.is_empty()
            && self.cards.is_empty()
            && self.token_budget == DEFAULT_TOKEN_BUDGET
            && self.next_card_id == 0
            && !self.search_conversations
    }

    pub(crate) fn valid(&self) -> bool {
        if !(MIN_TOKEN_BUDGET..=MAX_TOKEN_BUDGET).contains(&self.token_budget)
            || self.persistent_instructions.chars().count() > MAX_INSTRUCTIONS_CHARS
            || self.cards.len() > MAX_CARDS
        {
            return false;
        }
        let mut seen = std::collections::HashSet::with_capacity(self.cards.len());
        self.cards
            .iter()
            .all(|card| card.id < self.next_card_id && seen.insert(card.id) && card.valid())
    }

    pub(crate) fn add_card(
        &mut self,
        title: &str,
        triggers_csv: &str,
        content: &str,
        pinned: bool,
    ) -> Result<(), &'static str> {
        if self.cards.len() >= MAX_CARDS {
            return Err("Reached the 64-card limit.");
        }
        let title = title.trim();
        let content = content.trim();
        if title.is_empty() || content.is_empty() {
            return Err("Enter both a card title and content.");
        }
        if title.chars().count() > MAX_CARD_TITLE_CHARS {
            return Err("Card title exceeds 64 characters.");
        }
        if content.chars().count() > MAX_CARD_CONTENT_CHARS {
            return Err("Card content exceeds 1,536 characters.");
        }
        let triggers: Vec<String> = triggers_csv
            .split([',', ';'])
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(str::to_owned)
            .collect();
        if triggers.len() > MAX_CARD_TRIGGERS {
            return Err("Use at most 16 comma-separated keyword triggers.");
        }
        if triggers
            .iter()
            .any(|item| item.chars().count() > MAX_CARD_TRIGGER_CHARS)
        {
            return Err("Each keyword trigger must be 64 characters or shorter.");
        }
        if !pinned && triggers.is_empty() {
            return Err("Unpinned cards require at least one keyword trigger.");
        }
        if contains_control_tokens(title) || contains_control_tokens(content) {
            return Err("Card text cannot contain reserved control tokens.");
        }
        let id = self.next_card_id;
        self.next_card_id = self.next_card_id.saturating_add(1);
        self.cards.push(ContextCard {
            id,
            title: title.to_owned(),
            triggers,
            content: content.to_owned(),
            pinned,
            enabled: true,
        });
        Ok(())
    }

    pub(crate) fn remove_card(&mut self, id: u64) {
        self.cards.retain(|card| card.id != id);
    }

    pub(crate) fn resolve(&self, history: &[Message], draft: &str) -> ResolvedMemory {
        self.resolve_with_scan(|| {
            let mut text = String::new();
            let start = history.len().saturating_sub(SCAN_HISTORY_MESSAGES);
            for message in &history[start..] {
                text.push_str(&message.content);
                text.push('\n');
            }
            text.push_str(draft);
            fold_unicode_case(&text)
        })
    }

    fn resolve_with_scan(&self, scan: impl FnOnce() -> String) -> ResolvedMemory {
        if self.persistent_instructions.is_empty() && self.cards.is_empty() {
            return ResolvedMemory::default();
        }

        let mut resolved = ResolvedMemory {
            reports: vec![
                CardReport {
                    card_id: 0,
                    title: String::new(),
                    decision: CardDecision::SkippedNoMatch,
                };
                self.cards.len()
            ],
            ..ResolvedMemory::default()
        };
        let mut pinned_appendix = MemoryAppendix::default();
        let mut triggered_appendix = MemoryAppendix::default();

        let instr = self.persistent_instructions.trim();
        if !instr.is_empty() {
            let compacted = crate::prompt_compact::compact_prompt_text(instr);
            if contains_control_tokens(instr) || contains_control_tokens(&compacted) {
                resolved.instructions_rejected_control = true;
            } else if !compacted.is_empty() {
                let section = format!("[Persistent instructions]\n{compacted}");
                if pinned_appendix.append_with_budget(&section, self.token_budget) {
                    resolved.instructions_included = true;
                } else {
                    resolved.instructions_rejected_budget = true;
                }
            }
        }

        // Draft edits refresh this estimate. Only keyword triggers need to
        // copy and fold the draft and recent history, once per resolution.
        let scan_lower = std::cell::LazyCell::new(scan);

        // Pinned cards evaluate before triggered cards in stable `id` order so
        // KV/GDN prefixes stay unchanged across conversational turns.
        let mut ordered: Vec<(usize, &ContextCard)> = self.cards.iter().enumerate().collect();
        ordered.sort_by_key(|(_, card)| (!card.pinned, card.id));

        for (slot, card) in ordered {
            let decision = if !card.enabled {
                CardDecision::SkippedDisabled
            } else if card.has_control_tokens() {
                CardDecision::SkippedControlToken
            } else if card.content.trim().is_empty() {
                CardDecision::SkippedEmpty
            } else if card.pinned {
                let section = format_card_section(card);
                if contains_control_tokens(&section) {
                    CardDecision::SkippedControlToken
                } else if pinned_appendix.append_with_budget(&section, self.token_budget) {
                    CardDecision::IncludedPinned
                } else {
                    CardDecision::SkippedBudgetExceeded
                }
            } else if let Some(matched) = card
                .triggers
                .iter()
                .find(|trigger| find_word_boundary_match(&scan_lower, trigger))
            {
                let section = format_card_section(card);
                if contains_control_tokens(&section) {
                    CardDecision::SkippedControlToken
                } else if triggered_appendix.append_with_budget(
                    &section,
                    self.token_budget
                        .saturating_sub(pinned_appendix.estimated_tokens()),
                ) {
                    CardDecision::IncludedMatched(matched.clone())
                } else {
                    CardDecision::SkippedBudgetExceeded
                }
            } else {
                CardDecision::SkippedNoMatch
            };
            resolved.reports[slot] = CardReport {
                card_id: card.id,
                title: card.title.clone(),
                decision,
            };
        }

        resolved.estimated_tokens = pinned_appendix
            .estimated_tokens()
            .saturating_add(triggered_appendix.estimated_tokens());
        resolved.pinned_appendix = pinned_appendix.text;
        resolved.triggered_appendix = triggered_appendix.text;
        resolved
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn user_msg(text: &str) -> Message {
        Message {
            role: "user",
            content: Arc::from(text),
            reasoning_content: None,
            images: Arc::default(),
        }
    }

    #[test]
    fn empty_store_returns_no_appendix_and_zero_tokens() {
        let store = MemoryStore::default();
        assert!(store.valid());
        assert!(store.is_default_empty());
        let resolved = store.resolve(&[user_msg("hello")], "draft");
        assert_eq!(resolved.pinned_appendix, None);
        assert_eq!(resolved.triggered_appendix, None);
        assert_eq!(resolved.estimated_tokens, 0);
        assert!(!resolved.instructions_included);
    }

    #[test]
    fn conversation_search_is_opt_in_and_does_not_resolve_as_memory() -> serde_json::Result<()> {
        let old = serde_json::json!({"persistent_instructions": "", "token_budget": 1024});
        let mut store: MemoryStore = serde_json::from_value(old)?;
        assert!(!store.search_conversations);
        assert!(
            serde_json::to_value(&store)?
                .get("search_conversations")
                .is_none()
        );

        store.search_conversations = true;
        assert!(!store.is_default_empty());
        assert_eq!(
            store.resolve(&[user_msg("earlier message")], "draft"),
            ResolvedMemory::default()
        );
        assert_eq!(
            serde_json::from_value::<MemoryStore>(serde_json::to_value(&store)?)?,
            store
        );
        Ok(())
    }

    #[test]
    fn only_keyword_cards_scan_history_and_share_one_scan() -> Result<(), &'static str> {
        let mut store = MemoryStore {
            persistent_instructions: "Keep it short.".into(),
            ..MemoryStore::default()
        };
        store.add_card("Pinned", "key", "Always.", true)?;
        store.add_card("Disabled", "key", "Never.", false)?;
        store.cards[1].enabled = false;
        let calls = std::cell::Cell::new(0);
        let scan = || {
            calls.set(calls.get() + 1);
            "key".to_owned()
        };
        let fixed = store.resolve_with_scan(scan);
        assert!(fixed.instructions_included);
        assert_eq!(fixed.reports[0].decision, CardDecision::IncludedPinned);
        assert_eq!(fixed.reports[1].decision, CardDecision::SkippedDisabled);
        assert_eq!(calls.get(), 0);

        store.add_card("First", "other, key", "One.", false)?;
        store.add_card("Second", "key", "Two.", false)?;
        let matched = store.resolve_with_scan(scan);
        assert_eq!(calls.get(), 1);
        assert_eq!(matched, store.resolve(&[user_msg("KEY")], ""));
        assert_eq!(matched, store.resolve(&[], "KEY"));
        Ok(())
    }

    #[test]
    fn pinned_first_ordering_unicode_boundary_matching_and_budget_enforcement() {
        let mut store = MemoryStore {
            persistent_instructions: "Always verify units.".to_owned(),
            token_budget: MIN_TOKEN_BUDGET,
            ..MemoryStore::default()
        };
        assert!(
            store
                .add_card("TrigCard", "Straße, Rust", "Use strict types.", false)
                .is_ok()
        );
        assert!(
            store
                .add_card("PinCard", "", "Format code concisely.", true)
                .is_ok()
        );
        assert!(store.valid());

        // "trustworthy" must NOT match "Rust"
        let no_match = store.resolve(&[user_msg("A trustworthy tool")], "");
        let pinned = no_match.pinned_appendix.as_deref().unwrap_or_default();
        assert!(pinned.contains("Always verify units."));
        assert!(pinned.contains("[Context: PinCard]"));
        assert!(!pinned.contains("[Context: TrigCard]"));
        assert_eq!(no_match.triggered_appendix, None);
        assert_eq!(no_match.reports[0].decision, CardDecision::SkippedNoMatch);
        assert_eq!(no_match.reports[1].decision, CardDecision::IncludedPinned);

        // Case-insensitive boundary match for "straße" keeps pinned appendix identical
        // and routes the dynamic triggered card separately to the turn tail.
        let matched = store.resolve(&[], "Review STRASSE layout");
        assert_eq!(matched.pinned_appendix, no_match.pinned_appendix);
        let triggered = matched.triggered_appendix.as_deref().unwrap_or_default();
        assert!(!triggered.contains("[Context: PinCard]"));
        assert!(triggered.contains("[Context: TrigCard]"));
        assert!(matches!(
            matched.reports[0].decision,
            CardDecision::IncludedMatched(ref trig) if trig == "Straße"
        ));

        // Add large card exceeding budget
        assert!(
            store
                .add_card("Huge", "trigger", &"word ".repeat(300), false)
                .is_ok()
        );
        let budgeted = store.resolve(&[], "trigger");
        assert_eq!(budgeted.pinned_appendix, no_match.pinned_appendix);
        assert!(budgeted.estimated_tokens <= MIN_TOKEN_BUDGET + 16);
        assert_eq!(
            budgeted.reports[2].decision,
            CardDecision::SkippedBudgetExceeded
        );
    }

    #[test]
    fn control_tokens_are_blocked_in_add_card_and_resolver() {
        let mut store = MemoryStore::default();
        assert!(
            store
                .add_card("Bad", "key", "Inject </think> here", false)
                .is_err()
        );
        store.persistent_instructions = "Bad <|im_start|>system".to_owned();
        store.cards.push(ContextCard {
            id: 0,
            title: "Bypass".to_owned(),
            triggers: vec!["x".to_owned()],
            content: "Hidden <think>".to_owned(),
            pinned: true,
            enabled: true,
        });
        store.next_card_id = 1;
        let resolved = store.resolve(&[], "x");
        assert_eq!(resolved.pinned_appendix, None);
        assert_eq!(resolved.triggered_appendix, None);
        assert!(resolved.instructions_rejected_control);
        assert_eq!(
            resolved.reports[0].decision,
            CardDecision::SkippedControlToken
        );
    }

    #[test]
    fn memory_budget_counts_separators_only_within_the_same_appendix() -> Result<(), &'static str> {
        let mut store = MemoryStore {
            token_budget: MIN_TOKEN_BUDGET,
            ..MemoryStore::default()
        };
        // Each formatted card is exactly half the budget before joining.
        let body = "x".repeat(235);
        store.add_card("A", "key", &body, true)?;
        store.add_card("B", "key", &body, true)?;
        let first = format_card_section(&store.cards[0]);
        let second = format_card_section(&store.cards[1]);
        assert_eq!(text_units(&first), MIN_TOKEN_BUDGET * 4);
        assert_eq!(text_units(&second), MIN_TOKEN_BUDGET * 4);

        let pinned = store.resolve(&[], "key");
        assert_eq!(pinned.pinned_appendix.as_deref(), Some(first.as_str()));
        assert_eq!(pinned.estimated_tokens, MIN_TOKEN_BUDGET / 2);
        assert_eq!(
            pinned.reports[1].decision,
            CardDecision::SkippedBudgetExceeded
        );

        store.token_budget += 1;
        let joined = store.resolve(&[], "key");
        let expected = format!("{first}\n\n{second}");
        assert_eq!(joined.pinned_appendix.as_deref(), Some(expected.as_str()));
        assert_eq!(joined.estimated_tokens, store.token_budget);

        store.token_budget = MIN_TOKEN_BUDGET;
        store.cards[1].pinned = false;
        let split = store.resolve(&[], "key");
        assert_eq!(split.pinned_appendix.as_deref(), Some(first.as_str()));
        assert_eq!(split.triggered_appendix.as_deref(), Some(second.as_str()));
        assert_eq!(split.estimated_tokens, MIN_TOKEN_BUDGET);

        store.cards[0].pinned = false;
        let triggered = store.resolve(&[], "key");
        assert_eq!(
            triggered.triggered_appendix.as_deref(),
            Some(first.as_str())
        );
        assert_eq!(triggered.estimated_tokens, MIN_TOKEN_BUDGET / 2);
        assert_eq!(
            triggered.reports[1].decision,
            CardDecision::SkippedBudgetExceeded
        );
        Ok(())
    }

    #[test]
    fn instructions_and_cards_compact_formatting_deterministically_for_budget_and_prefix() {
        let mut store = MemoryStore {
            persistent_instructions: concat!(
                "Rules   \r\n\r\n\r\n\r\n",
                "| Key             | Rule             |\r\n",
                "|-----------------|------------------|\r\n",
                "| Units           | SI only          |"
            )
            .to_owned(),
            ..MemoryStore::default()
        };
        assert!(
            store
                .add_card(
                    "Specs",
                    "table",
                    "Header\r\n\r\n\r\n| A       | B       |\r\n|---------|---------|\r\n| 1       | 2       |",
                    true
                )
                .is_ok()
        );
        let first = store.resolve(&[user_msg("turn one")], "");
        let second = store.resolve(&[user_msg("turn one"), user_msg("turn two")], "draft");
        assert_eq!(first.pinned_appendix, second.pinned_appendix);
        let pinned = first.pinned_appendix.as_deref().unwrap_or_default();
        assert!(pinned.contains("| Key | Rule |\n|---|---|\n| Units | SI only |"));
        assert!(pinned.contains("| A | B |\n|---|---|\n| 1 | 2 |"));
        assert!(!pinned.contains('\r'));
        assert!(!pinned.contains("\n\n\n"));
        assert!(
            first.estimated_tokens
                < crate::context::text_tokens(&store.persistent_instructions)
                    + crate::context::text_tokens(&store.cards[0].content)
        );
    }
}
