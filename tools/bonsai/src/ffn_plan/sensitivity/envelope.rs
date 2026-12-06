//! Minimize development KL under both the recovery-factor cap and net payload floor.

use std::collections::BTreeMap;

use super::EvaluatedCandidate;

// Bound both traceback storage and work independently of the caller's budget.
const MAX_STATES: usize = 1_000_000;
const MAX_TRANSITIONS: usize = 16_000_000;

#[derive(Clone, Copy, Default)]
struct State {
    factor_bytes: u64,
    net_bytes: u64,
    loss: f64,
    parent: usize,
    option: usize,
}

pub(super) fn select(
    groups: &[Vec<EvaluatedCandidate>],
    budget: u64,
    floor: u64,
) -> crate::Result<Vec<usize>> {
    // These optimistic suffix bounds discard only choices which cannot fit,
    // even if all remaining sites attained their separate best resources.
    let mut suffix = vec![(0_u64, 0_u64); groups.len() + 1];
    for (i, group) in groups.iter().enumerate().rev() {
        let min_factor = group
            .iter()
            .map(|c| c.accounting.new_factor_payload_bytes)
            .min();
        let max_net = group
            .iter()
            .map(|c| c.accounting.net_packed_minus_factor_payload_bytes)
            .max();
        suffix[i] = (
            suffix[i + 1].0 + min_factor.ok_or("Missing FFN candidate.")?,
            suffix[i + 1].1 + max_net.ok_or("Missing FFN candidate.")?,
        );
    }

    let mut previous = vec![State::default()];
    let mut traceback = Vec::with_capacity(groups.len());
    let mut retained = 0_usize;
    let mut work = 0_usize;
    for (i, group) in groups.iter().enumerate() {
        work = work.saturating_add(previous.len().saturating_mul(group.len()));
        if work > MAX_TRANSITIONS {
            return Err("Exact FFN material-target selection exceeds its transition limit.".into());
        }
        let (min_remaining_factor, max_remaining_net) = suffix[i + 1];
        let mut next = BTreeMap::new();
        for (parent, prev) in previous.iter().enumerate() {
            for (option, candidate) in group.iter().enumerate() {
                let factor_bytes =
                    prev.factor_bytes + candidate.accounting.new_factor_payload_bytes;
                let net_bytes = floor.min(
                    prev.net_bytes + candidate.accounting.net_packed_minus_factor_payload_bytes,
                );
                let loss = prev.loss + candidate.expected_kl_loss;
                if factor_bytes + min_remaining_factor > budget
                    || net_bytes + max_remaining_net < floor
                    || !loss.is_finite()
                {
                    continue;
                }
                // Above the floor, extra savings cannot change eligibility of
                // any continuation. Equal states only need the best prefix.
                let proposed = State {
                    factor_bytes,
                    net_bytes,
                    loss,
                    parent,
                    option,
                };
                let entry = next.entry((factor_bytes, net_bytes)).or_insert(proposed);
                if loss < entry.loss {
                    *entry = proposed;
                }
                if retained + next.len() > MAX_STATES {
                    return Err(
                        "Exact FFN material-target selection exceeds its state limit.".into(),
                    );
                }
            }
        }
        if next.is_empty() {
            return Err("No finite FFN selection meets both the net payload target and recovery-factor budget.".into());
        }
        previous = next.into_values().collect();
        retained += previous.len();
        traceback.push(
            previous
                .iter()
                .map(|s| (s.parent, s.option))
                .collect::<Vec<_>>(),
        );
    }
    let (mut cursor, _) = previous
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.loss
                .total_cmp(&b.loss)
                .then(a.factor_bytes.cmp(&b.factor_bytes))
        })
        .ok_or("Missing FFN material-target solution.")?;
    let mut choices = Vec::with_capacity(groups.len());
    for layer in traceback.iter().rev() {
        let (parent, option) = layer[cursor];
        choices.push(option);
        cursor = parent;
    }
    choices.reverse();
    Ok(choices)
}
