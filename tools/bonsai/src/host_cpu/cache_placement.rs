//! Model-free planning for a matched-count X2 CPU-set placement comparison.

use std::collections::{BTreeMap, BTreeSet};

use bonsai_cpu_policy::hardware::SnapdragonFamily;
use bonsai_windows_process::CpuSet;
use serde_json::{Value, json};

fn select(sets: &[CpuSet], workers: usize) -> Option<Vec<&CpuSet>> {
    let first = sets.first()?;
    let preferred_class = sets.iter().map(|set| set.efficiency_class).max()?;
    if sets.iter().any(|set| set.group != first.group)
        || sets
            .iter()
            .all(|set| set.efficiency_class == preferred_class)
    {
        return None;
    }

    let mut usable = sets
        .iter()
        .filter(|set| {
            set.efficiency_class == preferred_class
                && !set.parked
                && !set.allocated
                && !set.real_time
        })
        .collect::<Vec<_>>();
    usable.sort_unstable_by_key(|set| (set.logical_processor_index, set.id));

    let mut occupied_cores = BTreeSet::new();
    let mut caches = BTreeMap::<u8, Vec<&CpuSet>>::new();
    for set in usable {
        if occupied_cores.insert(set.core_index) {
            caches
                .entry(set.last_level_cache_index)
                .or_default()
                .push(set);
        }
    }
    if caches.len() < 2 || occupied_cores.len() < workers {
        return None;
    }
    // Filling the largest shared caches first minimizes the number of cache
    // groups used at the fixed count. Cache index breaks equal-capacity ties.
    let mut caches: Vec<_> = caches.into_iter().collect();
    caches.sort_unstable_by_key(|(index, sets)| (std::cmp::Reverse(sets.len()), *index));
    Some(
        caches
            .into_iter()
            .flat_map(|(_, sets)| sets)
            .take(workers)
            .collect(),
    )
}

pub(super) fn report(processor_name: Option<&str>, sets: &[CpuSet]) -> Value {
    let family = processor_name.and_then(SnapdragonFamily::from_processor_name);
    if family != Some(SnapdragonFamily::X2EliteExtreme) {
        return json!({"status": "unavailable", "reason": "observed-x2-elite-extreme-required"});
    }

    let workers = SnapdragonFamily::default_native_row_workers(family);
    let Some(selected) = select(sets, usize::from(workers)) else {
        return json!({"status": "unavailable", "reason": "insufficient-observed-cache-topology"});
    };
    json!({
        "status": "planned",
        "worker_count_per_arm": workers,
        "selection_applied": false,
        "baseline": {"placement": "windows-default"},
        "candidate": {
            "placement": "compact-preferred-class-by-observed-last-level-cache",
            "efficiency_class": selected.first().map(|set| set.efficiency_class),
            "processor_group": selected.first().map(|set| set.group),
            "cpu_set_ids": selected.iter().map(|set| set.id).collect::<Vec<_>>(),
            "last_level_cache_indices": selected.iter().map(|set| set.last_level_cache_index)
                .collect::<BTreeSet<_>>()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(index: u8, cache: u8, efficiency_class: u8) -> CpuSet {
        CpuSet {
            id: u32::from(index) + 1,
            group: 0,
            logical_processor_index: index,
            core_index: index,
            last_level_cache_index: cache,
            numa_node_index: 0,
            efficiency_class,
            scheduling_class: 0,
            parked: false,
            allocated: false,
            allocated_to_target_process: false,
            real_time: false,
        }
    }

    #[test]
    fn compact_placement_uses_eligible_distinct_cores_at_the_fixed_count() {
        let mut sets: Vec<_> = (0..18)
            .map(|index| sample(index, index / 4, u8::from(index < 12)))
            .collect();
        sets[0].parked = true;
        sets[1].allocated = true;
        sets[1].allocated_to_target_process = true;
        sets[2].real_time = true;
        let report = report(Some("Snapdragon X2 Elite Extreme - X2E94100"), &sets);
        assert_eq!(report["status"], "planned");
        assert_eq!(report["worker_count_per_arm"], 8);
        assert_eq!(report["selection_applied"], false);
        assert_eq!(
            report["candidate"]["cpu_set_ids"],
            json!([5, 6, 7, 8, 9, 10, 11, 12])
        );
        assert_eq!(
            report["candidate"]["last_level_cache_indices"],
            json!([1, 2])
        );
    }

    #[test]
    fn placement_requires_real_cache_groups_available_cores_and_target_family() {
        let mut sets: Vec<_> = (0..18).map(|index| sample(index, 0, 1)).collect();
        assert!(select(&sets, 8).is_none());
        for set in &mut sets {
            set.efficiency_class = u8::from(set.logical_processor_index < 12);
            set.last_level_cache_index = set.logical_processor_index / 4;
            set.core_index = set.logical_processor_index / 2;
        }
        assert!(select(&sets, 8).is_none());
        let report = report(Some("Snapdragon X Elite"), &sets);
        assert_eq!(report["status"], "unavailable");
        assert!(report.get("candidate").is_none());
    }
}
