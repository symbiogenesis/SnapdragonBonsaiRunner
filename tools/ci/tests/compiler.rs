//! Behavioral gates for the compiler analyses required by the pinned nightly.
//!
//! Foundation compiles these tests through Cargo on hosted Linux and Windows.
//! Deliberately use the inherited compiler configuration, without opt-in flags:
//! disabling either analysis must fail compilation before any test can run.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;

// Polonius lets the occupied path return its borrow and the vacant path insert.
// https://blog.rust-lang.org/2026/08/04/enabling-polonius-alpha-on-nightly/
fn existing_or_default(values: &mut HashMap<u8, String>, key: u8) -> &mut String {
    if let Some(value) = values.get_mut(&key) {
        return value;
    }
    values.entry(key).or_default()
}

#[test]
fn polonius_lends_existing_or_new_storage() {
    let mut values = HashMap::from([(1, String::from("existing"))]);
    existing_or_default(&mut values, 1).push('!');
    existing_or_default(&mut values, 2).push_str("new");

    assert_eq!(values.len(), 2);
    assert_eq!(values.get(&1).map(String::as_str), Some("existing!"));
    assert_eq!(values.get(&2).map(String::as_str), Some("new"));
}

struct SlotCache {
    slots: [(u64, Vec<u8>); 2],
}

impl SlotCache {
    // Polonius lets a hit return a borrow from the mutable slice iteration.
    // When the loop finds no hit, it can reborrow `self` to fill a slot.
    fn get_or_insert(&mut self, key: u64, fill: &[u8]) -> &[u8] {
        for (slot_key, value) in &mut self.slots {
            if *slot_key == key {
                return value.as_slice();
            }
        }
        self.slots[0] = (key, fill.to_vec());
        self.slots[0].1.as_slice()
    }
}

#[test]
fn polonius_lends_from_mutable_slice_loop_with_fallback_mutation() {
    let mut cache = SlotCache {
        slots: [(1, b"first".to_vec()), (2, b"second".to_vec())],
    };
    assert_eq!(cache.get_or_insert(2, b"second_unused"), b"second");
    assert_eq!(cache.get_or_insert(3, b"third"), b"third");
    assert_eq!(cache.get_or_insert(3, b"third_unused"), b"third");
}

struct StagingEncoder {
    staging: Vec<u8>,
    failed: bool,
}

impl StagingEncoder {
    fn encode_step(&mut self, fail: bool) -> Result<Option<&[u8]>, &'static str> {
        self.staging.clear();
        self.staging.extend_from_slice(b"tile");
        if fail {
            Err("encode failed")
        } else {
            Ok(Some(self.staging.as_slice()))
        }
    }

    // Polonius reclaims `&mut self` on the `Err` arm while lending `payload` on `Ok`.
    fn next_payload(&mut self, fail: bool) -> Result<Option<&[u8]>, &'static str> {
        match self.encode_step(fail) {
            Ok(payload) => Ok(payload),
            Err(err) => {
                self.staging.clear();
                self.failed = true;
                Err(err)
            }
        }
    }
}

#[test]
fn polonius_reclaims_owner_on_result_err_arm_while_lending_ok() {
    let mut encoder = StagingEncoder {
        staging: Vec::new(),
        failed: false,
    };
    assert_eq!(encoder.next_payload(false), Ok(Some(b"tile".as_slice())));
    assert!(!encoder.failed);
    assert_eq!(encoder.next_payload(true), Err("encode failed"));
    assert!(encoder.failed);
    assert!(encoder.staging.is_empty());
}

// Polonius lets `match map.get_mut(key)` return the occupied borrow directly
// while reborrowing `map` in the vacant arm to allocate and insert the key.
fn get_or_insert_by_borrowed_key<'a>(
    map: &'a mut BTreeMap<String, Vec<u8>>,
    key: &str,
) -> &'a mut Vec<u8> {
    match map.get_mut(key) {
        Some(existing) => existing,
        None => map.entry(key.to_owned()).or_default(),
    }
}

#[test]
fn polonius_lends_inline_btreemap_get_mut_to_caller() {
    let mut map = BTreeMap::from([(String::from("alpha"), b"a".to_vec())]);
    get_or_insert_by_borrowed_key(&mut map, "alpha").extend_from_slice(b"1");
    get_or_insert_by_borrowed_key(&mut map, "beta").extend_from_slice(b"2");
    assert_eq!(map.get("alpha").map(Vec::as_slice), Some(b"a1".as_slice()));
    assert_eq!(map.get("beta").map(Vec::as_slice), Some(b"2".as_slice()));
}

struct OptionSlotCache {
    cached: Option<(u64, Vec<u8>)>,
}

impl OptionSlotCache {
    // Polonius releases the conditional mutable borrow when the key mismatches so
    // the fallback path can replace `self.cached`.
    fn get_or_replace(&mut self, key: u64, fill: &[u8]) -> &mut Vec<u8> {
        if let Some(entry) = self.cached.as_mut()
            && entry.0 == key
        {
            return &mut entry.1;
        }
        &mut self.cached.insert((key, fill.to_vec())).1
    }
}

#[test]
fn polonius_lends_guarded_option_cache_with_fallback_insert() {
    let mut cache = OptionSlotCache { cached: None };
    cache.get_or_replace(1, b"one").push(b'!');
    assert_eq!(cache.get_or_replace(1, b"unused").as_slice(), b"one!");
    assert_eq!(cache.get_or_replace(2, b"two").as_slice(), b"two");
}

// Next-gen trait solver: normalize the recursive opaque return inside its
// defining function. Debug and PartialEq expose the result to assertions.
// https://blog.rust-lang.org/2026/08/21/enabling-next-solver-on-nightly/
fn recursive_opaque(recursive: bool) -> impl Debug + PartialEq<u8> {
    if recursive {
        recursive_opaque(false) + 1_u8
    } else {
        0_u8
    }
}

#[test]
fn next_solver_normalizes_recursive_opaque_return() {
    assert_eq!(recursive_opaque(false), 0_u8);
    assert_eq!(recursive_opaque(true), 1_u8);
}

trait LendingBackend {
    type View<'a>: AsRef<[u8]>
    where
        Self: 'a;

    fn lend(&mut self) -> Option<Self::View<'_>>;
}

struct SliceBackend {
    chunks: [&'static [u8]; 2],
    cursor: usize,
}

impl LendingBackend for SliceBackend {
    type View<'a> = &'a [u8];

    fn lend(&mut self) -> Option<Self::View<'_>> {
        let chunk = *self.chunks.get(self.cursor)?;
        self.cursor += 1;
        Some(chunk)
    }
}

trait SupportsView {
    fn visit(&mut self) -> usize;
}

// Next-gen trait solver: normalize `B::View<'a>` under the function pointer's
// `for<'a>` binder when matching this implementation.
impl<B: LendingBackend> SupportsView for (B, for<'a> fn(B::View<'a>) -> usize) {
    fn visit(&mut self) -> usize {
        let mut total = 0;
        while let Some(view) = self.0.lend() {
            total += (self.1)(view);
        }
        total
    }
}

fn consume_lending<B: LendingBackend + ?Sized>(
    backend: &mut B,
    mut visit: impl for<'a> FnMut(B::View<'a>) -> usize,
) -> usize {
    let mut total = 0;
    while let Some(view) = backend.lend() {
        total += visit(view);
    }
    total
}

const fn view_len(bytes: &[u8]) -> usize {
    bytes.len()
}

#[test]
fn next_solver_normalizes_higher_ranked_lending_views() {
    let measure: for<'a> fn(&'a [u8]) -> usize = view_len;
    let mut pair = (
        SliceBackend {
            chunks: [b"next", b"solver"],
            cursor: 0,
        },
        measure,
    );
    assert_eq!(pair.visit(), 10);

    let mut backend = SliceBackend {
        chunks: [b"gat", b"view"],
        cursor: 0,
    };
    assert_eq!(consume_lending(&mut backend, <[u8]>::len), 7);
}

// Next-gen trait solver: normalize higher-ranked GAT equality constraints
// `for<'a> B: LendingBackend<View<'a> = &'a [u8]>` without wrapper traits.
fn sum_byte_views<B>(backend: &mut B) -> usize
where
    B: ?Sized + for<'a> LendingBackend<View<'a> = &'a [u8]>,
{
    let mut total = 0;
    while let Some(view) = backend.lend() {
        total += view.len();
    }
    total
}

#[test]
fn next_solver_normalizes_higher_ranked_gat_equality_bounds() {
    let mut backend = SliceBackend {
        chunks: [b"alpha", b"beta"],
        cursor: 0,
    };
    assert_eq!(sum_byte_views(&mut backend), 9);
}
