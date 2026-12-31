//! Knuth–Morris–Pratt matching over scalar-lowercased UTF-8 for history and Find.
//! Each caller retains its own stop condition and source-offset policy.

pub(super) fn fallback(query: &[u8]) -> Vec<usize> {
    let mut table = vec![0; query.len()];
    let mut matched = 0;
    for index in 1..query.len() {
        matched = advance(query, &table, matched, query[index]);
        table[index] = matched;
    }
    table
}

// A full match is consumed by the caller before the next byte.
pub(super) fn advance(query: &[u8], table: &[usize], mut matched: usize, byte: u8) -> usize {
    while matched > 0 && byte != query[matched] {
        matched = table[matched - 1];
    }
    matched + usize::from(byte == query[matched])
}
