//! Externalized sequential thinking.
//!
//! The model never has to hold its earlier reasoning in context. A [`Session`]
//! keeps an append-only trace of numbered thoughts plus a small mutable working
//! state (constraints, facts, hypotheses, decisions, open questions) and the
//! ideas it rejected. Each step the model sees only that state, its latest
//! thoughts and anything it explicitly recalled, and replies with one structured
//! move. Recall is two-stage: `RECALL` returns one-line summaries and `GET`
//! returns full thoughts by id.
//!
//! The ledger round-trips through a self-delimiting Markdown block, so it can be
//! stored with an answer, copied, pasted into a new conversation and resumed.
//!
//! This directory depends only on `std` and can be copied into another crate
//! unchanged. Transport, control-token policy and UI events stay with the caller.
#![forbid(unsafe_code)]
#![expect(
    dead_code,
    unused_imports,
    reason = "Externalized ledger is wired into client/effort in the next commit."
)]

mod codec;
mod controller;
mod ledger;
mod step;
#[cfg(test)]
mod tests;

pub(crate) use codec::{decode, strip};
pub(crate) use controller::{Accepted, Finish, Limits, MAX_STEPS, Session};
