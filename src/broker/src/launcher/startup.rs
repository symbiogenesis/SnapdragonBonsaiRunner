//! Fixed broker startup brackets without model, path or credential values.

use crate::trace::TraceScope;
use serde::Serialize;
use std::time::Instant;

/// A broker startup boundary, independent of inference-internal work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum StartupPhase {
    /// Path, sandbox-support, policy and physical-memory admission checks.
    PolicyAndAdmission,
    /// Verification and retained ownership of the selected model, runtime and optional artifacts.
    LaunchArtifactVerification,
    /// Private credentials and process specification using retained runtime ownership.
    CredentialsAndRuntime,
    /// Owned process creation and required native containment.
    ProcessCreation,
    /// Health/authentication polling, including unobserved backend loading.
    AuthenticatedReadiness,
    /// Exact native runtime, model, adapter and worker-policy identity exchange.
    NativeIdentity,
    /// Frontend binding and attachment of the verified backend policy.
    FrontendBinding,
}

impl StartupPhase {
    const fn trace_label(self) -> &'static str {
        match self {
            Self::PolicyAndAdmission => "policy-and-admission",
            Self::LaunchArtifactVerification => "launch-artifact-verification",
            Self::CredentialsAndRuntime => "credentials-and-runtime",
            Self::ProcessCreation => "process-creation",
            Self::AuthenticatedReadiness => "authenticated-readiness",
            Self::NativeIdentity => "native-identity",
            Self::FrontendBinding => "frontend-binding",
        }
    }
}

/// One fixed startup observation suitable for credential-free qualification receipts.
///
/// Durations bracket broker operations and observer overhead. Readiness does not
/// separate backend hashing, tensor loading, graph construction or polling. A
/// phase with no completed observation remains unfinished after cancellation or
/// failure; synchronous verification cannot be preempted by an async timeout.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StartupProgress {
    /// Fixed operation being observed; contains no caller-provided values.
    pub phase: StartupPhase,
    /// Whether this observation closes the broker operation's timing bracket.
    pub completed: bool,
    /// Monotonic milliseconds since this broker startup observer was created.
    pub elapsed_milliseconds: f64,
    /// Completed bracket duration, absent when the operation has only started.
    pub phase_milliseconds: Option<f64>,
}

pub(super) struct StartupTimer<F> {
    started: Instant,
    phase_started: Instant,
    phase: Option<StartupPhase>,
    observe: F,
    trace: TraceScope,
}

impl<F: FnMut(StartupProgress)> StartupTimer<F> {
    pub(super) fn new(observe: F) -> Self {
        let started = Instant::now();
        Self {
            started,
            phase_started: started,
            phase: None,
            observe,
            trace: TraceScope::new("startup"),
        }
    }

    pub(super) fn phase(&mut self, phase: StartupPhase) {
        let now = Instant::now();
        self.complete_at(now);
        self.phase = Some(phase);
        self.phase_started = now;
        self.trace.id().mark(phase.trace_label(), "start");
        (self.observe)(StartupProgress {
            phase,
            completed: false,
            elapsed_milliseconds: now.duration_since(self.started).as_secs_f64() * 1000.0,
            phase_milliseconds: None,
        });
    }

    pub(super) fn finish(&mut self) {
        self.complete_at(Instant::now());
    }

    pub(super) fn finish_startup(&mut self) {
        self.finish();
        self.trace.finish(true);
    }

    fn complete_at(&mut self, now: Instant) {
        if let Some(phase) = self.phase.take() {
            let phase_milliseconds = now.duration_since(self.phase_started).as_secs_f64() * 1000.0;
            self.trace.id().mark(phase.trace_label(), "complete");
            (self.observe)(StartupProgress {
                phase,
                completed: true,
                elapsed_milliseconds: now.duration_since(self.started).as_secs_f64() * 1000.0,
                phase_milliseconds: Some(phase_milliseconds),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{StartupPhase, StartupTimer};

    #[test]
    fn startup_observer_keeps_fixed_brackets_and_unfinished_phase() -> Result<(), serde_json::Error>
    {
        let mut observations = Vec::new();
        {
            let mut timer = StartupTimer::new(|observation| observations.push(observation));
            timer.phase(StartupPhase::PolicyAndAdmission);
            timer.phase(StartupPhase::LaunchArtifactVerification);
            // Dropping a failed/cancelled startup never reports its last phase
            // completed and never substitutes a native teardown duration.
        }
        assert_eq!(observations.len(), 3);
        let serialized = serde_json::to_value(&observations)?;
        assert_eq!(serialized[0]["phase"], "policy-and-admission");
        assert_eq!(serialized[1]["phase"], "policy-and-admission");
        assert_eq!(serialized[2]["phase"], "launch-artifact-verification");
        for (index, observation) in observations.iter().enumerate() {
            assert_eq!(observation.completed, index % 2 == 1);
            assert_eq!(
                observation.phase_milliseconds.is_some(),
                observation.completed
            );
            assert!(observation.elapsed_milliseconds.is_finite());
            assert!(observation.elapsed_milliseconds >= 0.0);
        }
        for [first, second] in observations.array_windows() {
            assert!(first.elapsed_milliseconds <= second.elapsed_milliseconds);
        }
        let mut finished = Vec::new();
        {
            let mut timer = StartupTimer::new(|observation| finished.push(observation));
            timer.phase(StartupPhase::LaunchArtifactVerification);
            timer.finish();
            timer.phase(StartupPhase::FrontendBinding);
            timer.finish_startup();
        }
        assert_eq!(finished.len(), 4);
        assert!(finished[1].completed);
        assert!(finished[3].completed);
        let serialized = serde_json::to_value(&finished)?;
        assert_eq!(serialized[1]["phase"], "launch-artifact-verification");
        assert_eq!(serialized[3]["phase"], "frontend-binding");
        Ok(())
    }
}
