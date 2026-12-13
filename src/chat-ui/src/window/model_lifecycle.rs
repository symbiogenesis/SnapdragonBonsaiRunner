//! Admission and teardown state for the single owned model worker.

use crate::client::Event;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModelLifecycle {
    Unavailable,
    Preparing,
    Restarting,
    Ready,
    Generating,
    AwaitingTeardown,
    StoppingGeneration,
    StoppingModel,
    Stopped,
    Retryable,
}

impl ModelLifecycle {
    pub(super) const fn is_ready(self) -> bool {
        matches!(self, Self::Ready | Self::Generating)
    }

    pub(super) const fn is_generating(self) -> bool {
        matches!(self, Self::Generating)
    }

    pub(super) const fn workspace_available(self) -> bool {
        // A generating turn retains its original conversation while local
        // navigation and drafts remain available. Teardown still settles first.
        matches!(
            self,
            Self::Unavailable
                | Self::Preparing
                | Self::Ready
                | Self::Generating
                | Self::Stopped
                | Self::Retryable
        )
    }

    pub(super) const fn is_stopping(self) -> bool {
        matches!(self, Self::StoppingGeneration | Self::StoppingModel)
    }

    pub(super) const fn can_retry(self) -> bool {
        matches!(self, Self::Retryable)
    }

    pub(super) const fn can_reload(self) -> bool {
        matches!(self, Self::Retryable | Self::Stopped)
    }

    pub(super) const fn is_transitioning(self) -> bool {
        matches!(
            self,
            Self::Preparing
                | Self::Restarting
                | Self::AwaitingTeardown
                | Self::StoppingGeneration
                | Self::StoppingModel
        )
    }

    /// Events arrive in order from one worker. Retry is sent only after its
    /// teardown notice; attaching a replacement worker replaces its channel.
    /// Reject stale events that cannot belong to the current lifecycle phase.
    pub(super) const fn accepts(self, event: &Event) -> bool {
        match event {
            Event::Starting => matches!(self, Self::Preparing | Self::Restarting),
            Event::Restarting => matches!(self, Self::StoppingGeneration),
            Event::ContextCapacity(_)
            | Event::VisionAvailable(_)
            | Event::VisionProjector(_)
            | Event::DaisyRoseAvailable(_)
            | Event::ExtraAdaptersAvailable(_)
            | Event::CompactedFfnActive(_)
            | Event::ResidualProjectionAvailable(_)
            | Event::CognitiveControlsAvailable(_)
            | Event::Ready => {
                matches!(self, Self::Preparing)
            }
            Event::Text(_)
            | Event::Reasoning(_)
            | Event::HistoryLimited
            | Event::SearchConversations(_)
            | Event::Continuing(_)
            | Event::WorkingStage(_)
            | Event::Stage(_)
            | Event::RetainedAnswer(_)
            | Event::Complete(crate::client::Completion::Finished) => {
                matches!(self, Self::Generating)
            }
            // A complete draft can be queued before Stop and then committed
            // after an incomplete review. Keep its identity without streaming it.
            Event::Draft(_)
            | Event::Committed(_)
            | Event::Stopping(_)
            | Event::Complete(crate::client::Completion::TokenLimit) => {
                matches!(
                    self,
                    Self::Generating | Self::StoppingGeneration | Self::StoppingModel
                )
            }
            Event::Stopped => matches!(self, Self::StoppingGeneration),
            Event::ModelStopped => matches!(
                self,
                Self::StoppingModel | Self::AwaitingTeardown | Self::Stopped | Self::Retryable
            ),
            Event::Rejected { retry_required, .. } => {
                matches!(
                    self,
                    Self::Generating | Self::StoppingGeneration | Self::StoppingModel
                ) || (*retry_required
                    && matches!(
                        self,
                        Self::AwaitingTeardown | Self::Stopped | Self::Retryable | Self::Restarting
                    ))
            }
            Event::Retryable(_) => !matches!(self, Self::Unavailable | Self::Restarting),
            Event::Failed(_) => !matches!(self, Self::Unavailable),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuing_event_is_accepted_only_while_generating() {
        let all = [
            ModelLifecycle::Unavailable,
            ModelLifecycle::Preparing,
            ModelLifecycle::Restarting,
            ModelLifecycle::Ready,
            ModelLifecycle::AwaitingTeardown,
            ModelLifecycle::Generating,
            ModelLifecycle::StoppingGeneration,
            ModelLifecycle::StoppingModel,
            ModelLifecycle::Stopped,
            ModelLifecycle::Retryable,
        ];
        for state in all {
            assert_eq!(
                state.accepts(&Event::Continuing(2)),
                matches!(state, ModelLifecycle::Generating),
                "unexpected accepts(Continuing) for {state:?}"
            );
        }
    }
}
