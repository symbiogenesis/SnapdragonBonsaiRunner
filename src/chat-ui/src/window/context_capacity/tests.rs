//! Capacity guidance follows the same histories and controls as actual requests.
use super::*;
use crate::{client, window::transcript::Role};
use egui_kittest::{
    Harness,
    kittest::{NodeT as _, Queryable as _},
};
use std::sync::mpsc;

fn state() -> (State, mpsc::Receiver<client::Command>) {
    let (commands, incoming) = mpsc::channel();
    let (_events, events) = client::event_channel();
    let mut state = State::create(commands, events, None, None);
    state.preview = false;
    state.model = ModelLifecycle::Ready;
    state.context_tokens = Some(8_192);
    (state, incoming)
}

#[test]
fn context_capacity_tracks_model_attempt_and_large_windows() {
    let (mut app, _commands) = state();
    app.input = "Retained draft".into();
    app.commit_history(history(&"a".repeat(40_000)));
    let old = app.context_estimate();
    assert_eq!(old.pressure(), Pressure::Over);
    app.model = ModelLifecycle::Preparing;
    app.model_event(client::Event::ContextCapacity(131_072));
    let large = app.context_estimate();
    assert_eq!(old.total, large.total);
    assert_eq!(large.capacity, Some(131_072));
    assert_eq!(large.pressure(), Pressure::Comfortable);
    assert!((fraction(65_536, 131_072) - 0.5).abs() < 0.001);
    assert!((fraction(262_144, 262_144) - 1.0).abs() < f32::EPSILON);
    app.model_event(client::Event::Starting);
    assert_eq!(app.context_estimate().capacity, None);
    assert!(app.context_pending());
    assert_eq!(app.input, "Retained draft");
}

#[test]
fn context_capacity_is_unknown_before_model_startup() {
    let mut chat = harness([620.0, 640.0], "Question");
    chat.state_mut().app.context_tokens = None;
    chat.run();
    let description = chat
        .get_by_role_and_label(egui::Role::Button, "Context")
        .accesskit_node()
        .description()
        .unwrap_or_default();
    assert!(description.contains("after the model starts"));
    assert!(!description.contains('%'));
}

fn history(text: &str) -> Vec<client::Message> {
    vec![
        client::Message {
            role: "user",
            content: text.into(),
            images: std::sync::Arc::default(),
            reasoning_content: None,
        },
        client::Message {
            role: "assistant",
            content: "Answer".into(),
            images: std::sync::Arc::default(),
            reasoning_content: Some("Retained reasoning".into()),
        },
    ]
}

struct Fixture {
    app: State,
    commands: mpsc::Receiver<client::Command>,
}

fn harness(size: [f32; 2], text: &str) -> Harness<'static, Fixture> {
    harness_with_render(size, text, false)
}

fn harness_with_render(size: [f32; 2], text: &str, render: bool) -> Harness<'static, Fixture> {
    let (mut app, commands) = state();
    app.input = "Keep this draft".into();
    app.commit_history(history(text));
    let builder = Harness::builder()
        .with_size(size)
        .with_context_setup(crate::window::configure_test_context);
    let builder = if render {
        let mut setup = eframe::egui_wgpu::WgpuSetupCreateNew::without_display_handle();
        setup.instance_descriptor.backends = wgpu::Backends::DX12;
        builder.wgpu_setup(eframe::egui_wgpu::WgpuSetup::CreateNew(setup))
    } else {
        builder
    };
    builder.build_ui_state(
        |ui, fixture: &mut Fixture| {
            fixture.app.handle_input_shortcuts(ui.ctx());
            fixture.app.draw(ui);
        },
        Fixture { app, commands },
    )
}

fn context_details_rect(chat: &Harness<'_, Fixture>) -> Result<egui::Rect, &'static str> {
    assert!(chat.query_by_label("Context details").is_some());
    // Named accessibility containers need not carry a bounding box. The popup
    // area's actual rectangle is the geometry used for layout and hit testing.
    let areas = chat
        .ctx
        .memory(|memory| memory.layer_ids().map(|layer| layer.id).collect::<Vec<_>>());
    let popup = areas
        .into_iter()
        .find(|id| egui::Popup::is_id_open(&chat.ctx, *id))
        .ok_or("Context details must have an open popup area")?;
    chat.ctx
        .memory(|memory| memory.area_rect(popup))
        .ok_or("The open Context details area must retain its rectangle")
}

#[test]
fn context_capacity_capture_when_requested() -> std::io::Result<()> {
    let Some(value) = std::env::var_os("BONSAI_UI_CAPTURE_DIRECTORY") else {
        return Ok(());
    };
    let directory = std::path::PathBuf::from(value);
    bonsai_windows_credentials::validate_external_path(&directory)?;
    std::fs::create_dir_all(&directory)?;
    for (name, size, details, crowded) in [
        ("context-details-wide.png", [1180.0, 860.0], true, true),
        ("context-warning-narrow.png", [620.0, 640.0], false, true),
        ("composer-toolbar-minimum.png", [480.0, 480.0], false, false),
    ] {
        let mut chat = harness_with_render(size, "Help me refine this idea.", true);
        let mut messages = history("Help me refine this idea.");
        messages[1].content =
            "A clear question is a good place to begin. What would you like to explore?".into();
        if crowded {
            messages[1].reasoning_content = Some("a".repeat(20_000).into());
        }
        chat.state_mut().app.commit_history(messages);
        let transcript = crate::window::Transcript::from_committed(&chat.state().app.committed);
        chat.state_mut().app.transcript = transcript;
        chat.run();
        if details {
            chat.get_by_role_and_label(egui::Role::Button, "Context")
                .click();
            chat.run();
        }
        chat.render()
            .map_err(std::io::Error::other)?
            .save(directory.join(name))
            .map_err(std::io::Error::other)?;
        assert!(chat.state().app.worker.is_none());
        assert!(chat.state().app.speech.is_none());
    }
    Ok(())
}

#[test]
fn context_capacity_cache_tracks_equal_length_edits_and_committed_replacement() {
    let (mut app, _commands) = state();
    app.commit_history(history("aaaaaaaa"));
    app.input = "aaaaaaaa".into();
    let before = app.context_estimate();
    app.input = "{}[]();=".into();
    assert!(app.context_estimate().draft > before.draft);
    app.commit_history(history("{}[]();="));
    assert!(app.context_estimate().history > before.history);
    let committed = app.context_estimate();
    app.transcript
        .push(Role::Assistant, "uncommitted".repeat(1_000));
    assert_eq!(app.context_estimate(), committed);
    // No copy or fresh estimate is needed for an unchanged draft/history.
    let allocation = app.context_draft.units.cached_ptr();
    assert_eq!(app.context_estimate(), committed);
    assert_eq!(app.context_draft.units.cached_ptr(), allocation);
}

#[test]
fn context_capacity_background_commit_and_switch_preserve_selected_estimates() {
    let (mut app, _commands) = state();
    app.commit_history(history("short"));
    app.input = "Original draft".into();
    let original = app.active_conversation;
    app.context_estimate();
    app.new_chat();
    app.input = "Other draft".into();
    let selected = app.active_conversation;
    let visible = app.context_estimate();
    app.request_conversation = Some(original);
    app.model = ModelLifecycle::Generating;
    app.with_request_conversation(|owner| owner.commit_history(history(&"long".repeat(1_000))));
    assert_eq!(app.active_conversation, selected);
    assert_eq!(app.context_estimate(), visible);
    assert!(!app.context_pending());
    app.switch_conversation(original);
    assert!(app.context_pending());
    assert!(app.context_estimate().history > visible.history);
    assert_eq!(app.input, "Original draft");
}

#[test]
fn context_capacity_recovery_and_branch_rebuild_without_saving_estimates() -> std::io::Result<()> {
    let (mut app, _commands) = state();
    app.commit_history(history("Original question"));
    app.transcript = crate::window::Transcript::from_committed(&app.committed);
    app.input = "A saved draft".into();
    let expected = app.context_estimate();
    let bytes = app.workspace_bytes()?;
    assert!(!String::from_utf8_lossy(&bytes).contains("context_history"));
    // Exercise the production deserialization path without a DPAPI/disk workload.
    let mut snapshot: crate::window::workspace::ConversationSnapshot = serde_json::from_value(
        serde_json::from_slice::<serde_json::Value>(&bytes)?["active"].clone(),
    )?;
    assert!(snapshot.context_history.is_dirty());
    snapshot.warning = false;
    let (mut restored, _commands) = state();
    restored.load_conversation(snapshot);
    assert_eq!(restored.context_estimate(), expected);
    let message = app.transcript.messages[0].id;
    app.message_action(crate::window::iteration::MessageAction::Branch(message));
    assert_eq!(app.context_estimate().history, 0);
    assert_eq!(app.input, "Original question");
    Ok(())
}

#[test]
fn context_capacity_warning_keeps_send_available_without_changing_reply_limits() {
    for size in [[1180.0, 860.0], [620.0, 640.0]] {
        let mut chat = harness(size, &"a".repeat(3_500));
        chat.state_mut().app.context_tokens = Some(1_024);
        chat.run();
        assert_eq!(
            chat.state_mut().app.context_estimate().pressure(),
            Pressure::Over
        );
        assert!(
            !chat
                .get_by_role_and_label(egui::Role::Button, "Send  ↑")
                .accesskit_node()
                .is_disabled()
        );
        let send = chat
            .get_by_role_and_label(egui::Role::Button, "Send  ↑")
            .rect();
        assert!(egui::Rect::from_min_size(egui::Pos2::ZERO, size.into()).contains_rect(send));
        assert_eq!(chat.state().app.input, "Keep this draft");
        assert_eq!(chat.state().app.output_budget, 3);
        assert!(chat.query_by_label("Use 2,048-token reply").is_none());
        chat.get_by_role_and_label(egui::Role::Button, "Send  ↑")
            .click();
        chat.run();
        assert!(chat.state().commands.try_iter().any(|command| matches!(
            command,
            client::Command::Send { max_completion_tokens: 4096, text, .. } if text == "Keep this draft"
        )));
    }
}

#[test]
fn context_capacity_toolbar_keeps_plain_actions_visible_at_minimum_and_wide_sizes() {
    for size in [[480.0, 480.0], [620.0, 640.0], [1180.0, 860.0]] {
        for theme in [
            crate::window::appearance::Theme::Light,
            crate::window::appearance::Theme::Dark,
        ] {
            let mut chat = harness(size, "Question");
            chat.state_mut().app.appearance.theme = theme;
            chat.state_mut().app.appearance.text_size = 24;
            chat.state_mut().app.enable_thinking = true;
            chat.state_mut().app.extra_effort = true;
            chat.state().app.appearance.apply(&chat.ctx);
            chat.run();
            let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
            let add = chat
                .get_by_role_and_label(egui::Role::Button, "Add attachment")
                .rect();
            let space = chat
                .get_by_role_and_label(egui::Role::Button, "Context")
                .rect();
            let options = chat
                .get_by_role_and_label(egui::Role::Button, "Thinking")
                .rect();
            assert!(
                bounds.contains_rect(add)
                    && bounds.contains_rect(space)
                    && bounds.contains_rect(options)
            );
            assert!(!space.intersects(options));
            assert!(add.right() <= space.left() && space.right() <= options.left());
            assert!((space.center().y - options.center().y).abs() < 2.0);
            assert!(space.height() >= 32.0 && options.height() >= 32.0);
            assert!(space.width() < 112.0 && options.width() < 104.0);
            for label in ["Context", "Thinking"] {
                assert!(
                    chat.get_by_role_and_label(egui::Role::Button, label)
                        .accesskit_node()
                        .toggled()
                        .is_none()
                );
            }
            assert!(chat.query_by_label("Reply token limit").is_none());
            assert!(
                chat.query_by_label("Thinking on · Extra effort · Adapter 2.0")
                    .is_none()
            );
            assert_eq!(chat.state().app.input, "Keep this draft");
            assert!(chat.state().commands.try_recv().is_err());
        }
    }
}

#[test]
fn context_capacity_ring_description_tracks_drafts_and_hides_unfinished_occupancy() {
    let mut chat = harness([480.0, 480.0], "Question");
    let description = chat
        .get_by_role_and_label(egui::Role::Button, "Context")
        .accesskit_node()
        .description()
        .unwrap_or_default();
    assert!(description.contains('%'));
    chat.state_mut().app.input = "Longer next message. ".repeat(100);
    chat.run();
    let longer = chat
        .get_by_role_and_label(egui::Role::Button, "Context")
        .accesskit_node()
        .description()
        .unwrap_or_default();
    assert!(longer.contains('%'));
    assert_ne!(description, longer);
    let owner = chat.state().app.active_conversation;
    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.state_mut().app.request_conversation = Some(owner);
    chat.run();
    let pending = chat
        .get_by_role_and_label(egui::Role::Button, "Context")
        .accesskit_node()
        .description()
        .unwrap_or_default();
    assert!(pending.contains("updates when this response finishes"));
    assert!(!pending.contains('%'));
    assert_eq!(chat.state().app.output_budget, 3);
    assert!(chat.state().commands.try_recv().is_err());
}

#[test]
fn context_capacity_popover_is_keyboard_accessible_and_scopes_extra_effort()
-> Result<(), &'static str> {
    let mut chat = harness([620.0, 640.0], "Question");
    chat.state_mut().app.extra_effort = true;
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .focus();
    chat.key_press(egui::Key::Space);
    chat.run();
    assert!(chat.query_by_label("Context window").is_some());
    let extra_effort = "First pass only; later Extra effort passes need extra room.";
    chat.get_by_label(extra_effort).scroll_to_me();
    chat.run();
    let details = context_details_rect(&chat)?;
    assert!(details.contains_rect(chat.get_by_label(extra_effort).rect()));
    chat.key_press(egui::Key::Enter);
    chat.run();
    assert!(chat.state().commands.try_recv().is_err());
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(chat.query_by_label("Context window").is_none());
    assert_eq!(chat.state().app.input, "Keep this draft");
    assert!(chat.state().commands.try_recv().is_err());
    Ok(())
}

#[test]
fn context_capacity_details_leave_both_toolbar_actions_uncovered() -> Result<(), &'static str> {
    for size in [[480.0, 480.0], [620.0, 640.0], [1180.0, 860.0]] {
        let mut chat = harness(size, "Question");
        chat.get_by_role_and_label(egui::Role::Button, "Context")
            .click();
        chat.run();
        let details = context_details_rect(&chat)?;
        let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
        assert!(bounds.contains_rect(details));
        for label in ["Context", "Thinking"] {
            let action = chat.get_by_role_and_label(egui::Role::Button, label).rect();
            assert!(!details.intersects(action));
        }
        chat.get_by_role_and_label(egui::Role::Button, "Thinking")
            .click();
        chat.run();
        assert!(chat.query_by_label("Context details").is_none());
        assert!(chat.query_by_label("Thinking options").is_some());
        assert_eq!(chat.state().app.input, "Keep this draft");
        assert!(chat.state().commands.try_recv().is_err());
    }
    Ok(())
}

#[test]
fn context_capacity_start_fresh_preserves_original_draft_and_full_history() {
    let mut chat = harness([620.0, 640.0], &"a".repeat(3_500));
    chat.state_mut().app.context_tokens = Some(1_024);
    chat.run();
    let original = chat.state().app.active_conversation;
    chat.get_by_role_and_label(egui::Role::Button, "Start fresh")
        .click();
    chat.run();
    assert_ne!(chat.state().app.active_conversation, original);
    assert_eq!(chat.state_mut().app.context_estimate().history, 0);
    chat.state_mut().app.switch_conversation(original);
    chat.run();
    assert_eq!(chat.state().app.input, "Keep this draft");
    assert_eq!(chat.state().app.committed.len(), 2);
    assert!(
        chat.state()
            .commands
            .try_iter()
            .all(|command| !matches!(command, client::Command::Send { .. }))
    );
}

#[test]
fn context_capacity_escape_closes_details_before_stopping_generation() {
    let mut chat = harness([620.0, 640.0], "Question");
    let owner = chat.state().app.active_conversation;
    chat.state_mut().app.model = ModelLifecycle::Generating;
    chat.state_mut().app.request_conversation = Some(owner);
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    assert!(chat.query_by_label("Context window").is_some());
    assert!(
        chat.query_by_label("Updates when this response finishes (in-progress turn excluded).")
            .is_some()
    );
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(chat.query_by_label("Context window").is_none());
    assert!(chat.state().app.model.is_generating());
    assert!(chat.state().commands.try_recv().is_err());
    chat.key_press(egui::Key::Escape);
    chat.run();
    assert!(matches!(
        chat.state().commands.try_recv(),
        Ok(client::Command::Stop)
    ));
}

#[test]
fn footprint_diagnostic_preserves_the_live_memory_estimate() -> Result<(), &'static str> {
    let estimate = estimate_runtime_footprint(262_144, WeightPacking::Pq2_0, 0)
        .ok_or("valid PQ2 footprint")?;
    assert_eq!(estimate.steady_state_physical_bytes, 16_770_826_240);
    assert_eq!(estimate.private_job_commit_bytes, 9_564_657_312);
    assert_eq!(
        format_footprint_diagnostic(&estimate),
        "PQ2_0 · K4/V4 CoW KV · Est. physical 15.62 GiB · Job commit 8.91 GiB (6.71 GiB mapped) · 1 branch checkpoint"
    );
    Ok(())
}

fn expand_runtime_memory(chat: &mut Harness<'_, Fixture>, footprint: &PlannerFootprintEstimate) {
    let header = format!(
        "Runtime memory · ~{}",
        format_gib_bytes(footprint.steady_state_physical_bytes)
    );
    chat.get_by_role_and_label(egui::Role::DisclosureTriangle, &header)
        .click();
    chat.run();
}

#[test]
fn context_details_popover_renders_live_footprint_diagnostic() -> Result<(), &'static str> {
    let mut chat = harness([620.0, 640.0], "Question");
    chat.state_mut().app.context_tokens = Some(262_144);
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    let footprint = estimate_runtime_footprint(262_144, WeightPacking::Pq2_0, 0)
        .ok_or("valid default footprint")?;
    let expected = format_footprint_diagnostic(&footprint);
    let header = format!(
        "Runtime memory · ~{}",
        format_gib_bytes(footprint.steady_state_physical_bytes)
    );
    assert!(
        chat.query_by_role_and_label(egui::Role::DisclosureTriangle, &header)
            .is_some()
    );
    assert!(chat.query_by_label(expected.as_str()).is_none());
    expand_runtime_memory(&mut chat, &footprint);
    assert!(chat.query_by_label("Context details").is_some());
    assert!(chat.query_by_label(expected.as_str()).is_some());
    Ok(())
}

#[test]
fn daisyrose_adapter_footprint_scales_physical_commit_and_formats_diagnostic_cleanly()
-> Result<(), &'static str> {
    assert_eq!(npu_friendly_daisyrose_adapter_bytes(0), None);
    assert_eq!(npu_friendly_daisyrose_adapter_bytes(65), None);
    let rank16_bytes = npu_friendly_daisyrose_adapter_bytes(16).ok_or("rank 16 bytes")?;
    assert_eq!(rank16_bytes, 16 * 4_194_304 + 16 * 1024 * 1024);

    let baseline =
        estimate_runtime_footprint(262_144, WeightPacking::Pq2_0, 0).ok_or("baseline footprint")?;
    let stacked = estimate_runtime_footprint(262_144, WeightPacking::Pq2_0, rank16_bytes)
        .ok_or("stacked DaisyRose footprint")?;

    assert_eq!(
        stacked.steady_state_physical_bytes - baseline.steady_state_physical_bytes,
        rank16_bytes
    );
    assert_eq!(
        stacked.private_job_commit_bytes - baseline.private_job_commit_bytes,
        rank16_bytes
    );
    assert!(!format_footprint_diagnostic(&baseline).contains("DaisyRose"));
    assert!(format_footprint_diagnostic(&stacked).ends_with(" + 80 MiB DaisyRose"));

    let mut chat = harness([680.0, 640.0], "Question");
    chat.state_mut().app.context_tokens = Some(262_144);
    chat.state_mut().app.daisyrose_available = true;
    chat.state_mut().app.daisyrose_max_rank = Some(16);
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    expand_runtime_memory(&mut chat, &stacked);
    let expected_live = format_footprint_diagnostic(&stacked);
    assert!(chat.query_by_label(expected_live.as_str()).is_some());
    Ok(())
}

#[test]
fn footprint_diagnostics_cover_bonsai25_pq2_and_ptq1_variants() -> Result<(), &'static str> {
    let pq2 = estimate_runtime_footprint(262_144, WeightPacking::Bonsai25Pq2, 0)
        .ok_or("Expected Bonsai 2.5 PQ2 footprint estimate")?;
    let ptq1 = estimate_runtime_footprint(262_144, WeightPacking::Bonsai25Ptq1, 0)
        .ok_or("Expected Bonsai 2.5 PTQ1 footprint estimate")?;
    assert_eq!(pq2.weight_packing, WeightPacking::Bonsai25Pq2);
    assert_eq!(ptq1.weight_packing, WeightPacking::Bonsai25Ptq1);
    assert_eq!(
        WeightPacking::Bonsai25Pq2.weight_bytes() - WeightPacking::Bonsai25Ptq1.weight_bytes(),
        1_259_520_000
    );
    assert!(format_footprint_diagnostic(&pq2).contains("Bonsai 2.5 PQ2_0"));
    assert!(format_footprint_diagnostic(&ptq1).contains("Bonsai 2.5 PTQ1_0"));

    let mut chat = harness([680.0, 640.0], "Question");
    chat.state_mut().app.context_tokens = Some(262_144);
    chat.state_mut().app.weight_packing = WeightPacking::Bonsai25Ptq1;
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    expand_runtime_memory(&mut chat, &ptq1);
    assert!(
        chat.query_by_label(format_footprint_diagnostic(&ptq1).as_str())
            .is_some()
    );
    Ok(())
}

#[test]
fn memory_resolve_cache_invalidates_on_draft_history_and_memory_changes() -> Result<(), &'static str>
{
    let (mut app, _commands) = state();
    app.memory
        .add_card("Rust", "rust", "Prefer zero-copy iterators.", false)?;
    app.memory_revision = app.memory_revision.wrapping_add(1);
    app.commit_history(history("hello world"));
    app.input = "plain draft".into();
    let baseline = app.context_estimate();
    assert_eq!(baseline.memory, 0);

    // Matching input/history/memory hits the cached memory estimate.
    assert_eq!(app.context_estimate().memory, 0);

    // Keyword in input triggers the card and updates the cached estimate.
    app.input = "rust draft".into();
    let triggered = app.context_estimate();
    assert!(triggered.memory > 0);
    assert_eq!(app.context_estimate().memory, triggered.memory);

    // Equal-length committed replacement invalidates the memory cache.
    app.input = "plain draft".into();
    assert_eq!(app.context_estimate().memory, 0);
    app.commit_history(history("rust  world"));
    assert_eq!(app.context_estimate().memory, triggered.memory);

    // Memory store edits invalidate the cache.
    app.memory.cards[0].enabled = false;
    app.memory_revision = app.memory_revision.wrapping_add(1);
    assert_eq!(app.context_estimate().memory, 0);
    Ok(())
}

#[test]
fn context_details_summary_shows_remaining_overflow_and_reply_limit_suggestion()
-> Result<(), &'static str> {
    let mut chat = harness([620.0, 640.0], "Question");
    chat.state_mut().app.context_tokens = Some(8_192);
    chat.state_mut().app.output_budget = 3; // 4,096
    let under_estimate = chat.state_mut().app.context_estimate();
    assert_eq!(under_estimate.pressure(), Pressure::Comfortable);
    let under_percent = under_estimate.total.saturating_mul(100) / 8_192;
    let under_left = format!("~{} left", tokens(under_estimate.remaining()));
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    assert!(
        chat.query_by_label(format!("{under_percent}%").as_str())
            .is_some()
    );
    assert!(chat.query_by_label(under_left.as_str()).is_some());

    chat.key_press(egui::Key::Escape);
    chat.run();
    // ~5,000 tokens of history: fits with a 2,048-token reply cap, overflows with 4,096.
    chat.state_mut()
        .app
        .commit_history(history(&"word ".repeat(4_000)));
    chat.run();
    let over_estimate = chat.state_mut().app.context_estimate();
    assert_eq!(over_estimate.pressure(), Pressure::Over);
    assert_eq!(over_estimate.suggested_cap(), Some(2_048));
    let over_label = format!("~{} over", tokens(over_estimate.overflow()));
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    assert!(chat.query_by_label(over_label.as_str()).is_some());
    assert!(
        chat.query_by_label("A 2,048-token reply limit in Settings frees 2,048 tokens.")
            .is_some()
    );
    Ok(())
}

fn context_details_scroll_metrics(
    chat: &Harness<'_, Fixture>,
) -> Result<(egui::Vec2, egui::Vec2), &'static str> {
    chat.ctx
        .data(|data| data.get_temp(egui::Id::unique("context-details-scroll-metrics")))
        .ok_or("context-details scroll metrics should be recorded")
}

fn assert_context_details_fits_without_scrollbar(
    chat: &Harness<'_, Fixture>,
    size: [f32; 2],
    labels_inside: &[&str],
) -> Result<(), &'static str> {
    let (content_size, inner_size) = context_details_scroll_metrics(chat)?;
    assert!(
        content_size.y <= inner_size.y + 0.5,
        "context details popup should not need a vertical scrollbar at {size:?}: content={content_size:?}, inner={inner_size:?}"
    );
    let details = context_details_rect(chat)?;
    let bounds = egui::Rect::from_min_size(egui::Pos2::ZERO, size.into());
    assert!(bounds.contains_rect(details));
    for label in ["Context", "Thinking"] {
        let action = chat.get_by_role_and_label(egui::Role::Button, label).rect();
        assert!(!details.intersects(action));
    }
    for label in labels_inside {
        let matched = chat
            .query_all_by_label(*label)
            .any(|node| details.contains_rect(node.rect()));
        assert!(
            matched,
            "expected {label:?} inside context details ({details:?}) at {size:?}"
        );
    }
    Ok(())
}

#[test]
fn context_details_fits_without_scrollbar_when_loaded_and_expanded() -> Result<(), &'static str> {
    for size in [[1080.0, 780.0], [620.0, 640.0]] {
        let mut chat = harness(size, &"word ".repeat(4_000));
        chat.state_mut().app.context_tokens = Some(8_192);
        chat.state_mut().app.output_budget = 3;
        chat.state_mut().app.extra_effort = true;
        chat.state_mut().app.memory.add_card(
            "Rust",
            "rust",
            "Prefer zero-copy iterators.",
            false,
        )?;
        chat.state_mut().app.memory_revision = chat.state().app.memory_revision.wrapping_add(1);
        chat.state_mut().app.input = "rust draft".into();
        chat.run();

        let footprint = estimate_runtime_footprint(8_192, WeightPacking::Pq2_0, 0)
            .ok_or("valid footprint for 8k context")?;
        let runtime_header = format!(
            "Runtime memory · ~{}",
            format_gib_bytes(footprint.steady_state_physical_bytes)
        );
        let diagnostic = format_footprint_diagnostic(&footprint);

        chat.get_by_role_and_label(egui::Role::Button, "Context")
            .click();
        chat.run();
        assert_context_details_fits_without_scrollbar(
            &chat,
            size,
            &[
                "Context window",
                "A 2,048-token reply limit in Settings frees 2,048 tokens.",
                "Start fresh",
                runtime_header.as_str(),
            ],
        )?;

        expand_runtime_memory(&mut chat, &footprint);
        assert_context_details_fits_without_scrollbar(
            &chat,
            size,
            &[
                "Context window",
                "A 2,048-token reply limit in Settings frees 2,048 tokens.",
                "Start fresh",
                runtime_header.as_str(),
                diagnostic.as_str(),
            ],
        )?;
    }

    // Opening while capacity is pending and receiving ContextCapacity while open
    // must grow the popup cleanly without triggering a scrollbar.
    let size = [1080.0, 780.0];
    let mut pending_to_loaded = harness(size, "Question");
    pending_to_loaded.state_mut().app.model = ModelLifecycle::Preparing;
    pending_to_loaded.state_mut().app.context_tokens = None;
    pending_to_loaded.run();
    pending_to_loaded
        .get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    pending_to_loaded.run();
    assert_context_details_fits_without_scrollbar(&pending_to_loaded, size, &["Context window"])?;

    pending_to_loaded
        .state_mut()
        .app
        .model_event(client::Event::ContextCapacity(262_144));
    pending_to_loaded
        .state_mut()
        .app
        .model_event(client::Event::Ready);
    pending_to_loaded.run();
    let loaded_footprint = estimate_runtime_footprint(262_144, WeightPacking::Pq2_0, 0)
        .ok_or("valid footprint for 262k context")?;
    let loaded_header = format!(
        "Runtime memory · ~{}",
        format_gib_bytes(loaded_footprint.steady_state_physical_bytes)
    );
    assert_context_details_fits_without_scrollbar(
        &pending_to_loaded,
        size,
        &["Context window", loaded_header.as_str()],
    )?;

    // Minimum supported window size in normal loaded state fits without a scrollbar.
    let min_size = [480.0, 480.0];
    let mut min_chat = harness(min_size, "Question");
    min_chat.state_mut().app.context_tokens = Some(262_144);
    min_chat.run();
    min_chat
        .get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    min_chat.run();
    assert_context_details_fits_without_scrollbar(
        &min_chat,
        min_size,
        &["Context window", loaded_header.as_str()],
    )?;
    Ok(())
}

#[test]
fn incremental_context_history_matches_full_rescan_across_eviction_and_compaction() {
    fn full_window_tokens(committed: &[client::Message]) -> usize {
        let start = committed
            .len()
            .saturating_sub(client::MAX_WIRE_HISTORY_MESSAGES - 1);
        context::history_tokens(&committed[start..])
    }

    let (mut app, _commands) = state();
    assert_eq!(app.context_estimate().history, 0);
    assert!(!app.context_history.is_dirty());
    let initial_rescans = app.context_history.rescans();

    let image: std::sync::Arc<str> = std::sync::Arc::from("data:image/png;base64,AAAA");
    let turn_limit = (client::MAX_WIRE_HISTORY_MESSAGES - 1) / 2 + 12;
    for turn in 0..turn_limit {
        let mut next = app.committed.clone();
        next.push(client::Message {
            role: "user",
            content: std::sync::Arc::from(format!("Prompt {turn} · 日本語 🚀 {{}}")),
            reasoning_content: None,
            images: if turn % 3 == 1 {
                vec![std::sync::Arc::clone(&image)].into()
            } else {
                std::sync::Arc::default()
            },
        });
        next.push(client::Message {
            role: "assistant",
            content: std::sync::Arc::from(format!("Answer {turn} · café Straße 🌱")),
            reasoning_content: (turn % 2 == 0)
                .then(|| std::sync::Arc::from(format!("Reasoning {turn} · مرحبا"))),
            images: std::sync::Arc::default(),
        });
        app.commit_history(next);
        assert!(!app.context_history.is_dirty());
        let estimate = app.context_estimate();
        assert_eq!(estimate.history, full_window_tokens(&app.committed));
        assert_eq!(app.context_history.rescans(), initial_rescans);
    }

    // Background-conversation commit and switch preserve incremental state and parity.
    let original = app.active_conversation;
    let original_expected = full_window_tokens(&app.committed);
    app.new_chat();
    assert_eq!(app.context_estimate().history, 0);
    app.request_conversation = Some(original);
    app.model = ModelLifecycle::Generating;
    app.with_request_conversation(|owner| {
        let mut next = owner.committed.clone();
        next.push(client::Message {
            role: "user",
            content: std::sync::Arc::from("Background prompt 🌱"),
            reasoning_content: None,
            images: std::sync::Arc::default(),
        });
        next.push(client::Message {
            role: "assistant",
            content: std::sync::Arc::from("Background reply 中文"),
            reasoning_content: Some(std::sync::Arc::from("Background reasoning")),
            images: std::sync::Arc::default(),
        });
        owner.commit_history(next);
        assert!(!owner.context_history.is_dirty());
    });
    app.switch_conversation(original);
    let after_switch = app.context_estimate();
    assert_eq!(after_switch.history, full_window_tokens(&app.committed));
    assert!(after_switch.history != original_expected);
    assert_eq!(app.context_history.rescans(), initial_rescans);

    // Compaction / replacement marks dirty on commit and resyncs on next estimate.
    let mut compacted = app.committed[app.committed.len() - 4..].to_vec();
    compacted[0].content = std::sync::Arc::from("Compacted context summary · नमस्ते");
    app.commit_history(compacted);
    assert!(app.context_history.is_dirty());
    assert_eq!(
        app.context_estimate().history,
        full_window_tokens(&app.committed)
    );
    assert!(!app.context_history.is_dirty());
    assert_eq!(app.context_history.rescans(), initial_rescans + 1);
}

#[test]
fn context_ring_memory_estimate_aligns_with_memory_store_appendix_and_blank_line_boundaries()
-> Result<(), &'static str> {
    let (mut app, _commands) = state();
    app.input = "keyword check".into();
    let baseline = app.context_estimate();
    assert_eq!(baseline.memory, 0);

    // Each "[Context: X]\n<235 x's>" section is 512 eighth-token units (64 tokens).
    // Joining two sections in one appendix adds "\n\n" (2 units -> 129 tokens).
    let half_budget_body = "x".repeat(235);
    app.memory.token_budget = crate::context_cards::MIN_TOKEN_BUDGET;
    app.memory
        .add_card("A", "keyword", &half_budget_body, true)?;
    app.memory
        .add_card("B", "keyword", &half_budget_body, true)?;
    app.memory_revision = app.memory_revision.wrapping_add(1);

    let same_appendix_capped = app.memory.resolve(&app.committed, &app.input);
    assert_eq!(
        same_appendix_capped.reports[1].decision,
        crate::context_cards::CardDecision::SkippedBudgetExceeded
    );
    assert_eq!(same_appendix_capped.estimated_tokens, 64);
    let est_capped = app.context_estimate();
    assert_eq!(est_capped.memory, same_appendix_capped.estimated_tokens);
    assert_eq!(
        est_capped.total,
        baseline.total + same_appendix_capped.estimated_tokens
    );

    // Raising the budget by 1 admits the "\n\n" separator + second pinned card.
    app.memory.token_budget = crate::context_cards::MIN_TOKEN_BUDGET + 1;
    app.memory_revision = app.memory_revision.wrapping_add(1);
    let same_appendix_fits = app.memory.resolve(&app.committed, &app.input);
    assert_eq!(
        same_appendix_fits.reports[1].decision,
        crate::context_cards::CardDecision::IncludedPinned
    );
    assert_eq!(same_appendix_fits.estimated_tokens, 129);
    let est_joined = app.context_estimate();
    assert_eq!(est_joined.memory, same_appendix_fits.estimated_tokens);
    assert_eq!(
        est_joined.total,
        baseline.total + same_appendix_fits.estimated_tokens
    );

    // Splitting pinned vs triggered cards avoids joining across appendices, fitting in 128.
    app.memory.token_budget = crate::context_cards::MIN_TOKEN_BUDGET;
    app.memory.cards[1].pinned = false;
    app.memory_revision = app.memory_revision.wrapping_add(1);
    let split_appendix = app.memory.resolve(&app.committed, &app.input);
    assert!(split_appendix.pinned_appendix.is_some());
    assert!(split_appendix.triggered_appendix.is_some());
    assert_eq!(split_appendix.estimated_tokens, 128);
    let est_split = app.context_estimate();
    assert_eq!(est_split.memory, split_appendix.estimated_tokens);
    assert_eq!(
        est_split.total,
        baseline.total + split_appendix.estimated_tokens
    );

    // Exact capacity boundary reflects memory contribution in Pressure, remaining, and overflow.
    app.context_tokens = Some(est_split.total);
    let at_limit = app.context_estimate();
    assert_eq!(at_limit.pressure(), Pressure::Near);
    assert_eq!(at_limit.remaining(), 0);
    assert_eq!(at_limit.overflow(), 0);
    app.context_tokens = Some(est_split.total.saturating_sub(1));
    let one_over = app.context_estimate();
    assert_eq!(one_over.pressure(), Pressure::Over);
    assert_eq!(one_over.overflow(), 1);

    // Context Ring details popup displays Active memory and matching total.
    let mut chat = harness([620.0, 640.0], "Question");
    {
        let app = &mut chat.state_mut().app;
        app.input = "keyword check".into();
        app.memory.token_budget = crate::context_cards::MIN_TOKEN_BUDGET;
        app.memory
            .add_card("A", "keyword", &half_budget_body, true)?;
        app.memory
            .add_card("B", "keyword", &half_budget_body, false)?;
        app.memory_revision = app.memory_revision.wrapping_add(1);
    }
    let ui_estimate = chat.state_mut().app.context_estimate();
    assert_eq!(ui_estimate.memory, 128);
    let capacity = ui_estimate.total + 256;
    chat.state_mut().app.context_tokens = Some(capacity);
    chat.run();
    chat.get_by_role_and_label(egui::Role::Button, "Context")
        .click();
    chat.run();
    assert!(chat.query_by_label("Active memory").is_some());
    let expected_summary = format!(
        "~{} / {} tokens",
        tokens(ui_estimate.total),
        tokens(capacity)
    );
    assert!(chat.query_by_label(expected_summary.as_str()).is_some());
    Ok(())
}
