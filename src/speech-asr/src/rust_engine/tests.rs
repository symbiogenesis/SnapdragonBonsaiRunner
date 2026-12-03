//! Tiny complete Rust graph wiring and literal driver-boundary controls.

use super::{Observation, RustRecognizer, argmax, decode_budget, repeating};
use crate::{
    decoder::{self, CachePrecision, Model, Projection},
    encoder::{self, Encoder, Linear, Norm, Weights},
    frontend::Frontend,
    protocol::PromptTokens,
    tokenizer::Tokenizer,
};
use std::{io, path::Path, sync::Arc};

fn zero(input: usize, output: usize) -> io::Result<Projection> {
    Projection::f32(input, output, vec![0.0; input * output])
}
fn linear(input: usize, output: usize) -> io::Result<Linear> {
    Ok(Linear {
        weights: zero(input, output)?,
        bias: vec![0.0; output],
    })
}
fn norm(width: usize) -> Norm {
    Norm {
        weight: vec![1.0; width],
        bias: vec![0.0; width],
    }
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Shared model-free graph fixture; unreachable_pub forbids broader visibility."
)]
pub(crate) fn recognizer(eos: u32) -> io::Result<RustRecognizer> {
    recognizer_ext(eos, &[])
}

fn recognizer_ext(eos: u32, extra: &[&str]) -> io::Result<RustRecognizer> {
    let mut tokens: Vec<String> = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "Ċ",
        "system",
        "user",
        "assistant",
        "<asr_text>",
        "<|audio_start|>",
        "<|audio_pad|>",
        "<|audio_end|>",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    tokens.extend(extra.iter().map(|s| (*s).to_owned()));
    let tokenizer = Tokenizer::from_tables(tokens.clone(), vec!["a b".into()], eos)?;
    let prompt_tokens = PromptTokens::new([1, 2, 3, 4, 5, 6], [8, 9, 10], 11)?;
    let block = encoder::Block {
        attention_norm: norm(4),
        ffn_norm: norm(4),
        query: linear(4, 4)?,
        key: linear(4, 4)?,
        value: linear(4, 4)?,
        attention_out: linear(4, 4)?,
        ffn_in: linear(4, 4)?,
        ffn_out: linear(4, 4)?,
    };
    let mut output_out = linear(4, 2)?;
    output_out.bias = vec![2.0, -3.0];
    let encoder = Encoder::new(
        encoder::Config {
            mel_bins: 128,
            channels: 1,
            hidden: 4,
            heads: 1,
            intermediate: 4,
            output: 2,
            window: 5,
            max_positions: 2,
        },
        Weights {
            convolutions: [linear(9, 1)?, linear(9, 1)?, linear(9, 1)?],
            convolution_out: zero(16, 4)?,
            blocks: vec![block],
            output_norm: norm(4),
            output_in: linear(4, 4)?,
            output_out,
        },
    )?;
    let block = |retain_values| -> io::Result<decoder::Block> {
        Ok(decoder::Block {
            attention_norm: vec![1.0; 2],
            ffn_norm: vec![1.0; 2],
            query: zero(2, 2)?,
            key: zero(2, 2)?,
            value: if retain_values {
                Projection::f32(2, 2, vec![1.0, 0.0, 0.0, 1.0])?
            } else {
                zero(2, 2)?
            },
            attention_out: zero(2, 2)?,
            query_norm: vec![1.0; 2],
            key_norm: vec![1.0; 2],
            gate: zero(2, 2)?,
            up: zero(2, 2)?,
            down: zero(2, 2)?,
        })
    };
    // All vocabulary embedding rows [1,0] produce equal logits; the literal
    // native lowest-ID tie rule therefore chooses 0, including immediate EOS.
    let embedding = Projection::f32(
        2,
        tokens.len(),
        (0..tokens.len()).flat_map(|_| [1.0, 0.0]).collect(),
    )?;
    let model = Model::new(
        decoder::Config {
            hidden: 2,
            heads: 1,
            kv_heads: 1,
            head_dim: 2,
            intermediate: 2,
            context: 512,
            epsilon: 1.0,
            rope_theta: 1_000_000.0,
            cache_precision: CachePrecision::F16,
        },
        embedding,
        vec![block(false)?, block(true)?],
        vec![1.0; 2],
    )?;
    static CACHED_FRONTEND: std::sync::OnceLock<Frontend> = std::sync::OnceLock::new();
    let frontend = if let Some(cached) = CACHED_FRONTEND.get() {
        cached.clone()
    } else {
        let built = Frontend::from_checkpoint(None, None)?;
        CACHED_FRONTEND.get_or_init(|| built).clone()
    };
    Ok(RustRecognizer {
        frontend,
        frontend_scratch: crate::frontend::FrontendScratch::default(),
        encoder,
        tokenizer,
        decoder: Arc::new(model).session(),
        logits_scratch: Vec::new(),
        prompt_tokens,
        context: 512,
        batch_threads: 1,
        lora: None,
    })
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "Shared model-free reset assertion; unreachable_pub forbids broader visibility."
)]
pub(crate) fn assert_cleared(recognizer: &RustRecognizer) {
    assert_eq!(recognizer.decoder.position(), 0);
    assert_eq!(recognizer.decoder.layer_count(), 2);
    for layer in 0..recognizer.decoder.layer_count() {
        assert_eq!(
            recognizer
                .decoder
                .cache(layer)
                .map(|c| (c.keys.is_empty(), c.values.is_empty())),
            Some((true, true))
        );
    }
}

#[test]
fn rust_asr_engine_greedy_ties_and_nonfinite_rejection() -> io::Result<()> {
    assert_eq!(argmax(&[-1.0, 3.0, 3.0, 2.0])?, 1);
    assert_eq!(argmax(&[-0.0, 0.0])?, 0);
    assert!(argmax(&[]).is_err());
    assert!(argmax(&[f32::NAN, 1.0]).is_err());
    assert!(argmax(&[1.0, f32::INFINITY]).is_err());
    Ok(())
}

#[test]
fn rust_asr_engine_fixed_output_budget_and_context_reserve() -> io::Result<()> {
    assert_eq!(decode_budget(1, 16, 8192)?, 256);
    assert_eq!(decode_budget(390, 405, 8192)?, 374);
    assert_eq!(decode_budget(390, 405, 665)?, 260);
    assert!(decode_budget(390, 405, 660).is_err());
    assert!(decode_budget(usize::MAX, 16, 8192).is_err());
    Ok(())
}

#[test]
fn rust_asr_engine_repetition_bars_preserve_short_emphasis() {
    assert!(!repeating(&[7; 63]));
    assert!(repeating(&[7; 64]));
    let paragraph: Vec<u32> = (0..48).cycle().take(192).collect();
    assert!(repeating(&paragraph));
    assert!(!repeating(&paragraph[..191]));
    assert!(!repeating(&(0..256).collect::<Vec<_>>()));
}

#[test]
fn rust_asr_engine_complete_rust_pipeline_eos_and_fresh_replay() -> io::Result<()> {
    let mut recognizer = recognizer(0)?;
    // A mathematically defined silent clip runs the actual Rust frontend,
    // CNN, transformer, audio injection, causal stack and tied EOS head.
    assert_eq!(recognizer.transcribe(&[0.0; 201])?, "");
    assert_eq!(recognizer.decoder.position(), 0);
    assert!(
        recognizer
            .decoder
            .cache(0)
            .is_some_and(|c| c.keys.is_empty() && c.values.is_empty())
    );
    assert_eq!(recognizer.transcribe(&[0.0; 201])?, "");
    assert_eq!(recognizer.decoder.position(), 0);
    Ok(())
}

#[test]
fn rust_asr_engine_missing_eos_and_cancel_invalid_pcm_unwind_reset() -> io::Result<()> {
    let mut recognizer = recognizer(1)?;
    assert!(recognizer.transcribe(&[0.0; 201]).is_err());
    assert_eq!(recognizer.decoder.position(), 0);
    let _ = recognizer.decoder.step(0, &mut || false)?;
    assert!(recognizer.transcribe(&[f32::NAN; 201]).is_err());
    assert_eq!(recognizer.decoder.position(), 0);
    assert!(recognizer.transcribe(&[0.0; 200]).is_err());
    assert!(recognizer.transcribe(&vec![0.0; 480_001]).is_err());
    let result = recognizer.transcribe_cancellable(&[0.0; 201], &mut || true);
    assert_eq!(
        result.err().map(|error| error.kind()),
        Some(io::ErrorKind::Interrupted)
    );
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut calls = 0;
        let _ = recognizer.transcribe_cancellable(&[0.0; 201], &mut || {
            calls += 1;
            assert!(calls < 6, "injected Rust ASR callback panic");
            false
        });
    }));
    assert!(unwind.is_err());
    assert_eq!(recognizer.decoder.position(), 0);
    assert!(
        recognizer
            .decoder
            .cache(0)
            .is_some_and(|c| c.keys.is_empty() && c.values.is_empty())
    );
    Ok(())
}

#[test]
fn rust_asr_engine_load_rejects_relative_paths_and_pre_cancelled_work() {
    assert!(RustRecognizer::load(Path::new("model.gguf")).is_err());
    let result = RustRecognizer::load_cancellable(Path::new("model.gguf"), &mut || true);
    assert_eq!(
        result.err().map(|error| error.kind()),
        Some(io::ErrorKind::Interrupted)
    );
}

#[test]
fn rust_asr_observer_complete_boundaries_logits_and_all_committed_cache_bits() -> io::Result<()> {
    let mut recognizer = recognizer(0)?;
    let mut events = Vec::new();
    let transcript = recognizer.transcribe_observed(&[0.0; 201], &mut || false, &mut |event| {
        match event {
            Observation::Frontend(mel) => {
                events.push("frontend");
                assert_eq!(mel.frames(), 1);
                assert_eq!(mel.values(), [-1.5; 128]);
            }
            Observation::Encoder(audio) => {
                events.push("encoder");
                assert_eq!((audio.rows(), audio.width()), (1, 2));
                assert_eq!(audio.values(), [2.0, -3.0]);
            }
            Observation::Prompt(prompt) => {
                events.push("prompt");
                assert_eq!(
                    prompt.ids(),
                    [1, 4, 3, 2, 3, 1, 5, 3, 8, 9, 10, 2, 3, 1, 6, 3]
                );
                assert_eq!(prompt.audio_rows(), 9..10);
            }
            Observation::Decoder {
                generation_index,
                logits,
                token,
                state,
            } => {
                events.push("decoder");
                assert_eq!(generation_index, 0);
                assert_eq!(token, 0);
                assert_eq!(logits, [1.0 / 1.5_f32.sqrt(); 11]);
                assert_eq!(state.position(), 16);
                assert_eq!(state.layer_count(), 2);
                for layer in 0..state.layer_count() {
                    let cache = state
                        .cache(layer)
                        .ok_or_else(|| io::Error::other("missing observed layer"))?;
                    let keys = cache.keys.to_f32_vec();
                    let values = cache.values.to_f32_vec();
                    // IEEE zero signs follow the independently known unit-
                    // radian RoPE quadrants: x=0*cos-0*sin, y=0*sin+0*cos.
                    let mut expected_keys = [0.0_f32; 32];
                    for index in [4, 6, 9, 16, 18, 21, 30] {
                        expected_keys[index] = -0.0;
                    }
                    assert_eq!(
                        keys.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                        expected_keys
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                    let mut expected = [0.0_f32; 32];
                    if layer == 1 {
                        // Token rows normalize [1,0] with epsilon one,
                        // then round 1/sqrt(1.5) to binary16. Audio row
                        // nine is [2,-3]/sqrt(7.5), also rounded to half.
                        for row in expected.as_chunks_mut::<2>().0 {
                            row[0] = 0.816_406_25;
                        }
                        expected[18..20].copy_from_slice(&[0.730_468_75, -1.095_703_1]);
                    }
                    assert_eq!(
                        values
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                }
                assert!(state.cache(state.layer_count()).is_none());
            }
        }
        Ok(())
    })?;
    assert_eq!(transcript, "");
    assert_eq!(events, ["frontend", "encoder", "prompt", "decoder"]);
    assert_cleared(&recognizer);
    Ok(())
}

#[test]
fn rust_asr_observer_every_generation_step_is_observed_before_failed_request_reset()
-> io::Result<()> {
    let mut recognizer = recognizer(1)?;
    let mut decoder_steps = 0;
    assert!(
        recognizer
            .transcribe_observed(&[0.0; 201], &mut || false, &mut |event| {
                if let Observation::Decoder {
                    generation_index,
                    logits,
                    token,
                    state,
                } = event
                {
                    assert_eq!(generation_index, decoder_steps);
                    assert_eq!(state.position(), 16 + decoder_steps);
                    assert_eq!(token, 0);
                    assert_eq!(logits.len(), 11);
                    for layer in 0..state.layer_count() {
                        let cache = state
                            .cache(layer)
                            .ok_or_else(|| io::Error::other("missing observed layer"))?;
                        let keys = cache.keys.to_f32_vec();
                        let values = cache.values.to_f32_vec();
                        assert_eq!(keys.len(), 2 * state.position());
                        assert_eq!(values.len(), keys.len());
                        assert!(keys.iter().all(|value| *value == 0.0));
                        assert_eq!(values.last().copied(), Some(0.0));
                        if layer == 0 {
                            assert!(values.iter().all(|value| value.to_bits() == 0));
                        } else {
                            assert_eq!(values[0], 0.816_406_25);
                            assert_eq!(values[18..20], [0.730_468_75, -1.095_703_1]);
                        }
                    }
                    decoder_steps += 1;
                }
                Ok(())
            })
            .is_err()
    );
    assert_eq!(decoder_steps, 64);
    assert_cleared(&recognizer);
    Ok(())
}

#[test]
fn rust_asr_observer_refusal_at_each_stage_preserves_error_and_fresh_replay() -> io::Result<()> {
    for rejected in 0..4 {
        let mut recognizer = recognizer(0)?;
        let mut observed = 0;
        let result = recognizer.transcribe_observed(&[0.0; 201], &mut || false, &mut |_| {
            let index = observed;
            observed += 1;
            if index == rejected {
                Err(io::Error::from(io::ErrorKind::PermissionDenied))
            } else {
                Ok(())
            }
        });
        assert_eq!(
            result.err().map(|error| error.kind()),
            Some(io::ErrorKind::PermissionDenied)
        );
        assert_eq!(observed, rejected + 1);
        assert_cleared(&recognizer);
        assert_eq!(recognizer.transcribe(&[0.0; 201])?, "");
    }
    Ok(())
}

#[test]
fn rust_asr_observer_unwind_and_post_observation_cancel_clear_complete_state() -> io::Result<()> {
    let mut recognizer = recognizer(0)?;
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = recognizer.transcribe_observed(&[0.0; 201], &mut || false, &mut |event| {
            assert!(
                !matches!(event, Observation::Decoder { .. }),
                "injected observer panic"
            );
            Ok(())
        });
    }));
    assert!(unwind.is_err());
    assert_cleared(&recognizer);
    let cancelled = std::cell::Cell::new(false);
    let result =
        recognizer.transcribe_observed(&[0.0; 201], &mut || cancelled.get(), &mut |event| {
            if matches!(event, Observation::Decoder { .. }) {
                cancelled.set(true);
            }
            Ok(())
        });
    assert_eq!(
        result.err().map(|error| error.kind()),
        Some(io::ErrorKind::Interrupted)
    );
    assert_cleared(&recognizer);
    assert_eq!(recognizer.transcribe(&[0.0; 201])?, "");
    Ok(())
}

#[test]
fn rust_asr_engine_rejects_invalid_thread_budgets_before_opening_model() {
    let path = Path::new(r"C:\missing\qwen3-asr-1.7b-q8_0.gguf");
    for invalid_threads in [0, 257] {
        assert_eq!(
            RustRecognizer::load_with_threads(path, Some(invalid_threads))
                .err()
                .map(|error| error.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
    }
}

#[test]
fn rust_asr_live_capture_eight_second_chunk_prefill_and_options() -> io::Result<()> {
    let full_pcm = vec![0.0_f32; 128_201];
    std::thread::scope(|scope| -> io::Result<()> {
        let offline_handle = scope.spawn(|| -> io::Result<String> {
            let mut recognizer = recognizer(0)?;
            let expected = recognizer.transcribe(&full_pcm)?;
            assert_cleared(&recognizer);
            Ok(expected)
        });
        let live_handle = scope.spawn(|| -> io::Result<String> {
            let mut recognizer = recognizer(0)?;
            let live_text = {
                let mut live = recognizer.begin_live_capture(&mut || false)?;
                let mut rows = live.push_pcm(&full_pcm[..64_000], &mut || false)?;
                assert_eq!(rows, 0);
                rows += live.push_pcm(&full_pcm[64_000..], &mut || false)?;
                assert!(rows > 0);
                live.finish(&mut || false)?
            };
            assert_cleared(&recognizer);
            Ok(live_text)
        });
        let drop_handle = scope.spawn(|| -> io::Result<()> {
            let mut recognizer = recognizer(0)?;
            // Dropping LiveCapture prematurely resets session cleanly.
            {
                let mut live = recognizer.begin_live_capture(&mut || false)?;
                let _ = live.push_pcm(&full_pcm, &mut || false)?;
                assert!(live.push_pcm(&[f32::NAN; 4], &mut || false).is_err());
            }
            assert_cleared(&recognizer);
            Ok(())
        });

        // Short-clip hint (<= 1.5s) accepts valid language string and rejects control chars;
        // clips > 1.5s skip the short-clip hint even if the language token isn't in vocab.
        let mut hinted_rec = recognizer_ext(
            0,
            &[
                "L", "a", "n", "g", "u", "e", "s", ":", "Ġ", "E", "l", "i", "h", ".",
            ],
        )?;
        let hinted = hinted_rec.transcribe_with_options(
            &[0.0; 201],
            &crate::protocol::TranscribeOptions {
                short_clip_language: Some("English"),
                trim_repetition_on_stop: false,
            },
            &mut || false,
        )?;
        assert_eq!(hinted, "");
        let mut recognizer_long = recognizer(0)?;
        let long_skipped = recognizer_long.transcribe_with_options(
            &full_pcm[..24_001],
            &crate::protocol::TranscribeOptions {
                short_clip_language: Some("French"),
                trim_repetition_on_stop: false,
            },
            &mut || false,
        )?;
        assert_eq!(long_skipped, "");
        assert!(
            hinted_rec
                .transcribe_with_options(
                    &[0.0; 201],
                    &crate::protocol::TranscribeOptions {
                        short_clip_language: Some("\n"),
                        trim_repetition_on_stop: false,
                    },
                    &mut || false,
                )
                .is_err()
        );
        assert_cleared(&hinted_rec);
        assert_cleared(&recognizer_long);

        // Repetition recovery returns trimmed result cleanly instead of failing.
        let mut rep_recognizer = recognizer_with_eos(1)?;
        let recovered = rep_recognizer.transcribe_with_options(
            &[0.0; 201],
            &crate::protocol::TranscribeOptions {
                short_clip_language: None,
                trim_repetition_on_stop: true,
            },
            &mut || false,
        )?;
        assert_eq!(recovered, "<|endoftext|>");
        assert_cleared(&rep_recognizer);

        let expected = offline_handle
            .join()
            .map_err(|_| io::Error::other("offline worker panicked"))??;
        let live_text = live_handle
            .join()
            .map_err(|_| io::Error::other("live worker panicked"))??;
        assert_eq!(live_text, expected);
        drop_handle
            .join()
            .map_err(|_| io::Error::other("drop worker panicked"))??;
        Ok(())
    })
}

fn recognizer_with_eos(eos: u32) -> io::Result<RustRecognizer> {
    recognizer(eos)
}

#[test]
fn live_capture_becomes_sticky_failed_after_chunk_error() -> io::Result<()> {
    let mut rec = recognizer(0)?;
    let mut capture = rec.begin_live_capture(&mut || false)?;
    let total_samples = super::LIVE_CHUNK_SAMPLES + super::MIN_TAIL_SAMPLES;
    let pcm = vec![0.0_f32; total_samples];
    // Compute how many `check_cancellation(cancel)` calls happen before entering chunk processing
    // (1 at start of `push_pcm` + `ceil(total_samples / 4096)` during PCM range validation).
    let validation_checks = 1 + total_samples.div_ceil(4096);
    let mut calls = 0_usize;
    let first_err = capture
        .push_pcm(&pcm, &mut || {
            calls += 1;
            calls > validation_checks
        })
        .err()
        .ok_or_else(|| io::Error::other("expected chunk cancellation inside push_pcm"))?;
    assert_eq!(first_err.kind(), io::ErrorKind::Interrupted);

    // Sticky `failed` flag must reject both subsequent `push_pcm` and `finish`.
    let sticky_push = capture
        .push_pcm(&[0.0_f32; 16], &mut || false)
        .err()
        .ok_or_else(|| io::Error::other("expected sticky failure on push_pcm"))?;
    assert_eq!(sticky_push.kind(), io::ErrorKind::InvalidData);

    let sticky_finish = capture
        .finish(&mut || false)
        .err()
        .ok_or_else(|| io::Error::other("expected sticky failure on finish"))?;
    assert_eq!(sticky_finish.kind(), io::ErrorKind::InvalidData);
    Ok(())
}

#[test]
fn rust_recognizer_wires_opt_in_lora_to_transcribe_and_observed_paths() -> io::Result<()> {
    use crate::lora::{AsrLoraAdapter, AsrLoraProjectionPatch};
    use std::collections::HashMap;

    let mut rec = recognizer_ext(0, &["hi"])?;
    // Without LoRA, all vocabulary embedding rows are [1, 0], so greedy argmax picks 0 (<|endoftext|>).
    assert_eq!(rec.transcribe(&[0.0; 201])?, "");

    let zero_patch =
        AsrLoraProjectionPatch::sparse_rank1(2, 12, 1.0, 0.0, vec![0], vec![1.0], vec![10.0; 12])?;
    let mut zero_patches = HashMap::new();
    zero_patches.insert("dec.token_embd.weight".into(), zero_patch);
    rec.set_lora(Some(AsrLoraAdapter::new("zero-test", zero_patches)?))?;
    assert_eq!(rec.transcribe(&[0.0; 201])?, "");

    // Active LoRA on dec.blocks.0.attn.o.weight preserves EOS=0 here while proving transcribe & observed agree.
    let active_patch = AsrLoraProjectionPatch::sparse_rank1(
        2,
        2,
        1.0,
        1.0,
        vec![0, 1],
        vec![0.25, -0.5],
        vec![0.5, 0.25],
    )?;
    let mut active_patches = HashMap::new();
    active_patches.insert("dec.blocks.0.attn.o.weight".into(), active_patch);
    rec.set_lora(Some(AsrLoraAdapter::new("active-test", active_patches)?))?;
    let mut observed_logits = Vec::new();
    let observed_text = rec.transcribe_observed(&[0.0; 201], &mut || false, &mut |ev| {
        if let Observation::Decoder { logits, .. } = ev {
            observed_logits = logits.to_vec();
        }
        Ok(())
    })?;
    let fast_text = rec.transcribe(&[0.0; 201])?;
    assert_eq!(fast_text, observed_text);
    assert!(!observed_logits.is_empty());

    // Unknown site name must fail closed without clearing the existing adapter.
    let unknown_patch =
        AsrLoraProjectionPatch::dense(2, 2, 1, 1.0, 1.0, vec![0.1, 0.2], vec![0.3, 0.4])?;
    let mut unknown_patches = HashMap::new();
    unknown_patches.insert("dec.blocks.0.attn.typo.weight".into(), unknown_patch);
    let unknown_adapter = AsrLoraAdapter::new("unknown-site", unknown_patches)?;
    assert!(rec.set_lora(Some(unknown_adapter)).is_err());
    assert_eq!(
        rec.lora().map(|item| item.name.as_str()),
        Some("active-test")
    );

    // Out-of-bounds layer index must fail closed too.
    let oob_patch =
        AsrLoraProjectionPatch::dense(2, 2, 1, 1.0, 1.0, vec![0.1, 0.2], vec![0.3, 0.4])?;
    let mut oob_patches = HashMap::new();
    oob_patches.insert("dec.blocks.99.attn.q.weight".into(), oob_patch);
    let oob_adapter = AsrLoraAdapter::new("oob-layer", oob_patches)?;
    assert!(rec.set_lora(Some(oob_adapter)).is_err());
    assert_eq!(
        rec.lora().map(|item| item.name.as_str()),
        Some("active-test")
    );

    // Mismatched (in_dim, out_dim) for a valid site must fail closed without mutating state.
    let bad_shape_patch =
        AsrLoraProjectionPatch::dense(3, 2, 1, 1.0, 1.0, vec![0.1, 0.2, 0.3], vec![0.3, 0.4])?;
    let mut bad_shape_patches = HashMap::new();
    bad_shape_patches.insert("dec.blocks.0.attn.o.weight".into(), bad_shape_patch);
    let bad_shape_adapter = AsrLoraAdapter::new("bad-shape", bad_shape_patches)?;
    assert!(rec.set_lora(Some(bad_shape_adapter)).is_err());
    assert_eq!(
        rec.lora().map(|item| item.name.as_str()),
        Some("active-test")
    );
    Ok(())
}
