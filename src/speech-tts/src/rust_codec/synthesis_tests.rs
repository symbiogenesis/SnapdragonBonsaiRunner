//! Model-free coverage of warm synthesis admission and observer cleanup.

use std::{io, panic::AssertUnwindSafe, path::PathBuf, sync::Arc};

use super::{Codec, DecodeState, Encoder, KvState, Transformer, TransformerState};
use crate::{
    MAX_TEXT, MAX_VOICE, SynthesisGuard, Synthesizer, Voice, VoiceCache,
    codec::{
        CausalConv1d, CodecStreamState, DacDecoder, PadMode, RvqDecoder, RvqEncodeSide, RvqGroup,
        SnakeBeta,
    },
    observation::Observation,
    rust_talker::{Reference, tests::prompt_fixture},
};

fn transformer() -> Transformer {
    Transformer {
        threads: 1,
        hidden: 1,
        heads: 1,
        kv_heads: 1,
        head_dim: 1,
        window: None,
        theta: 10_000.0,
        eps: 1e-6,
        input: None,
        output: None,
        final_norm: None,
        layers: Vec::new(),
    }
}

fn warm_synthesizer() -> io::Result<Synthesizer> {
    let convolution = CausalConv1d {
        out_c: 1,
        in_c: 1,
        kernel: 2,
        dilation: 1,
        stride: 1,
        pad_mode: PadMode::Constant,
        weight: vec![0.0; 2],
        weight_okic: None,
        bias: None,
    };
    let group = RvqGroup {
        num_codebooks: 1,
        codebook_size: 1,
        codebook_dim: 1,
        hidden_dim: 1,
        codebooks: vec![vec![0.0]],
        out_proj_w: vec![1.0],
    };
    let side = RvqEncodeSide::new(1, 1, 1, vec![1.0], vec![vec![0.0]])?;
    let state = DecodeState {
        audio: CodecStreamState {
            pos: 7,
            pre_conv: vec![2.0],
            ..CodecStreamState::default()
        },
        transformer: TransformerState {
            position: 1,
            layers: vec![KvState {
                keys: vec![-0.0],
                values: vec![3.0],
                head: 0,
            }],
        },
    };
    // These tiny graphs are not an acoustic oracle. Every public-method case
    // stops during conditioning, before codec inference or model loading.
    let codec = Codec {
        threads: 1,
        quantizer: RvqDecoder {
            semantic: group.clone(),
            acoustic: group,
        },
        pre: convolution.clone(),
        transformer: transformer(),
        upsample: Vec::new(),
        dac: DacDecoder {
            conv_pre: convolution.clone(),
            blocks: Vec::new(),
            snake_post: SnakeBeta {
                a: vec![1.0],
                inv_b: vec![1.0],
            },
            conv_post: convolution.clone(),
        },
        weights_path: None,
        mapped_weights: None,
        encoder: Some(Encoder {
            threads: 1,
            first: convolution.clone(),
            stages: Vec::new(),
            last: convolution.clone(),
            transformer: transformer(),
            down: convolution,
            semantic: side.clone(),
            acoustic: side,
        }),
        primed: Some((vec![[0; 16]], state.clone())),
        state,
        transformer_scratch: super::CodecTransformerScratch::default(),
        flat_codes: Vec::new(),
        decode_scratch: crate::codec::CodecDecodeScratch::default(),
    };
    let reference = Arc::new(Reference {
        speaker: vec![0.25],
        codes: vec![[0; 16]],
    });
    let mut voices = VoiceCache::new();
    voices
        .references
        .push_back((Box::from("warm"), Arc::clone(&reference)));
    voices.selected = Some((
        Box::from("warm"),
        Voice {
            talker: prompt_fixture(true)?,
            reference,
        },
    ));
    Ok(Synthesizer {
        voices,
        design: None,
        model_path: PathBuf::new(),
        voice_model_path: PathBuf::new(),
        codec,
        threads: 1,
        lora: None,
    })
}

fn assert_stream_reset(codec: &Codec) {
    assert_eq!(codec.state.audio.pos, 0);
    assert_eq!(codec.state.audio.pre_conv, [0.0]);
    assert_eq!(codec.state.transformer.position, 0);
    assert!(codec.state.transformer.layers.is_empty());
}

#[test]
fn codec_reference_admission_precedes_even_an_exact_warm_cache_hit() -> io::Result<()> {
    let mut negative = vec![[0; 16]];
    negative[0][15] = -1;
    let mut excess_code = vec![[0; 16]];
    excess_code[0][15] = 2048;
    // The reference limit is thirty seconds at 12.5 codec frames/second.
    for codes in [Vec::new(), negative, excess_code, vec![[0; 16]; 376]] {
        let mut synthesizer = warm_synthesizer()?;
        let codec = &mut synthesizer.codec;
        codec.primed = Some((codes.clone(), codec.state.clone()));
        codec.state.audio.pos = 11;
        codec.state.audio.pre_conv[0] = 9.0;
        assert!(
            codec
                .prime_reference(&codes)
                .is_err_and(|error| error.kind() == io::ErrorKind::InvalidData)
        );
        assert_eq!(codec.state.audio.pos, 11);
        assert_eq!(codec.state.audio.pre_conv, [9.0]);
        assert_eq!(codec.state.transformer.position, 1);
        assert_eq!(
            codec.state.transformer.layers[0].keys[0].to_bits(),
            (-0.0_f32).to_bits()
        );
        assert!(codec.primed.as_ref().is_some_and(|(saved, state)| {
            saved == &codes && state.audio.pos == 7 && state.audio.pre_conv == [2.0]
        }));
    }
    Ok(())
}

#[test]
fn codec_reference_maximum_cache_hit_restores_the_committed_snapshot() -> io::Result<()> {
    let mut synthesizer = warm_synthesizer()?;
    let codec = &mut synthesizer.codec;
    let reference = vec![
        [
            0, 2047, 0, 2047, 0, 2047, 0, 2047, 0, 2047, 0, 2047, 0, 2047, 0, 2047
        ];
        375
    ];
    codec.primed = Some((reference.clone(), codec.state.clone()));
    codec.state.audio.pos = 99;
    codec.state.audio.pre_conv.fill(-3.0);
    codec.state.transformer.position = 42;
    codec.state.transformer.layers.clear();
    // A cache hit executes no graph: this fixture checks admission and state
    // restoration, independently of model or acoustic correctness.
    codec.prime_reference(&reference)?;
    assert_eq!(codec.state.audio.pos, 7);
    assert_eq!(codec.state.audio.pre_conv, [2.0]);
    assert_eq!(codec.state.transformer.position, 1);
    assert_eq!(codec.state.transformer.layers.len(), 1);
    assert_eq!(
        codec.state.transformer.layers[0].keys[0].to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(codec.state.transformer.layers[0].values, [3.0]);
    assert!(
        codec
            .primed
            .as_ref()
            .is_some_and(|(saved, _)| saved == &reference)
    );
    Ok(())
}

#[test]
fn synthesis_observer_conditioning_refusal_and_unwind_discard_warm_reuse() -> io::Result<()> {
    for stop in [1, 2] {
        for unwind in [false, true] {
            let mut synthesizer = warm_synthesizer()?;
            let mut observed = 0;
            let mut delivered = 0;
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                synthesizer.synthesize_stream_observed(
                    "hello",
                    "warm",
                    &mut |_| {
                        delivered += 1;
                        Ok(())
                    },
                    &mut |event| {
                        observed += 1;
                        match (observed, event) {
                            (1, Observation::Speaker(speaker)) => assert_eq!(speaker, [0.25]),
                            (2, Observation::ReferenceCodes(codes)) => assert_eq!(codes, [[0; 16]]),
                            _ => return Err(io::Error::other("Unexpected graph execution.")),
                        }
                        if observed == stop {
                            if unwind {
                                std::panic::resume_unwind(Box::new("observer refused"));
                            }
                            return Err(io::Error::from(io::ErrorKind::Interrupted));
                        }
                        Ok(())
                    },
                )
            }));
            if unwind {
                assert!(result.is_err());
            } else {
                assert!(result.is_ok_and(|result| {
                    result.is_err_and(|error| error.kind() == io::ErrorKind::Interrupted)
                }));
            }
            assert_eq!(observed, stop);
            assert_eq!(delivered, 0);
            assert!(synthesizer.voices.selected.is_none());
            assert!(synthesizer.voices.references.is_empty());
            assert!(synthesizer.codec.primed.is_none());
            assert_stream_reset(&synthesizer.codec);
        }
    }
    Ok(())
}

#[test]
fn synthesis_observer_rejected_input_preserves_warm_voice_reference_and_stream_state()
-> io::Result<()> {
    for (text, voice) in [
        (String::new(), "warm".to_owned()),
        ("x".repeat(MAX_TEXT + 1), "warm".to_owned()),
        ("hello\0private".to_owned(), "warm".to_owned()),
        ("hello".to_owned(), " \n\t".to_owned()),
        ("hello".to_owned(), "x".repeat(MAX_VOICE + 1)),
        ("hello".to_owned(), "warm\0private".to_owned()),
    ] {
        let mut synthesizer = warm_synthesizer()?;
        let mut observed = 0;
        let mut delivered = 0;
        let result = synthesizer.synthesize_stream_observed(
            &text,
            &voice,
            &mut |_| {
                delivered += 1;
                Ok(())
            },
            &mut |_| {
                observed += 1;
                Ok(())
            },
        );
        assert!(result.is_err_and(|error| error.kind() == io::ErrorKind::InvalidInput));
        assert_eq!((observed, delivered), (0, 0));
        assert!(
            synthesizer
                .voices
                .selected
                .as_ref()
                .is_some_and(|(key, _)| &**key == "warm")
        );
        assert!(synthesizer.codec.primed.is_some());
        assert_eq!(synthesizer.codec.state.audio.pos, 7);
        assert_eq!(synthesizer.codec.state.audio.pre_conv, [2.0]);
        assert_eq!(synthesizer.codec.state.transformer.position, 1);
        assert_eq!(
            synthesizer.codec.state.transformer.layers[0].keys[0].to_bits(),
            (-0.0_f32).to_bits()
        );
    }
    Ok(())
}

#[test]
fn synthesis_observer_completed_guard_resets_stream_but_retains_warm_reuse() -> io::Result<()> {
    let mut synthesizer = warm_synthesizer()?;
    drop(SynthesisGuard {
        synthesizer: &mut synthesizer,
        profile: "warm",
        retain_warm: true,
    });
    assert!(synthesizer.voices.selected.is_some());
    assert_eq!(synthesizer.voices.references.len(), 1);
    assert!(synthesizer.codec.primed.is_some());
    assert_stream_reset(&synthesizer.codec);
    Ok(())
}

#[test]
fn synthesis_stream_cancellable_stops_before_priming_and_retains_warm_reuse() -> io::Result<()> {
    let mut synthesizer = warm_synthesizer()?;
    let mut checks = 0_usize;
    let mut delivered = 0_usize;
    let result = synthesizer.synthesize_stream_cancellable(
        "hello",
        "warm",
        &mut |_| {
            delivered += 1;
            Ok(())
        },
        &mut || {
            checks += 1;
            Err(io::Error::from(io::ErrorKind::Interrupted))
        },
    );
    assert!(result.is_err_and(|error| error.kind() == io::ErrorKind::Interrupted));
    assert_eq!(checks, 1);
    assert_eq!(delivered, 0);
    assert!(synthesizer.voices.selected.is_some());
    assert_eq!(synthesizer.voices.references.len(), 1);
    assert!(synthesizer.codec.primed.is_some());
    assert_stream_reset(&synthesizer.codec);

    // Non-cooperative failures (without cancel returning an error) still discard warm reuse.
    let err = synthesizer.synthesize_stream("hello", "warm", &mut |_| Ok(()));
    assert!(err.is_err());
    assert!(synthesizer.voices.selected.is_none());
    assert!(synthesizer.voices.references.is_empty());
    assert!(synthesizer.codec.primed.is_none());
    assert_stream_reset(&synthesizer.codec);
    Ok(())
}

#[test]
fn synthesizer_set_lora_leaves_voice_design_unpatched_and_invalidates_cached_base() -> io::Result<()>
{
    use crate::engine::{LoraProjectionPatch, TalkerLoraAdapter};
    use std::collections::HashMap;

    let mut synthesizer = warm_synthesizer()?;
    let mut design = prompt_fixture(false)?;
    design.set_text_fc1_name("talker.text_proj.fc1.weight");
    let initial_design_pad = design.tts_pad_snapshot().to_vec();
    synthesizer.design = Some(design);

    let patch = LoraProjectionPatch::dense(1, 1, 1, 1.0, 1.0, vec![0.5], vec![0.5])?;
    let mut patches = HashMap::new();
    patches.insert("talker.text_proj.fc1.weight".into(), patch);
    let adapter = TalkerLoraAdapter::new("base-only-lora", patches)?;

    synthesizer.set_lora(Some(adapter))?;
    assert_eq!(
        synthesizer.lora().map(|item| item.name.as_str()),
        Some("base-only-lora")
    );
    assert!(synthesizer.voices.selected.is_none());
    assert!(synthesizer.voices.references.is_empty());
    let design_talker = synthesizer
        .design
        .as_ref()
        .ok_or_else(|| io::Error::other("missing design talker"))?;
    assert!(!design_talker.has_lora());
    assert_eq!(
        design_talker.tts_pad_snapshot(),
        initial_design_pad.as_slice()
    );

    synthesizer.set_lora(None)?;
    assert!(synthesizer.lora().is_none());
    assert!(
        synthesizer
            .design
            .as_ref()
            .is_some_and(|item| !item.has_lora())
    );
    Ok(())
}
