//! Independent finite-impulse answers for the complete four-block DAC topology.

use std::io;

use super::{
    CausalConv1d, CausalTransConv1d, CodecStreamState, DacBlock, DacDecoder, DacResUnit, PadMode,
    SnakeBeta,
};

fn identity_snake() -> SnakeBeta {
    // A zero alpha exponential is the finite-log underflow limit. Its sine
    // correction is exactly zero, allowing a closed-form linear graph oracle.
    SnakeBeta {
        a: vec![0.0],
        inv_b: vec![1.0],
    }
}

fn current_convolution(gain: f32, dilation: usize) -> CausalConv1d {
    CausalConv1d {
        out_c: 1,
        in_c: 1,
        kernel: 7,
        dilation,
        stride: 1,
        pad_mode: PadMode::Constant,
        weight: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gain],
        weight_okic: None,
        bias: None,
    }
}

fn residual(dilation: usize) -> DacResUnit {
    DacResUnit {
        act1: identity_snake(),
        conv1: current_convolution(1.0, dilation),
        act2: identity_snake(),
        conv2: CausalConv1d {
            kernel: 1,
            weight: vec![1.0],
            ..current_convolution(1.0, 1)
        },
    }
}

fn decoder() -> io::Result<DacDecoder> {
    let blocks = [8, 5, 4, 3]
        .into_iter()
        .map(|stride| -> io::Result<DacBlock> {
            Ok(DacBlock {
                snake1: identity_snake(),
                trans_conv: CausalTransConv1d::from_ic_oc_k(
                    1,
                    1,
                    2 * stride,
                    stride,
                    &vec![1.0 / 8.0; 2 * stride],
                    None,
                )?,
                // All three residual branches execute and double the signal,
                // cancelling this block's 1/8 transposed-convolution scale.
                res_units: [residual(1), residual(3), residual(9)],
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    Ok(DacDecoder {
        conv_pre: current_convolution(1.0 / 16.0, 1),
        blocks,
        snake_post: identity_snake(),
        conv_post: current_convolution(1.0, 1),
    })
}

fn initial_state() -> CodecStreamState {
    CodecStreamState {
        dac_pre: vec![0.0; 6],
        dac_carry: [8, 5, 4, 3]
            .into_iter()
            .map(|stride| vec![0.0; stride])
            .collect(),
        dac_ru: (0..4)
            .map(|_| [vec![0.0; 6], vec![0.0; 18], vec![0.0; 54]])
            .collect(),
        dac_post: vec![0.0; 6],
        ..CodecStreamState::default()
    }
}

fn rectangle_count(index: usize) -> u8 {
    // With z denoting one output-sample delay, the complete multirate filter is
    // (1 + ... + z^479) (1 + z^480) (1 + z^60) (1 + z^12) (1 + z^3).
    // This follows from factoring each length-2s box into a length-s box and
    // (1 + z^s), then telescoping the four rate changes. Count sixteen shifted
    // rectangles directly: no convolution, residual, carry or decoder routine
    // participates in the expected values.
    let mut count = 0;
    for subset in 0_u8..16 {
        let offset = [480, 60, 12, 3]
            .into_iter()
            .enumerate()
            .filter(|&(bit, _)| subset & (1 << bit) != 0)
            .map(|(_, offset)| offset)
            .sum::<usize>();
        if index >= offset && index - offset < 480 {
            count += 1;
        }
    }
    count
}

fn expected_sample(index: usize) -> f32 {
    [(0, 0.5), (480, -0.75), (960, 0.75)]
        .into_iter()
        .filter(|&(offset, _)| index >= offset)
        .map(|(offset, sample)| sample * f32::from(rectangle_count(index - offset)) / 16.0)
        .sum()
}

const INPUT: [f32; 11] = [0.5, -0.75, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

#[test]
fn dac_reference_complete_four_block_impulse_has_literal_pcm_and_flushed_state() -> io::Result<()> {
    let decoder = decoder()?;
    assert_eq!(decoder.sample_rate(), 24_000);
    for chunks in [&[11][..], &[1; 11][..], &[2, 3, 6][..]] {
        let mut state = initial_state();
        let mut offset = 0;
        let mut output = Vec::new();
        for &frames in chunks {
            output.extend(decoder.forward_stream(
                &INPUT[offset..offset + frames],
                frames,
                &mut state,
            )?);
            offset += frames;
        }
        assert_eq!(output.len(), 11 * 480);
        for (index, &actual) in output.iter().enumerate() {
            assert_eq!(actual, expected_sample(index), "sample {index}");
        }
        // Eight final silent input frames drain every causal history and every
        // overlap, including the final dilation-9 residual's 54-sample history.
        assert_eq!(state, initial_state());
    }
    Ok(())
}

#[test]
fn dac_reference_final_nonlinearity_and_finite_saturation_follow_closed_form() -> io::Result<()> {
    let mut decoder = decoder()?;
    decoder.snake_post = SnakeBeta {
        a: vec![1.0],
        inv_b: vec![0.25],
    };
    decoder.conv_post.weight[6] = 32.0;
    let output = decoder.forward_stream(&INPUT, INPUT.len(), &mut initial_state())?;
    let mut positive_clips = 0;
    let mut negative_clips = 0;
    for (index, &actual) in output.iter().enumerate() {
        let linear = f64::from(expected_sample(index));
        let sine = linear.sin();
        let projected = 32.0 * (linear + sine * sine / 4.0);
        let expected = projected.clamp(-1.0, 1.0);
        assert!(
            (f64::from(actual) - expected).abs() <= 2e-7,
            "sample {index}"
        );
        positive_clips += usize::from(projected >= 1.0);
        negative_clips += usize::from(projected <= -1.0);
    }
    assert!(positive_clips > 0);
    assert!(negative_clips > 0);
    Ok(())
}

fn separate_activation_decode(
    decoder: &DacDecoder,
    input: &[f32],
    mut frames: usize,
    state: &mut CodecStreamState,
    threads: usize,
) -> io::Result<Vec<f32>> {
    let mut hidden =
        decoder
            .conv_pre
            .forward_stream_parallel(input, frames, &mut state.dac_pre, threads)?;
    for (i, block) in decoder.blocks.iter().enumerate() {
        (hidden, frames) = block.forward_stream_parallel(
            &hidden,
            frames,
            &mut state.dac_carry[i],
            &mut state.dac_ru[i],
            threads,
        )?;
    }
    decoder
        .snake_post
        .apply_in_place_parallel(&mut hidden, frames, threads)?;
    let mut audio =
        decoder
            .conv_post
            .forward_stream_parallel(&hidden, frames, &mut state.dac_post, threads)?;
    for sample in &mut audio {
        *sample = sample.clamp(-1.0, 1.0);
    }
    Ok(audio)
}

#[test]
fn dac_fused_stage_boundaries_preserve_pcm_and_streaming_state() -> io::Result<()> {
    let convolution = |output, input, kernel, dilation, scale| -> io::Result<CausalConv1d> {
        CausalConv1d::from_oc_ic_k(
            output,
            input,
            kernel,
            dilation,
            1,
            PadMode::Constant,
            vec![scale; output * input * kernel],
            Some(vec![-0.03; output]),
        )
    };
    let block = |input, output, stride, alpha| -> io::Result<DacBlock> {
        let residual = |dilation| -> io::Result<DacResUnit> {
            Ok(DacResUnit {
                act1: SnakeBeta::from_log_params(&vec![-0.12; output], &vec![0.2; output])?,
                conv1: convolution(output, output, 7, dilation, 0.005)?,
                act2: SnakeBeta::from_log_params(&vec![0.4; output], &vec![0.1; output])?,
                conv2: convolution(output, output, 1, 1, -0.02)?,
            })
        };
        let mut alpha_by_channel = vec![alpha; input];
        alpha_by_channel[1] = 10.5;
        Ok(DacBlock {
            snake1: SnakeBeta::from_log_params(&alpha_by_channel, &vec![0.05; input])?,
            trans_conv: CausalTransConv1d::from_ic_oc_k(
                input,
                output,
                2 * stride,
                stride,
                &vec![0.02; input * output * 2 * stride],
                None,
            )?,
            res_units: [residual(1)?, residual(3)?, residual(9)?],
        })
    };
    let decoder = DacDecoder {
        conv_pre: convolution(33, 1, 7, 1, 0.1)?,
        blocks: vec![block(33, 19, 2, 0.2)?, block(19, 17, 3, 0.6)?],
        snake_post: SnakeBeta::from_log_params(&[-0.4; 17], &[0.3; 17])?,
        conv_post: convolution(1, 17, 7, 1, 0.03)?,
    };
    let initial_state = CodecStreamState {
        dac_pre: vec![0.0; 6],
        dac_carry: vec![vec![0.0; 2 * 19], vec![0.0; 3 * 17]],
        dac_ru: [19, 17]
            .map(|width| [6, 18, 54].map(|history| vec![0.0; width * history]))
            .to_vec(),
        dac_post: vec![0.0; 6 * 17],
        ..CodecStreamState::default()
    };
    for threads in [1, 8] {
        let mut expected_state = initial_state.clone();
        let mut actual_state = initial_state.clone();
        for input in [&INPUT[..1], &INPUT[1..3], &INPUT[3..]] {
            let expected = separate_activation_decode(
                &decoder,
                input,
                input.len(),
                &mut expected_state,
                threads,
            )?;
            let actual =
                decoder.forward_stream_parallel(input, input.len(), &mut actual_state, threads)?;
            assert_eq!(
                actual
                    .iter()
                    .map(|sample| sample.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|sample| sample.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(actual_state, expected_state);
        }
    }
    Ok(())
}

#[test]
fn dac_reference_nonfinite_final_projection_is_rejected_before_clipping() {
    for gain in [f32::MAX, -f32::MAX, f32::NAN] {
        let decoder = DacDecoder {
            conv_pre: current_convolution(1.0, 1),
            blocks: Vec::new(),
            snake_post: identity_snake(),
            conv_post: current_convolution(gain, 1),
        };
        let mut state = CodecStreamState {
            dac_pre: vec![0.0; 6],
            dac_post: vec![0.0; 6],
            ..CodecStreamState::default()
        };
        assert!(
            decoder
                .forward_stream(&[2.0], 1, &mut state)
                .is_err_and(|error| error.kind() == io::ErrorKind::InvalidData)
        );
    }
}
