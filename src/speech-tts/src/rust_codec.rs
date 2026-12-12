//! Owned Rust execution of the pinned 24 kHz Qwen tokenizer and speaker graphs.
//!
//! Tensor names, geometry, padding, nonlinearities and residual order follow
//! qwentts.cpp 5916bf7c79dbb4e66fc059cdc507a79a23a28bb4. The original
//! MIT notice is retained in LICENSE.qwen-core. No native code runs.
#![forbid(unsafe_code)]
#![expect(
    clippy::redundant_pub_crate,
    reason = "Private checked graph loaders share the speech service's io::Result contract."
)]

use std::{
    borrow::Cow,
    cell::RefCell,
    io,
    sync::atomic::{AtomicBool, Ordering},
};

use fearless_simd::{Level, dispatch, f32x4, i32x4, prelude::*};

use crate::{
    SAMPLE_RATE, SAMPLE_RATE_48K,
    codec::{
        CausalConv1d, CausalTransConv1d, CodecDecodeScratch, CodecStreamState, ConvNeXtBlock,
        DacBlock, DacDecoder, DacResUnit, PadMode, RvqDecoder, RvqEncodeSide, RvqGroup, SnakeBeta,
        TOKENIZER_HOP_24K, TOKENIZER_HOP_48K,
    },
    engine::{LinearProjection, swiglu_in_place},
    numerics::{axpy_simd, f32_dot_simd, usize_to_f32},
    speaker_encoder::{
        AttentiveStatPool, AudioMelConfig, EcapaSpeakerEncoder, MelSpectrogramExtractor,
        SeRes2NetBlock, SqueezeExcitation, TdnnConv1d,
    },
    weights::{MappedWeights, ProjectionPacking, Weights, parallel_build},
};

trait CodecSource: Sync {
    fn parallel_load(&self) -> bool;
    fn u32_meta(&self, key: &str) -> io::Result<u32>;
    fn f32_meta(&self, key: &str) -> io::Result<f32>;
    fn u32_array_meta(&self, key: &str) -> io::Result<Vec<u32>>;
    fn tensor_shape(&self, name: &str) -> io::Result<&[usize]>;
    fn tensor_f32(&self, name: &str, shape: &[usize]) -> io::Result<Vec<f32>>;
    fn projection_repacked(
        &self,
        name: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> io::Result<LinearProjection>;
}

impl CodecSource for Weights {
    fn parallel_load(&self) -> bool {
        self.is_mapped()
    }

    fn u32_meta(&self, key: &str) -> io::Result<u32> {
        Self::u32(self, key)
    }

    fn f32_meta(&self, key: &str) -> io::Result<f32> {
        Self::f32_metadata(self, key)
    }

    fn u32_array_meta(&self, key: &str) -> io::Result<Vec<u32>> {
        Self::u32_array(self, key)
    }

    fn tensor_shape(&self, name: &str) -> io::Result<&[usize]> {
        Self::tensor_shape(self, name)
    }

    fn tensor_f32(&self, name: &str, shape: &[usize]) -> io::Result<Vec<f32>> {
        Self::tensor_f32(self, name, shape)
    }

    fn projection_repacked(
        &self,
        name: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> io::Result<LinearProjection> {
        Self::projection_repacked(self, name, in_dim, out_dim, ProjectionPacking::KQuantAndQ8)
    }
}

impl CodecSource for MappedWeights {
    fn parallel_load(&self) -> bool {
        true
    }

    fn u32_meta(&self, key: &str) -> io::Result<u32> {
        Self::u32(self, key)
    }

    fn f32_meta(&self, key: &str) -> io::Result<f32> {
        Self::f32_metadata(self, key)
    }

    fn u32_array_meta(&self, key: &str) -> io::Result<Vec<u32>> {
        Self::u32_array(self, key)
    }

    fn tensor_shape(&self, name: &str) -> io::Result<&[usize]> {
        Self::tensor_shape(self, name)
    }

    fn tensor_f32(&self, name: &str, shape: &[usize]) -> io::Result<Vec<f32>> {
        Self::tensor_f32_mapped(self, name, shape)
    }

    fn projection_repacked(
        &self,
        name: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> io::Result<LinearProjection> {
        Self::projection_repacked(self, name, in_dim, out_dim)
    }
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Unsupported speech codec graph or tensor geometry.",
    )
}

fn dimension<S: CodecSource + ?Sized>(weights: &S, key: &str) -> io::Result<usize> {
    let value = usize::try_from(weights.u32_meta(key)?).map_err(|_| invalid())?;
    if value == 0 || value > 8192 {
        return Err(invalid());
    }
    Ok(value)
}

fn count_float(value: usize) -> io::Result<f32> {
    Ok(f32::from(u16::try_from(value).map_err(|_| invalid())?))
}

fn projection<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    input: usize,
    output: usize,
) -> io::Result<LinearProjection> {
    weights.projection_repacked(&format!("{name}.weight"), input, output)
}

fn biased_projection<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    input: usize,
    output: usize,
) -> io::Result<LinearProjection> {
    let mut layer = projection(weights, name, input, output)?;
    layer.bias = Some(weights.tensor_f32(&format!("{name}.bias"), &[output])?);
    Ok(layer)
}

// GGUF omits trailing unit dimensions. A mono [K, IC, 1] convolution
// therefore has the same ordered layout as the stored [K, IC] tensor; no
// other axis may disappear or move, even if the element counts agree.
fn convolution_weight<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    expected: [usize; 3],
) -> io::Result<Vec<f32>> {
    fn canonical(shape: &[usize]) -> &[usize] {
        let end = shape
            .iter()
            .rposition(|&dimension| dimension != 1)
            .map_or(1, |index| index + 1);
        &shape[..end]
    }
    let actual = weights.tensor_shape(name)?;
    if canonical(actual) != canonical(&expected) {
        return Err(invalid());
    }
    weights.tensor_f32(name, actual)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Explicit convolution geometry is validated before loading weights."
)]
fn conv<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    input: usize,
    output: usize,
    kernel: usize,
    dilation: usize,
    stride: usize,
    bias: bool,
    pad_mode: PadMode,
) -> io::Result<CausalConv1d> {
    let weight = convolution_weight(weights, &format!("{name}.weight"), [kernel, input, output])?;
    let bias_vec = if bias {
        Some(weights.tensor_f32(&format!("{name}.bias"), &[output])?)
    } else {
        None
    };
    CausalConv1d::from_oc_ic_k_packed_only(
        output, input, kernel, dilation, stride, pad_mode, weight, bias_vec,
    )
}

fn trans_conv<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
) -> io::Result<CausalTransConv1d> {
    // GGUF stores the PyTorch [IC, OC, K] array without a permutation.
    let raw_weight =
        convolution_weight(weights, &format!("{name}.weight"), [kernel, output, input])?;
    let bias = weights.tensor_f32(&format!("{name}.bias"), &[output])?;
    CausalTransConv1d::from_ic_oc_k(input, output, kernel, stride, &raw_weight, Some(bias))
}

fn snake<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    channels: usize,
) -> io::Result<SnakeBeta> {
    SnakeBeta::from_log_params(
        &weights.tensor_f32(&format!("{name}.alpha"), &[channels])?,
        &weights.tensor_f32(&format!("{name}.beta"), &[channels])?,
    )
}

struct TransformerLayer {
    norm: Vec<f32>,
    norm_bias: Option<Vec<f32>>,
    q: LinearProjection,
    k: LinearProjection,
    v: LinearProjection,
    output: LinearProjection,
    attn_scale: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_bias: Option<Vec<f32>>,
    gate: Option<LinearProjection>,
    up: LinearProjection,
    down: LinearProjection,
    ffn_scale: Vec<f32>,
}

#[derive(Clone, Default)]
struct KvState {
    keys: Vec<f32>,
    values: Vec<f32>,
    head: usize,
}

impl KvState {
    fn logical_spans(
        &self,
        ring_cap: Option<usize>,
        first: usize,
        frames: usize,
        stride: usize,
    ) -> [(&[f32], &[f32]); 3] {
        let start_el = first * stride;
        let end_el = start_el + frames * stride;
        let Some(cap) = ring_cap.filter(|_| self.head > 0) else {
            return [
                (&self.keys[start_el..end_el], &self.values[start_el..end_el]),
                (&[], &[]),
                (&[], &[]),
            ];
        };
        let total_len = self.keys.len();
        let len0 = cap - self.head;
        let len1 = self.head;
        let segs = [
            (0_usize, len0, self.head, cap),
            (len0, len0 + len1, 0, self.head),
            (cap, total_len, cap, total_len),
        ];
        std::array::from_fn(|idx| {
            let (seg_lo, seg_hi, phys_lo, _) = segs[idx];
            let ov_lo = start_el.max(seg_lo);
            let ov_hi = end_el.min(seg_hi);
            if ov_lo < ov_hi {
                let p_start = phys_lo + (ov_lo - seg_lo);
                let p_end = phys_lo + (ov_hi - seg_lo);
                (&self.keys[p_start..p_end], &self.values[p_start..p_end])
            } else {
                (&self.keys[0..0], &self.values[0..0])
            }
        })
    }

    #[cfg(test)]
    fn ordered_keys(&self) -> Vec<f32> {
        if self.head == 0 {
            self.keys.clone()
        } else {
            let mut out = Vec::with_capacity(self.keys.len());
            out.extend_from_slice(&self.keys[self.head..]);
            out.extend_from_slice(&self.keys[..self.head]);
            out
        }
    }

    #[cfg(test)]
    fn ordered_values(&self) -> Vec<f32> {
        if self.head == 0 {
            self.values.clone()
        } else {
            let mut out = Vec::with_capacity(self.values.len());
            out.extend_from_slice(&self.values[self.head..]);
            out.extend_from_slice(&self.values[..self.head]);
            out
        }
    }
}

#[derive(Clone, Default)]
struct TransformerState {
    position: usize,
    layers: Vec<KvState>,
}

pub(crate) trait KvTarget {
    type Guard;
    fn commit(&mut self, guard: Self::Guard);
    fn rollback(&mut self, guard: Self::Guard);
}

pub(crate) fn rollback_kv_slices<T>(
    keys: &mut Vec<T>,
    values: &mut Vec<T>,
    (saved_keys, saved_values): (usize, usize),
) {
    keys.truncate(saved_keys);
    values.truncate(saved_values);
}

// Keep appended KV positions provisional until the enclosing step commits; rollback
// only needs original slice lengths, never a second copy of the KV tensors.
pub(crate) struct KvAppend<'a, T: KvTarget> {
    pub(crate) state: &'a mut T,
    guard: Option<T::Guard>,
}

impl<'a, T: KvTarget> KvAppend<'a, T> {
    pub(crate) const fn from_guard(state: &'a mut T, guard: T::Guard) -> Self {
        Self {
            state,
            guard: Some(guard),
        }
    }

    pub(crate) fn commit(mut self) {
        if let Some(guard) = self.guard.take() {
            self.state.commit(guard);
        }
    }
}

impl<T: KvTarget> Drop for KvAppend<'_, T> {
    fn drop(&mut self) {
        if let Some(guard) = self.guard.take() {
            self.state.rollback(guard);
        }
    }
}

struct TransformerGuard {
    lengths: Vec<(usize, usize, usize)>,
    next: usize,
    keep: Option<usize>,
}

impl KvTarget for TransformerState {
    type Guard = TransformerGuard;

    fn commit(&mut self, guard: Self::Guard) {
        if let Some(keep) = guard.keep {
            for layer in &mut self.layers {
                let len = layer.keys.len();
                if len > keep {
                    let discard = len - keep;
                    if discard >= keep {
                        layer.keys.copy_within(len - keep.., 0);
                        layer.values.copy_within(len - keep.., 0);
                        layer.keys.truncate(keep);
                        layer.values.truncate(keep);
                        layer.head = 0;
                    } else {
                        let first_part = discard.min(keep - layer.head);
                        layer.keys.copy_within(keep..keep + first_part, layer.head);
                        layer
                            .values
                            .copy_within(keep..keep + first_part, layer.head);
                        let second_part = discard - first_part;
                        if second_part > 0 {
                            layer.keys.copy_within(keep + first_part..len, 0);
                            layer.values.copy_within(keep + first_part..len, 0);
                        }
                        layer.head = (layer.head + discard) % keep;
                        layer.keys.truncate(keep);
                        layer.values.truncate(keep);
                    }
                }
            }
        }
        self.position = guard.next;
    }

    fn rollback(&mut self, guard: Self::Guard) {
        for (layer, &(saved_k, saved_v, saved_head)) in self.layers.iter_mut().zip(&guard.lengths) {
            rollback_kv_slices(&mut layer.keys, &mut layer.values, (saved_k, saved_v));
            layer.head = saved_head;
        }
        self.layers.truncate(guard.lengths.len());
    }
}

type TransformerAppend<'a> = KvAppend<'a, TransformerState>;

impl<'a> TransformerAppend<'a> {
    fn new(
        state: &'a mut TransformerState,
        stride: usize,
        window: Option<usize>,
    ) -> io::Result<Self> {
        Self::new_batch(state, stride, window, 1)
    }

    fn new_batch(
        state: &'a mut TransformerState,
        stride: usize,
        window: Option<usize>,
        count: usize,
    ) -> io::Result<Self> {
        let next = state.position.checked_add(count).ok_or_else(invalid)?;
        let retained = window.map_or(state.position, |window| state.position.min(window));
        let expected = retained.checked_mul(stride).ok_or_else(invalid)?;
        let keep = window
            .map(|window| window.checked_mul(stride).ok_or_else(invalid))
            .transpose()?;
        if stride == 0
            || window == Some(0)
            || (state.layers.is_empty() && state.position != 0)
            || state.layers.iter().any(|layer| {
                layer.keys.len() != expected
                    || layer.values.len() != expected
                    || (layer.head != 0
                        && !keep.is_some_and(|k| {
                            expected == k && layer.head < k && layer.head.is_multiple_of(stride)
                        }))
            })
        {
            return Err(invalid());
        }
        let lengths = state
            .layers
            .iter()
            .map(|layer| (layer.keys.len(), layer.values.len(), layer.head))
            .collect();
        Ok(Self::from_guard(
            state,
            TransformerGuard {
                lengths,
                next,
                keep,
            },
        ))
    }
}

fn zero_workspace(values: &mut Vec<f32>, length: usize) {
    values.clear();
    values.resize(length, 0.0);
}

fn zero_workspace_group(group: &mut Vec<Vec<f32>>, lengths: impl ExactSizeIterator<Item = usize>) {
    group.resize_with(lengths.len(), Vec::new);
    for (slot, length) in group.iter_mut().zip(lengths) {
        zero_workspace(slot, length);
    }
}

struct Transformer {
    // Reuse the service's projection team for both codec graphs; waveform frame
    // order and mutable attention/convolution state remain sequential.
    threads: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    theta: f32,
    eps: f32,
    input: Option<LinearProjection>,
    output: Option<LinearProjection>,
    final_norm: Option<Vec<f32>>,
    layers: Vec<TransformerLayer>,
}

fn load_transformer_layer<S: CodecSource + ?Sized>(
    weights: &S,
    prefix: &str,
    index: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    decoder: bool,
) -> io::Result<TransformerLayer> {
    let name = format!("{prefix}.blk.{index}");
    Ok(TransformerLayer {
        norm: weights.tensor_f32(&format!("{name}.attn_norm.weight"), &[hidden])?,
        norm_bias: if decoder {
            None
        } else {
            Some(weights.tensor_f32(&format!("{name}.attn_norm.bias"), &[hidden])?)
        },
        q: projection(weights, &format!("{name}.attn_q"), hidden, heads * head_dim)?,
        k: projection(
            weights,
            &format!("{name}.attn_k"),
            hidden,
            kv_heads * head_dim,
        )?,
        v: projection(
            weights,
            &format!("{name}.attn_v"),
            hidden,
            kv_heads * head_dim,
        )?,
        output: projection(
            weights,
            &format!("{name}.attn_output"),
            heads * head_dim,
            hidden,
        )?,
        attn_scale: weights.tensor_f32(&format!("{name}.attn_scale"), &[hidden])?,
        ffn_norm: weights.tensor_f32(&format!("{name}.ffn_norm.weight"), &[hidden])?,
        ffn_bias: if decoder {
            None
        } else {
            Some(weights.tensor_f32(&format!("{name}.ffn_norm.bias"), &[hidden])?)
        },
        gate: if decoder {
            Some(projection(
                weights,
                &format!("{name}.ffn_gate"),
                hidden,
                intermediate,
            )?)
        } else {
            None
        },
        up: projection(weights, &format!("{name}.ffn_up"), hidden, intermediate)?,
        down: projection(weights, &format!("{name}.ffn_down"), intermediate, hidden)?,
        ffn_scale: weights.tensor_f32(&format!("{name}.ffn_scale"), &[hidden])?,
    })
}

struct TransformerGeometry {
    prefix: &'static str,
    metadata: &'static str,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    count: usize,
    theta: f32,
    eps: f32,
}

impl Transformer {
    fn parse_geometry<S: CodecSource + ?Sized>(
        weights: &S,
        decoder: bool,
    ) -> io::Result<TransformerGeometry> {
        let metadata = if decoder {
            "qwen3-tts-tokenizer.decoder"
        } else {
            "qwen3-tts-tokenizer.encoder"
        };
        let prefix = if decoder {
            "tok_dec.pre_tfm"
        } else {
            "tok_enc"
        };
        let hidden = dimension(weights, &format!("{metadata}.hidden_size"))?;
        let heads = dimension(weights, &format!("{metadata}.num_attention_heads"))?;
        let kv_heads = dimension(weights, &format!("{metadata}.num_key_value_heads"))?;
        let head_dim = dimension(weights, &format!("{metadata}.head_dim"))?;
        let intermediate = dimension(weights, &format!("{metadata}.intermediate_size"))?;
        let count = dimension(weights, &format!("{metadata}.num_hidden_layers"))?;
        let theta = weights.f32_meta(&format!("{metadata}.rope_theta"))?;
        let eps = weights.f32_meta(&format!(
            "{metadata}.{}",
            if decoder { "rms_norm_eps" } else { "norm_eps" }
        ))?;
        if count > 16
            || !heads.is_multiple_of(kv_heads)
            || !head_dim.is_multiple_of(2)
            || heads * head_dim > 8192
            || kv_heads * head_dim > 8192
            || !theta.is_finite()
            || theta <= 1.0
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(invalid());
        }
        Ok(TransformerGeometry {
            prefix,
            metadata,
            hidden,
            heads,
            kv_heads,
            head_dim,
            intermediate,
            count,
            theta,
            eps,
        })
    }

    fn load_endpoints<S: CodecSource + ?Sized>(
        weights: &S,
        geom: &TransformerGeometry,
        decoder: bool,
    ) -> io::Result<(
        Option<LinearProjection>,
        Option<LinearProjection>,
        Option<Vec<f32>>,
        Option<usize>,
    )> {
        if decoder {
            let latent = dimension(weights, &format!("{}.latent_dim", geom.metadata))?;
            let window = dimension(weights, &format!("{}.sliding_window", geom.metadata))?;
            let input_proj = biased_projection(
                weights,
                &format!("{}.input_proj", geom.prefix),
                latent,
                geom.hidden,
            )?;
            let output_proj = biased_projection(
                weights,
                &format!("{}.output_proj", geom.prefix),
                geom.hidden,
                latent,
            )?;
            Ok((
                Some(input_proj),
                Some(output_proj),
                Some(weights.tensor_f32(&format!("{}.norm.weight", geom.prefix), &[geom.hidden])?),
                Some(window),
            ))
        } else {
            Ok((None, None, None, None))
        }
    }

    fn load<S: CodecSource + ?Sized>(
        weights: &S,
        decoder: bool,
        threads: usize,
    ) -> io::Result<Self> {
        let geom = Self::parse_geometry(weights, decoder)?;
        let (layers, endpoints) = if weights.parallel_load() && threads > 1 {
            let (layers_res, endpoints_res) = std::thread::scope(|scope| {
                let ep_job = scope.spawn(|| Self::load_endpoints(weights, &geom, decoder));
                let layers_res = parallel_build(geom.count, threads, |index| {
                    load_transformer_layer(
                        weights,
                        geom.prefix,
                        index,
                        geom.hidden,
                        geom.heads,
                        geom.kv_heads,
                        geom.head_dim,
                        geom.intermediate,
                        decoder,
                    )
                });
                let endpoints_res = ep_job.join().unwrap_or_else(|_| Err(invalid()));
                (layers_res, endpoints_res)
            });
            (layers_res?, endpoints_res?)
        } else {
            let layers = (0..geom.count)
                .map(|index| {
                    load_transformer_layer(
                        weights,
                        geom.prefix,
                        index,
                        geom.hidden,
                        geom.heads,
                        geom.kv_heads,
                        geom.head_dim,
                        geom.intermediate,
                        decoder,
                    )
                })
                .collect::<io::Result<Vec<_>>>()?;
            let endpoints = Self::load_endpoints(weights, &geom, decoder)?;
            (layers, endpoints)
        };
        let (input, output, final_norm, window) = endpoints;
        Ok(Self {
            threads,
            hidden: geom.hidden,
            heads: geom.heads,
            kv_heads: geom.kv_heads,
            head_dim: geom.head_dim,
            window,
            theta: geom.theta,
            eps: geom.eps,
            input,
            output,
            final_norm,
            layers,
        })
    }

    #[cfg(test)]
    fn step(&self, input: &[f32], state: &mut TransformerState) -> io::Result<Vec<f32>> {
        let mut scratch = CodecTransformerScratch::default();
        self.step_with_scratch(input, state, &mut scratch)?;
        Ok(scratch.hidden)
    }

    fn step_with_scratch<'s>(
        &self,
        input: &[f32],
        state: &mut TransformerState,
        scratch: &'s mut CodecTransformerScratch,
    ) -> io::Result<&'s [f32]> {
        let stride = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(invalid)?;
        let append = TransformerAppend::new(state, stride, self.window)?;
        let state = &mut *append.state;
        if state.layers.is_empty() {
            let reserve = self.window.map_or(0, |w| (w + 1).saturating_mul(stride));
            state.layers.resize_with(self.layers.len(), || KvState {
                keys: Vec::with_capacity(reserve),
                values: Vec::with_capacity(reserve),
                head: 0,
            });
        }
        if state.layers.len() != self.layers.len() {
            return Err(invalid());
        }
        if let Some(proj) = &self.input {
            proj.forward_vec_into(input, None, None, self.threads, &mut scratch.hidden)?;
        } else {
            scratch.hidden.clear();
            scratch.hidden.extend_from_slice(input);
        }
        if scratch.hidden.len() != self.hidden || input.iter().any(|value| !value.is_finite()) {
            return Err(invalid());
        }
        scratch.prepare_rope_tables(self.head_dim, state.position, self.theta)?;
        for (layer, cache) in self.layers.iter().zip(&mut state.layers) {
            normalize_into(
                &scratch.hidden,
                &layer.norm,
                layer.norm_bias.as_deref(),
                self.eps,
                &mut scratch.normalized,
            )?;
            LinearProjection::forward_triple_into(
                &layer.q,
                &layer.k,
                &layer.v,
                &scratch.normalized,
                None,
                None,
                None,
                self.threads,
                &mut scratch.q,
                &mut scratch.k,
                &mut scratch.v,
            )?;
            crate::engine::apply_rope_neox_with_tables(
                &mut scratch.q,
                self.heads,
                self.head_dim,
                &scratch.rope_cos,
                &scratch.rope_sin,
            )?;
            crate::engine::apply_rope_neox_with_tables(
                &mut scratch.k,
                self.kv_heads,
                self.head_dim,
                &scratch.rope_cos,
                &scratch.rope_sin,
            )?;
            append_attention_into(
                &scratch.q,
                &scratch.k,
                &scratch.v,
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.window,
                self.threads,
                cache,
                &mut scratch.scores,
                &mut scratch.attended,
            )?;
            layer.output.forward_vec_into(
                &scratch.attended,
                None,
                None,
                self.threads,
                &mut scratch.projected,
            )?;
            scaled_residual_add(&mut scratch.hidden, &scratch.projected, &layer.attn_scale);
            normalize_into(
                &scratch.hidden,
                &layer.ffn_norm,
                layer.ffn_bias.as_deref(),
                self.eps,
                &mut scratch.normalized,
            )?;
            if let Some(gate) = &layer.gate {
                LinearProjection::forward_pair_into(
                    &layer.up,
                    gate,
                    &scratch.normalized,
                    None,
                    None,
                    self.threads,
                    &mut scratch.up,
                    &mut scratch.gate,
                )?;
                swiglu_in_place(&mut scratch.gate, &scratch.up);
                std::mem::swap(&mut scratch.up, &mut scratch.gate);
            } else {
                layer.up.forward_vec_into(
                    &scratch.normalized,
                    None,
                    None,
                    self.threads,
                    &mut scratch.up,
                )?;
                gelu_erf_in_place(&mut scratch.up);
            }
            layer.down.forward_vec_into(
                &scratch.up,
                None,
                None,
                self.threads,
                &mut scratch.projected,
            )?;
            scaled_residual_add(&mut scratch.hidden, &scratch.projected, &layer.ffn_scale);
        }
        if let Some(norm) = &self.final_norm {
            rms_norm_checked_in_place(&mut scratch.hidden, norm, self.eps)?;
        }
        if let Some(proj) = &self.output {
            proj.forward_vec_into(
                &scratch.hidden,
                None,
                None,
                self.threads,
                &mut scratch.projected,
            )?;
            std::mem::swap(&mut scratch.hidden, &mut scratch.projected);
        }
        if scratch.hidden.iter().any(|value| !value.is_finite()) {
            return Err(invalid());
        }
        append.commit();
        Ok(&scratch.hidden)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Batched Mimi transformer executes I8MM GEMM QKV/O/FFN, RoPE, causal attention, and atomic KV commits."
    )]
    fn forward_batch_with_scratch(
        &self,
        inputs: &[f32],
        count: usize,
        state: &mut TransformerState,
        scratch: &mut CodecTransformerScratch,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        if count == 0 {
            out.clear();
            return Ok(());
        }
        if count == 1 {
            let row = self.step_with_scratch(inputs, state, scratch)?;
            out.clear();
            out.extend_from_slice(row);
            return Ok(());
        }
        let in_width = self.input.as_ref().map_or(self.hidden, |proj| proj.in_dim);
        let expected_in = count.checked_mul(in_width).ok_or_else(invalid)?;
        if inputs.len() != expected_in || inputs.iter().any(|value| !value.is_finite()) {
            return Err(invalid());
        }
        let stride = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(invalid)?;
        let append = TransformerAppend::new_batch(state, stride, self.window, count)?;
        let state = &mut *append.state;
        if state.layers.is_empty() {
            let reserve = self.window.map_or(count.saturating_mul(stride), |w| {
                (w + count).saturating_mul(stride)
            });
            state.layers.resize_with(self.layers.len(), || KvState {
                keys: Vec::with_capacity(reserve),
                values: Vec::with_capacity(reserve),
                head: 0,
            });
        }
        if state.layers.len() != self.layers.len() {
            return Err(invalid());
        }

        if let Some(proj) = &self.input {
            proj.forward_batch_into(inputs, count, None, self.threads, &mut scratch.hidden)?;
        } else {
            scratch.hidden.clear();
            scratch.hidden.extend_from_slice(inputs);
        }
        if scratch.hidden.len() != count * self.hidden {
            return Err(invalid());
        }

        scratch.prepare_rope_tables_batch(self.head_dim, state.position, count, self.theta)?;
        let half = self.head_dim / 2;
        let query_width = self.heads * self.head_dim;

        for (layer, cache) in self.layers.iter().zip(&mut state.layers) {
            normalize_batch_into(
                &scratch.hidden,
                count,
                self.hidden,
                &layer.norm,
                layer.norm_bias.as_deref(),
                self.eps,
                self.threads,
                &mut scratch.normalized,
            )?;
            LinearProjection::forward_batch_group_into(
                &mut [
                    (&layer.q, None, &mut scratch.q),
                    (&layer.k, None, &mut scratch.k),
                    (&layer.v, None, &mut scratch.v),
                ],
                &scratch.normalized,
                count,
                self.threads,
            )?;
            apply_rope_batch(
                &mut scratch.q,
                count,
                self.heads,
                self.head_dim,
                &scratch.rope_cos,
                &scratch.rope_sin,
                self.threads,
            )?;
            apply_rope_batch(
                &mut scratch.k,
                count,
                self.kv_heads,
                self.head_dim,
                &scratch.rope_cos,
                &scratch.rope_sin,
                self.threads,
            )?;
            let _ = half;
            let _ = query_width;
            append_batch_attention_into(
                &scratch.q,
                &scratch.k,
                &scratch.v,
                count,
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.window,
                self.threads,
                cache,
                &mut scratch.scores,
                &mut scratch.attended,
            )?;
            layer.output.forward_batch_into(
                &scratch.attended,
                count,
                None,
                self.threads,
                &mut scratch.projected,
            )?;
            scaled_residual_add_batch(
                &mut scratch.hidden,
                &scratch.projected,
                &layer.attn_scale,
                self.hidden,
                self.threads,
            );
            normalize_batch_into(
                &scratch.hidden,
                count,
                self.hidden,
                &layer.ffn_norm,
                layer.ffn_bias.as_deref(),
                self.eps,
                self.threads,
                &mut scratch.normalized,
            )?;
            if let Some(gate) = &layer.gate {
                LinearProjection::forward_batch_group_into(
                    &mut [
                        (&layer.up, None, &mut scratch.up),
                        (gate, None, &mut scratch.gate),
                    ],
                    &scratch.normalized,
                    count,
                    self.threads,
                )?;
                crate::engine::swiglu_in_place_parallel(
                    &mut scratch.gate,
                    &scratch.up,
                    self.threads,
                );
                std::mem::swap(&mut scratch.up, &mut scratch.gate);
            } else {
                layer.up.forward_batch_into(
                    &scratch.normalized,
                    count,
                    None,
                    self.threads,
                    &mut scratch.up,
                )?;
                gelu_erf_in_place_parallel(&mut scratch.up, self.threads);
            }
            layer.down.forward_batch_into(
                &scratch.up,
                count,
                None,
                self.threads,
                &mut scratch.projected,
            )?;
            scaled_residual_add_batch(
                &mut scratch.hidden,
                &scratch.projected,
                &layer.ffn_scale,
                self.hidden,
                self.threads,
            );
        }

        if let Some(norm) = &self.final_norm {
            rms_norm_checked_batch_in_place(
                &mut scratch.hidden,
                count,
                self.hidden,
                norm,
                self.eps,
                self.threads,
            )?;
        }
        if let Some(proj) = &self.output {
            proj.forward_batch_into(
                &scratch.hidden,
                count,
                None,
                self.threads,
                &mut scratch.projected,
            )?;
            std::mem::swap(&mut scratch.hidden, &mut scratch.projected);
        }
        if scratch.hidden.iter().any(|value| !value.is_finite()) {
            return Err(invalid());
        }
        append.commit();
        out.clear();
        out.extend_from_slice(&scratch.hidden);
        Ok(())
    }
}

#[derive(Default)]
struct CodecTransformerScratch {
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    up: Vec<f32>,
    gate: Vec<f32>,
    rope_denoms: Vec<f32>,
    rope_denoms_key: Option<(usize, u32)>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl CodecTransformerScratch {
    fn prepare_rope_tables(&mut self, head_dim: usize, pos: usize, theta: f32) -> io::Result<()> {
        self.prepare_rope_tables_batch(head_dim, pos, 1, theta)
    }

    fn prepare_rope_tables_batch(
        &mut self,
        head_dim: usize,
        start_pos: usize,
        count: usize,
        theta: f32,
    ) -> io::Result<()> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(invalid());
        }
        let half = head_dim / 2;
        let key = (head_dim, theta.to_bits());
        if self.rope_denoms_key != Some(key) {
            let hd_f = usize_to_f32(head_dim);
            self.rope_denoms.clear();
            self.rope_denoms.reserve(half);
            for i in 0..half {
                let exponent = usize_to_f32(2 * i) / hd_f;
                self.rope_denoms.push(theta.powf(exponent));
            }
            self.rope_denoms_key = Some(key);
        }
        let total = count.checked_mul(half).ok_or_else(invalid)?;
        self.rope_cos.clear();
        self.rope_sin.clear();
        self.rope_cos.reserve(total);
        self.rope_sin.reserve(total);
        for t in 0..count {
            let pos_f = usize_to_f32(start_pos + t);
            for &denom in &self.rope_denoms {
                let freq = pos_f / denom;
                let (sin_v, cos_v) = freq.sin_cos();
                self.rope_cos.push(cos_v);
                self.rope_sin.push(sin_v);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
fn normalize(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) -> io::Result<Vec<f32>> {
    let mut output = Vec::new();
    normalize_into(input, weight, bias, eps, &mut output)?;
    Ok(output)
}

#[inline(always)]
fn slice_sum_simd<S: Simd>(simd: S, values: &[f32]) -> f32 {
    let (chunks, tail) = values.as_chunks::<4>();
    let (pairs, rem) = chunks.as_chunks::<2>();
    let mut acc0 = f32x4::splat(simd, 0.0_f32);
    let mut acc1 = f32x4::splat(simd, 0.0_f32);
    for pair in pairs {
        acc0 += f32x4::from_slice(simd, &pair[0]);
        acc1 += f32x4::from_slice(simd, &pair[1]);
    }
    for chunk in rem {
        acc0 += f32x4::from_slice(simd, chunk);
    }
    let mut lanes = [0.0_f32; 4];
    (acc0 + acc1).store_slice(&mut lanes);
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for &v in tail {
        sum += v;
    }
    sum
}

#[inline(always)]
fn variance_sum_simd<S: Simd>(simd: S, values: &[f32], mean: f32) -> f32 {
    let mean_v = f32x4::splat(simd, mean);
    let (chunks, tail) = values.as_chunks::<4>();
    let (pairs, rem) = chunks.as_chunks::<2>();
    let mut acc0 = f32x4::splat(simd, 0.0_f32);
    let mut acc1 = f32x4::splat(simd, 0.0_f32);
    for pair in pairs {
        let d0 = f32x4::from_slice(simd, &pair[0]) - mean_v;
        let d1 = f32x4::from_slice(simd, &pair[1]) - mean_v;
        acc0 = d0.mul_add(d0, acc0);
        acc1 = d1.mul_add(d1, acc1);
    }
    for chunk in rem {
        let d = f32x4::from_slice(simd, chunk) - mean_v;
        acc0 = d.mul_add(d, acc0);
    }
    let mut lanes = [0.0_f32; 4];
    (acc0 + acc1).store_slice(&mut lanes);
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for &v in tail {
        let d = v - mean;
        sum = d.mul_add(d, sum);
    }
    sum
}

#[inline(always)]
fn layer_norm_apply_simd<S: Simd>(
    simd: S,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    mean: f32,
    inv: f32,
    dst: &mut [f32],
) {
    let mean_v = f32x4::splat(simd, mean);
    let inv_v = f32x4::splat(simd, inv);
    let (in_c, in_t) = input.as_chunks::<4>();
    let (w_c, w_t) = weight.as_chunks::<4>();
    let (b_c, b_t) = bias.as_chunks::<4>();
    let (d_c, d_t) = dst.as_chunks_mut::<4>();
    for (((xc, wc), bc), dc) in in_c.iter().zip(w_c).zip(b_c).zip(d_c) {
        let norm = (f32x4::from_slice(simd, xc) - mean_v) * inv_v;
        norm.mul_add(f32x4::from_slice(simd, wc), f32x4::from_slice(simd, bc))
            .store_slice(dc);
    }
    for (((&x, &w), &b), d) in in_t.iter().zip(w_t).zip(b_t).zip(d_t) {
        *d = ((x - mean) * inv).mul_add(w, b);
    }
}

#[inline(always)]
fn scaled_residual_add_simd<S: Simd>(simd: S, dst: &mut [f32], value: &[f32], scale: &[f32]) {
    let n = dst.len().min(value.len()).min(scale.len());
    let (dst_chunks, dst_tail) = dst[..n].as_chunks_mut::<4>();
    let (val_chunks, val_tail) = value[..n].as_chunks::<4>();
    let (sc_chunks, sc_tail) = scale[..n].as_chunks::<4>();
    for ((dc, vc), sc) in dst_chunks.iter_mut().zip(val_chunks).zip(sc_chunks) {
        let dv = f32x4::from_slice(simd, dc);
        let vv = f32x4::from_slice(simd, vc);
        let sv = f32x4::from_slice(simd, sc);
        vv.mul_add(sv, dv).store_slice(dc);
    }
    for ((d, &v), &s) in dst_tail.iter_mut().zip(val_tail).zip(sc_tail) {
        *d = v.mul_add(s, *d);
    }
}

fn scaled_residual_add(dst: &mut [f32], value: &[f32], scale: &[f32]) {
    let level = Level::new();
    dispatch!(level, simd => scaled_residual_add_simd(simd, dst, value, scale));
}

fn scaled_residual_add_batch(
    dst: &mut [f32],
    value: &[f32],
    scale: &[f32],
    hidden: usize,
    threads: usize,
) {
    let level = Level::new();
    if threads > 1 && dst.len() >= 4096 && dst.len().is_multiple_of(hidden) {
        crate::engine::row_workers::run_aligned(dst, threads, hidden, &|elem_off, dst_chunk| {
            let val_chunk = &value[elem_off..elem_off + dst_chunk.len()];
            dispatch!(level, simd => {
                for (dst_tok, val_tok) in dst_chunk
                    .chunks_exact_mut(hidden)
                    .zip(val_chunk.chunks_exact(hidden))
                {
                    scaled_residual_add_simd(simd, dst_tok, val_tok, scale);
                }
            });
        });
    } else {
        dispatch!(level, simd => {
            for (dst_tok, val_tok) in dst
                .chunks_exact_mut(hidden)
                .zip(value.chunks_exact(hidden))
            {
                scaled_residual_add_simd(simd, dst_tok, val_tok, scale);
            }
        });
    }
}

fn apply_rope_batch(
    buf: &mut [f32],
    count: usize,
    num_heads: usize,
    head_dim: usize,
    cos_all: &[f32],
    sin_all: &[f32],
    threads: usize,
) -> io::Result<()> {
    let width = num_heads.checked_mul(head_dim).ok_or_else(invalid)?;
    let expected_buf_len = count.checked_mul(width).ok_or_else(invalid)?;
    if head_dim == 0 || !head_dim.is_multiple_of(2) || width == 0 || buf.len() != expected_buf_len {
        return Err(invalid());
    }
    let half = head_dim / 2;
    let expected_trig_len = count.checked_mul(half).ok_or_else(invalid)?;
    if cos_all.len() != expected_trig_len || sin_all.len() != expected_trig_len {
        return Err(invalid());
    }
    if count == 0 {
        return Ok(());
    }
    if threads > 1 && count >= 2 {
        let failed = AtomicBool::new(false);
        crate::engine::row_workers::run_aligned(buf, threads, width, &|elem_off, chunk| {
            let t_start = elem_off / width;
            for (local_t, tok) in chunk.chunks_exact_mut(width).enumerate() {
                let t = t_start + local_t;
                if crate::engine::apply_rope_neox_with_tables(
                    tok,
                    num_heads,
                    head_dim,
                    &cos_all[t * half..(t + 1) * half],
                    &sin_all[t * half..(t + 1) * half],
                )
                .is_err()
                {
                    failed.store(true, Ordering::Relaxed);
                }
            }
        });
        if failed.load(Ordering::Relaxed) {
            return Err(invalid());
        }
        return Ok(());
    }
    for (t, tok) in buf.chunks_exact_mut(width).enumerate() {
        crate::engine::apply_rope_neox_with_tables(
            tok,
            num_heads,
            head_dim,
            &cos_all[t * half..(t + 1) * half],
            &sin_all[t * half..(t + 1) * half],
        )?;
    }
    Ok(())
}

// Abramowitz & Stegun 7.1.26 constants for erfc(|x| / sqrt(2)).
const GELU_ERF_P: f32 = 0.327_591_1;
const GELU_ERF_A1: f32 = 0.254_829_592;
const GELU_ERF_A2: f32 = -0.284_496_736;
const GELU_ERF_A3: f32 = 1.421_413_741;
const GELU_ERF_A4: f32 = -1.453_152_027;
const GELU_ERF_A5: f32 = 1.061_405_429;

#[inline(always)]
fn gelu_erf_slice_simd<S: Simd>(simd: S, values: &mut [f32]) {
    // Abramowitz & Stegun 7.1.26 erfc(|x| / sqrt(2)) paired with exp_f32x4(-z^2),
    // keeping exp_f32x4 strictly in its non-positive input domain.
    let zero = f32x4::splat(simd, 0.0_f32);
    let half = f32x4::splat(simd, 0.5_f32);
    let one = f32x4::splat(simd, 1.0_f32);
    let inv_sqrt2 = f32x4::splat(simd, std::f32::consts::FRAC_1_SQRT_2);
    let pv = f32x4::splat(simd, GELU_ERF_P);
    let a1 = f32x4::splat(simd, GELU_ERF_A1);
    let a2 = f32x4::splat(simd, GELU_ERF_A2);
    let a3 = f32x4::splat(simd, GELU_ERF_A3);
    let a4 = f32x4::splat(simd, GELU_ERF_A4);
    let a5 = f32x4::splat(simd, GELU_ERF_A5);

    let (chunks, tail) = values.as_chunks_mut::<4>();
    for chunk in chunks {
        let x = f32x4::from_slice(simd, chunk);
        let z = x * inv_sqrt2;
        let az = z.abs();
        let t = one / pv.mul_add(az, one);
        let poly = a5.mul_add(t, a4);
        let poly = poly.mul_add(t, a3);
        let poly = poly.mul_add(t, a2);
        let poly = poly.mul_add(t, a1) * t;
        let e = crate::engine::exp_f32x4(simd, -(z * z));
        let erfc_abs = poly * e;
        let half_cdf = x
            .simd_lt(zero)
            .select(half * erfc_abs, one - half * erfc_abs);
        (x * half_cdf).store_slice(chunk);
    }
    for value in tail {
        *value = gelu_erf(*value);
    }
}

fn gelu_erf_in_place(values: &mut [f32]) {
    let level = Level::new();
    dispatch!(level, simd => gelu_erf_slice_simd(simd, values));
}

fn gelu_erf_in_place_parallel(values: &mut [f32], threads: usize) {
    let level = Level::new();
    if threads > 1 && values.len() >= 4096 {
        crate::engine::row_workers::run_aligned(values, threads, 4, &|_, chunk| {
            dispatch!(level, simd => gelu_erf_slice_simd(simd, chunk));
        });
    } else {
        dispatch!(level, simd => gelu_erf_slice_simd(simd, values));
    }
}

#[inline(always)]
fn sum_sq_simd<S: Simd>(simd: S, values: &[f32]) -> f32 {
    let (chunks, tail) = values.as_chunks::<4>();
    let (pairs, rem) = chunks.as_chunks::<2>();
    let mut acc0 = f32x4::splat(simd, 0.0_f32);
    let mut acc1 = f32x4::splat(simd, 0.0_f32);
    for pair in pairs {
        let v0 = f32x4::from_slice(simd, &pair[0]);
        let v1 = f32x4::from_slice(simd, &pair[1]);
        acc0 = v0.mul_add(v0, acc0);
        acc1 = v1.mul_add(v1, acc1);
    }
    for chunk in rem {
        let v = f32x4::from_slice(simd, chunk);
        acc0 = v.mul_add(v, acc0);
    }
    let mut lanes = [0.0_f32; 4];
    (acc0 + acc1).store_slice(&mut lanes);
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for &v in tail {
        sum = v.mul_add(v, sum);
    }
    sum
}

#[inline(always)]
fn rms_scale_simd<S: Simd>(simd: S, input: &[f32], weight: &[f32], scale: f32, dst: &mut [f32]) {
    let scale_v = f32x4::splat(simd, scale);
    let (in_c, in_t) = input.as_chunks::<4>();
    let (w_c, w_t) = weight.as_chunks::<4>();
    let (d_c, d_t) = dst.as_chunks_mut::<4>();
    for ((xc, wc), dc) in in_c.iter().zip(w_c).zip(d_c) {
        let xv = f32x4::from_slice(simd, xc);
        let wv = f32x4::from_slice(simd, wc);
        ((xv * scale_v) * wv).store_slice(dc);
    }
    for ((&x, &w), d) in in_t.iter().zip(w_t).zip(d_t) {
        *d = (x * scale) * w;
    }
}

#[inline(always)]
fn rms_scale_in_place_simd<S: Simd>(simd: S, data: &mut [f32], weight: &[f32], scale: f32) {
    let scale_v = f32x4::splat(simd, scale);
    let (d_c, d_t) = data.as_chunks_mut::<4>();
    let (w_c, w_t) = weight.as_chunks::<4>();
    for (dc, wc) in d_c.iter_mut().zip(w_c) {
        let xv = f32x4::from_slice(simd, dc);
        let wv = f32x4::from_slice(simd, wc);
        ((xv * scale_v) * wv).store_slice(dc);
    }
    for (x, &w) in d_t.iter_mut().zip(w_t) {
        *x = (*x * scale) * w;
    }
}

fn rms_norm_checked_in_place(data: &mut [f32], weight: &[f32], eps: f32) -> io::Result<()> {
    if data.is_empty() || data.len() != weight.len() || !eps.is_finite() || eps <= 0.0 {
        return Err(invalid());
    }
    let count = count_float(data.len())?;
    let level = Level::new();
    let mean_sq = dispatch!(level, simd => sum_sq_simd(simd, data)) / count;
    let denominator = mean_sq + eps;
    if !mean_sq.is_finite() || !denominator.is_finite() {
        return Err(invalid());
    }
    let scale = 1.0 / denominator.sqrt();
    dispatch!(level, simd => rms_scale_in_place_simd(simd, data, weight, scale));
    if data.iter().any(|value| !value.is_finite()) {
        return Err(invalid());
    }
    Ok(())
}

fn rms_norm_checked_batch_in_place(
    data: &mut [f32],
    count: usize,
    hidden: usize,
    weight: &[f32],
    eps: f32,
    threads: usize,
) -> io::Result<()> {
    if hidden == 0
        || weight.len() != hidden
        || data.len() != count * hidden
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Err(invalid());
    }
    let count_f = count_float(hidden)?;
    let level = Level::new();
    if threads > 1 && count >= 2 {
        let had_error = AtomicBool::new(false);
        crate::engine::row_workers::run_aligned(data, threads, hidden, &|_, chunk| {
            for row in chunk.chunks_exact_mut(hidden) {
                let mean_sq = dispatch!(level, simd => sum_sq_simd(simd, row)) / count_f;
                let denominator = mean_sq + eps;
                if !mean_sq.is_finite() || !denominator.is_finite() {
                    had_error.store(true, Ordering::Relaxed);
                    return;
                }
                let scale = 1.0 / denominator.sqrt();
                dispatch!(level, simd => rms_scale_in_place_simd(simd, row, weight, scale));
                if row.iter().any(|value| !value.is_finite()) {
                    had_error.store(true, Ordering::Relaxed);
                    return;
                }
            }
        });
        if had_error.load(Ordering::Relaxed) {
            return Err(invalid());
        }
        return Ok(());
    }
    for row in data.chunks_exact_mut(hidden) {
        rms_norm_checked_in_place(row, weight, eps)?;
    }
    Ok(())
}

fn rms_norm_checked_slice_into(
    level: Level,
    input: &[f32],
    weight: &[f32],
    eps: f32,
    count_f: f32,
    dst: &mut [f32],
) -> bool {
    let mean_sq = dispatch!(level, simd => sum_sq_simd(simd, input)) / count_f;
    let denominator = mean_sq + eps;
    if !mean_sq.is_finite() || !denominator.is_finite() {
        return false;
    }
    let scale = 1.0 / denominator.sqrt();
    dispatch!(level, simd => rms_scale_simd(simd, input, weight, scale, dst));
    !dst.iter().any(|value| !value.is_finite())
}

fn layer_norm_checked_slice_into(
    level: Level,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    count_f: f32,
    dst: &mut [f32],
) -> bool {
    let mean = dispatch!(level, simd => slice_sum_simd(simd, input)) / count_f;
    let variance = dispatch!(level, simd => variance_sum_simd(simd, input, mean)) / count_f;
    let denominator = variance + eps;
    // A finite input can overflow the original F32 reduction. An infinite
    // variance would otherwise yield zero scale and apparently valid output.
    if !mean.is_finite() || !variance.is_finite() || !denominator.is_finite() {
        return false;
    }
    let inv = 1.0 / denominator.sqrt();
    dispatch!(level, simd => layer_norm_apply_simd(simd, input, weight, bias, mean, inv, dst));
    !dst.iter().any(|value| !value.is_finite())
}

fn rms_norm_checked_into(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    output: &mut Vec<f32>,
) -> io::Result<()> {
    if input.is_empty() || input.len() != weight.len() || !eps.is_finite() || eps <= 0.0 {
        return Err(invalid());
    }
    let count = count_float(input.len())?;
    let level = Level::new();
    output.resize(input.len(), 0.0);
    if !rms_norm_checked_slice_into(level, input, weight, eps, count, output) {
        return Err(invalid());
    }
    Ok(())
}

fn normalize_into(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    output: &mut Vec<f32>,
) -> io::Result<()> {
    let Some(bias) = bias else {
        return rms_norm_checked_into(input, weight, eps, output);
    };
    if input.is_empty()
        || input.len() != weight.len()
        || input.len() != bias.len()
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Err(invalid());
    }
    let count = count_float(input.len())?;
    let level = Level::new();
    output.resize(input.len(), 0.0);
    if !layer_norm_checked_slice_into(level, input, weight, bias, eps, count, output) {
        return Err(invalid());
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Normalizes batched hidden states across workers without per-frame weight finiteness rescans."
)]
fn normalize_batch_into(
    inputs: &[f32],
    count: usize,
    hidden: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    threads: usize,
    output: &mut Vec<f32>,
) -> io::Result<()> {
    if hidden == 0
        || weight.len() != hidden
        || bias.is_some_and(|b| b.len() != hidden)
        || inputs.len() != count * hidden
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Err(invalid());
    }
    if count == 0 {
        output.clear();
        return Ok(());
    }
    let count_f = count_float(hidden)?;
    let level = Level::new();
    output.resize(inputs.len(), 0.0);
    if threads > 1 && count >= 2 {
        let had_error = AtomicBool::new(false);
        crate::engine::row_workers::run_aligned(output, threads, hidden, &|elem_off, dst_chunk| {
            let in_chunk = &inputs[elem_off..elem_off + dst_chunk.len()];
            for (in_row, dst_row) in in_chunk
                .chunks_exact(hidden)
                .zip(dst_chunk.chunks_exact_mut(hidden))
            {
                let ok = match bias {
                    Some(b) => layer_norm_checked_slice_into(
                        level, in_row, weight, b, eps, count_f, dst_row,
                    ),
                    None => {
                        rms_norm_checked_slice_into(level, in_row, weight, eps, count_f, dst_row)
                    }
                };
                if !ok {
                    had_error.store(true, Ordering::Relaxed);
                    return;
                }
            }
        });
        if had_error.load(Ordering::Relaxed) {
            return Err(invalid());
        }
        return Ok(());
    }
    for (in_row, dst_row) in inputs
        .chunks_exact(hidden)
        .zip(output.chunks_exact_mut(hidden))
    {
        let ok = match bias {
            Some(b) => {
                layer_norm_checked_slice_into(level, in_row, weight, b, eps, count_f, dst_row)
            }
            None => rms_norm_checked_slice_into(level, in_row, weight, eps, count_f, dst_row),
        };
        if !ok {
            return Err(invalid());
        }
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "Keep query/key/value geometry and owned cache explicit."
)]
fn append_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    heads: usize,
    kv_heads: usize,
    width: usize,
    window: Option<usize>,
    state: &mut KvState,
) -> io::Result<Vec<f32>> {
    let mut scores = Vec::new();
    let mut output = Vec::new();
    append_attention_into(
        query,
        key,
        value,
        heads,
        kv_heads,
        width,
        window,
        1,
        state,
        &mut scores,
        &mut output,
    )?;
    Ok(output)
}

thread_local! {
    static CODEC_ATTN_SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

fn with_codec_attn_scores<R>(needed: usize, action: impl FnOnce(&mut [f32]) -> R) -> R {
    CODEC_ATTN_SCORES.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            if buf.len() < needed {
                buf.resize(needed, 0.0_f32);
            }
            action(&mut buf[..needed])
        } else {
            let mut fallback = vec![0.0_f32; needed];
            action(&mut fallback)
        }
    })
}

#[inline(always)]
fn softmax_f32_row_simd<S: Simd>(simd: S, scores: &mut [f32], max_score: f32) -> Option<f32> {
    let max_v = f32x4::splat(simd, max_score);
    let mut sum_v = f32x4::splat(simd, 0.0_f32);
    let (chunks, tail) = scores.as_chunks_mut::<4>();
    for chunk in chunks {
        let sv = f32x4::from_slice(simd, chunk);
        let ev = crate::engine::exp_f32x4(simd, sv - max_v);
        ev.store_slice(chunk);
        sum_v += ev;
    }
    let mut lanes = [0.0_f32; 4];
    sum_v.store_slice(&mut lanes);
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for s in tail {
        *s = (*s - max_score).exp();
        sum += *s;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }
    Some(1.0_f32 / sum)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Executes a contiguous range of F32 KV head groups over ring-buffer spans using caller-local score scratch."
)]
fn attend_kv_group_range_spans_f32(
    level: Level,
    query: &[f32],
    spans: [(&[f32], &[f32]); 3],
    frames: usize,
    stride: usize,
    kvh_start: usize,
    kvh_count: usize,
    width: usize,
    gqa_ratio: usize,
    scale: f32,
    scores: &mut [f32],
    out_chunk: &mut [f32],
) -> bool {
    if gqa_ratio <= 8 {
        let mut ok = true;
        dispatch!(level, simd => {
            for local_kvh in 0..kvh_count {
                let kvh = kvh_start + local_kvh;
                let kv_head_off = kvh * width;
                let qh_base = kvh * gqa_ratio;
                let mut max_scores = [f32::NEG_INFINITY; 8];
                let mut frame_base = 0_usize;
                for &(k_span, _) in &spans {
                    let span_frames = k_span.len() / stride;
                    for local_f in 0..span_frames {
                        let offset = local_f * stride + kv_head_off;
                        let k_row = &k_span[offset..offset + width];
                        let frame = frame_base + local_f;
                        for (g, max_slot) in max_scores[..gqa_ratio].iter_mut().enumerate() {
                            let qh = qh_base + g;
                            let q_vec = &query[qh * width..(qh + 1) * width];
                            let s = f32_dot_simd(simd, q_vec, k_row) * scale;
                            scores[g * frames + frame] = s;
                            if s > *max_slot {
                                *max_slot = s;
                            }
                        }
                    }
                    frame_base += span_frames;
                }
                let mut inv_sums = [0.0_f32; 8];
                for g in 0..gqa_ratio {
                    let Some(inv_sum) = softmax_f32_row_simd(
                        simd,
                        &mut scores[g * frames..(g + 1) * frames],
                        max_scores[g],
                    ) else {
                        ok = false;
                        return;
                    };
                    inv_sums[g] = inv_sum;
                }
                let mut v_frame_base = 0_usize;
                for &(_, v_span) in &spans {
                    let span_frames = v_span.len() / stride;
                    for local_f in 0..span_frames {
                        let offset = local_f * stride + kv_head_off;
                        let v_row = &v_span[offset..offset + width];
                        let frame = v_frame_base + local_f;
                        for (g, &inv_sum) in inv_sums[..gqa_ratio].iter().enumerate() {
                            let local_qh = local_kvh * gqa_ratio + g;
                            let w = scores[g * frames + frame] * inv_sum;
                            let out_head = &mut out_chunk[local_qh * width..(local_qh + 1) * width];
                            axpy_simd(simd, w, v_row, out_head);
                        }
                    }
                    v_frame_base += span_frames;
                }
            }
        });
        ok
    } else {
        let row_scores = &mut scores[..frames];
        let mut ok = true;
        dispatch!(level, simd => {
            for local_kvh in 0..kvh_count {
                let kvh = kvh_start + local_kvh;
                let kv_head_off = kvh * width;
                let qh_base = kvh * gqa_ratio;
                for g in 0..gqa_ratio {
                    let qh = qh_base + g;
                    let local_qh = local_kvh * gqa_ratio + g;
                    let q_vec = &query[qh * width..(qh + 1) * width];
                    let mut max_score = f32::NEG_INFINITY;
                    let mut frame_base = 0_usize;
                    for &(k_span, _) in &spans {
                        let span_frames = k_span.len() / stride;
                        for local_f in 0..span_frames {
                            let offset = local_f * stride + kv_head_off;
                            let k_row = &k_span[offset..offset + width];
                            let s = f32_dot_simd(simd, q_vec, k_row) * scale;
                            row_scores[frame_base + local_f] = s;
                            if s > max_score {
                                max_score = s;
                            }
                        }
                        frame_base += span_frames;
                    }
                    let Some(inv_sum) = softmax_f32_row_simd(simd, row_scores, max_score) else {
                        ok = false;
                        return;
                    };
                    let out_head = &mut out_chunk[local_qh * width..(local_qh + 1) * width];
                    let mut v_frame_base = 0_usize;
                    for &(_, v_span) in &spans {
                        let span_frames = v_span.len() / stride;
                        for local_f in 0..span_frames {
                            let offset = local_f * stride + kv_head_off;
                            let v_row = &v_span[offset..offset + width];
                            let prob_unnorm = row_scores[v_frame_base + local_f];
                            axpy_simd(simd, prob_unnorm * inv_sum, v_row, out_head);
                        }
                        v_frame_base += span_frames;
                    }
                }
            }
        });
        ok
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep query/key/value geometry and owned cache explicit."
)]
// The enclosing TransformerAppend owns rollback and delayed window eviction.
fn append_attention_into(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    heads: usize,
    kv_heads: usize,
    width: usize,
    window: Option<usize>,
    threads: usize,
    state: &mut KvState,
    scores: &mut Vec<f32>,
    output: &mut Vec<f32>,
) -> io::Result<()> {
    let stride = kv_heads.checked_mul(width).ok_or_else(invalid)?;
    let query_width = heads.checked_mul(width).ok_or_else(invalid)?;
    if heads == 0
        || kv_heads == 0
        || width == 0
        || !heads.is_multiple_of(kv_heads)
        || query.len() != query_width
        || key.len() != stride
        || value.len() != stride
        || state.keys.len() != state.values.len()
        || !state.keys.len().is_multiple_of(stride)
        || window == Some(0)
        || query
            .iter()
            .chain(key)
            .chain(value)
            .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    state.keys.extend_from_slice(key);
    state.values.extend_from_slice(value);
    let total = state.keys.len() / stride;
    let frames = window.map_or(total, |window| total.min(window));
    let first = total - frames;
    let ring_cap = window.and_then(|w| w.checked_mul(stride));
    let spans = state.logical_spans(ring_cap, first, frames, stride);
    zero_workspace(output, query.len());
    let scale = 1.0 / count_float(width)?.sqrt();
    let gqa_ratio = heads / kv_heads;
    let needed_scores = if gqa_ratio <= 8 {
        gqa_ratio * frames
    } else {
        frames
    };
    let level = Level::new();
    if threads > 1 && kv_heads > 1 && output.len() >= 4 {
        let group_width = gqa_ratio * width;
        let had_error = AtomicBool::new(false);
        crate::engine::row_workers::run_aligned(
            output,
            threads,
            group_width,
            &|elem_off, out_chunk| {
                let kvh_start = elem_off / group_width;
                let kvh_count = out_chunk.len() / group_width;
                let ok = with_codec_attn_scores(needed_scores, |local_scores| {
                    attend_kv_group_range_spans_f32(
                        level,
                        query,
                        spans,
                        frames,
                        stride,
                        kvh_start,
                        kvh_count,
                        width,
                        gqa_ratio,
                        scale,
                        local_scores,
                        out_chunk,
                    )
                });
                if !ok {
                    had_error.store(true, Ordering::Relaxed);
                }
            },
        );
        if had_error.load(Ordering::Relaxed) {
            return Err(invalid());
        }
    } else {
        if scores.len() < needed_scores {
            scores.resize(needed_scores, 0.0_f32);
        }
        if !attend_kv_group_range_spans_f32(
            level,
            query,
            spans,
            frames,
            stride,
            0,
            kv_heads,
            width,
            gqa_ratio,
            scale,
            &mut scores[..needed_scores],
            output,
        ) {
            return Err(invalid());
        }
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err(invalid());
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Executes batched causal sliding-window F32 attention across tokens and KV head groups."
)]
fn append_batch_attention_into(
    q_all: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    count: usize,
    heads: usize,
    kv_heads: usize,
    width: usize,
    window: Option<usize>,
    threads: usize,
    state: &mut KvState,
    scores: &mut Vec<f32>,
    output: &mut Vec<f32>,
) -> io::Result<()> {
    let stride = kv_heads.checked_mul(width).ok_or_else(invalid)?;
    let query_width = heads.checked_mul(width).ok_or_else(invalid)?;
    if heads == 0
        || kv_heads == 0
        || width == 0
        || !heads.is_multiple_of(kv_heads)
        || q_all.len() != count * query_width
        || k_all.len() != count * stride
        || v_all.len() != count * stride
        || state.keys.len() != state.values.len()
        || !state.keys.len().is_multiple_of(stride)
        || window == Some(0)
        || q_all
            .iter()
            .chain(k_all)
            .chain(v_all)
            .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    let prior_frames = state.keys.len() / stride;
    state.keys.extend_from_slice(k_all);
    state.values.extend_from_slice(v_all);
    let ring_cap = window.and_then(|w| w.checked_mul(stride));
    zero_workspace(output, q_all.len());
    let scale = 1.0 / count_float(width)?.sqrt();
    let gqa_ratio = heads / kv_heads;
    let max_total = prior_frames + count;
    let max_frames = window.map_or(max_total, |w| max_total.min(w));
    let max_needed_scores = if gqa_ratio <= 8 {
        gqa_ratio * max_frames
    } else {
        max_frames
    };
    let level = Level::new();
    let group_width = gqa_ratio * width;
    if threads > 1 && count * kv_heads >= 2 && output.len() == count * query_width {
        let had_error = AtomicBool::new(false);
        crate::engine::row_workers::run_aligned(
            output,
            threads,
            group_width,
            &|elem_off, out_chunk| {
                let first_group = elem_off / group_width;
                let groups_here = out_chunk.len() / group_width;
                let ok = with_codec_attn_scores(max_needed_scores, |local_scores| {
                    for local_g in 0..groups_here {
                        let flat_group = first_group + local_g;
                        let t = flat_group / kv_heads;
                        let kvh = flat_group % kv_heads;
                        let total_t = prior_frames + t + 1;
                        let frames_t = window.map_or(total_t, |w| total_t.min(w));
                        let first_t = total_t - frames_t;
                        let needed_t = if gqa_ratio <= 8 {
                            gqa_ratio * frames_t
                        } else {
                            frames_t
                        };
                        let spans = state.logical_spans(ring_cap, first_t, frames_t, stride);
                        let q_tok = &q_all[t * query_width..(t + 1) * query_width];
                        let dst_group =
                            &mut out_chunk[local_g * group_width..(local_g + 1) * group_width];
                        if !attend_kv_group_range_spans_f32(
                            level,
                            q_tok,
                            spans,
                            frames_t,
                            stride,
                            kvh,
                            1,
                            width,
                            gqa_ratio,
                            scale,
                            &mut local_scores[..needed_t],
                            dst_group,
                        ) {
                            return false;
                        }
                    }
                    true
                });
                if !ok {
                    had_error.store(true, Ordering::Relaxed);
                }
            },
        );
        if had_error.load(Ordering::Relaxed) {
            return Err(invalid());
        }
    } else {
        if scores.len() < max_needed_scores {
            scores.resize(max_needed_scores, 0.0_f32);
        }
        for t in 0..count {
            let total_t = prior_frames + t + 1;
            let frames_t = window.map_or(total_t, |w| total_t.min(w));
            let first_t = total_t - frames_t;
            let needed_t = if gqa_ratio <= 8 {
                gqa_ratio * frames_t
            } else {
                frames_t
            };
            let spans = state.logical_spans(ring_cap, first_t, frames_t, stride);
            let q_tok = &q_all[t * query_width..(t + 1) * query_width];
            let out_tok = &mut output[t * query_width..(t + 1) * query_width];
            if !attend_kv_group_range_spans_f32(
                level,
                q_tok,
                spans,
                frames_t,
                stride,
                0,
                kv_heads,
                width,
                gqa_ratio,
                scale,
                &mut scores[..needed_t],
                out_tok,
            ) {
                return Err(invalid());
            }
        }
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err(invalid());
    }
    Ok(())
}

// Mimi uses erf GELU; the DAC's ConvNeXt uses the separate tanh GELU.
// Abramowitz & Stegun 7.1.26 erfc(|x| / sqrt(2)) matches `gelu_erf_slice_simd`
// in pure Rust without `libm`.
fn gelu_erf(value: f32) -> f32 {
    let z = value * std::f32::consts::FRAC_1_SQRT_2;
    let az = z.abs();
    let t = 1.0_f32 / GELU_ERF_P.mul_add(az, 1.0_f32);
    let poly = GELU_ERF_A5
        .mul_add(t, GELU_ERF_A4)
        .mul_add(t, GELU_ERF_A3)
        .mul_add(t, GELU_ERF_A2)
        .mul_add(t, GELU_ERF_A1)
        * t;
    let erfc_abs = poly * (-(z * z)).exp();
    let half_cdf = if value < 0.0_f32 {
        0.5_f32 * erfc_abs
    } else {
        1.0_f32 - 0.5_f32 * erfc_abs
    };
    value * half_cdf
}

struct Upsample {
    conv: CausalTransConv1d,
    block: ConvNeXtBlock,
}

struct EncoderStage {
    first: CausalConv1d,
    second: CausalConv1d,
    down: CausalConv1d,
}

struct Encoder {
    threads: usize,
    first: CausalConv1d,
    stages: Vec<EncoderStage>,
    last: CausalConv1d,
    transformer: Transformer,
    down: CausalConv1d,
    semantic: RvqEncodeSide,
    acoustic: RvqEncodeSide,
}

impl Encoder {
    fn load<S: CodecSource + ?Sized>(weights: &S, threads: usize) -> io::Result<Self> {
        let (filters, hidden, compress, kernel, residual, last_kernel, ratios) =
            Self::parse_geometry(weights)?;
        let mut stage_specs = Vec::with_capacity(4);
        let mut channels = filters;
        for (index, ratio) in ratios.into_iter().rev().enumerate() {
            let ratio = usize::try_from(ratio).map_err(|_| invalid())?;
            stage_specs.push((index, channels, ratio));
            channels *= 2;
        }
        let final_channels = channels;
        let load_first = || {
            conv(
                weights,
                "tok_enc.conv.0",
                1,
                filters,
                kernel,
                1,
                1,
                true,
                PadMode::Constant,
            )
        };
        let load_stages = |stage_threads: usize| {
            parallel_build(stage_specs.len(), stage_threads, |i| {
                let (index, ch, ratio) = stage_specs[i];
                load_encoder_stage(weights, ch, compress, residual, index, ratio)
            })
        };
        let load_tail = || Self::load_tail(weights, final_channels, hidden, last_kernel, 2048, 256);

        let (first, stages, transformer, (last, down, semantic, acoustic)) =
            if weights.parallel_load() && threads > 1 {
                let (first_res, stages_res, tfm_res, tail_res) = std::thread::scope(|scope| {
                    let stages_job = scope.spawn(|| load_stages(threads));
                    let tfm_job = scope.spawn(|| Transformer::load(weights, false, threads));
                    let tail_job = scope.spawn(load_tail);
                    let first_res = load_first();
                    let stages_res = stages_job.join().unwrap_or_else(|_| Err(invalid()));
                    let tfm_res = tfm_job.join().unwrap_or_else(|_| Err(invalid()));
                    let tail_res = tail_job.join().unwrap_or_else(|_| Err(invalid()));
                    (first_res, stages_res, tfm_res, tail_res)
                });
                (first_res?, stages_res?, tfm_res?, tail_res?)
            } else {
                (
                    load_first()?,
                    load_stages(1)?,
                    Transformer::load(weights, false, threads)?,
                    load_tail()?,
                )
            };
        Ok(Self {
            first,
            threads,
            stages,
            last,
            transformer,
            down,
            semantic,
            acoustic,
        })
    }

    fn parse_geometry<S: CodecSource + ?Sized>(
        weights: &S,
    ) -> io::Result<(usize, usize, usize, usize, usize, usize, Vec<u32>)> {
        let key = "qwen3-tts-tokenizer.encoder";
        let filters = dimension(weights, &format!("{key}.num_filters"))?;
        let hidden = dimension(weights, &format!("{key}.hidden_size"))?;
        let compress = dimension(weights, &format!("{key}.compress"))?;
        let kernel = dimension(weights, &format!("{key}.kernel_size"))?;
        let residual = dimension(weights, &format!("{key}.residual_kernel_size"))?;
        let last_kernel = dimension(weights, &format!("{key}.last_kernel_size"))?;
        let ratios = weights.u32_array_meta(&format!("{key}.upsampling_ratios"))?;
        let codebook_size = dimension(weights, &format!("{key}.codebook_size"))?;
        let codebook_dim = dimension(weights, &format!("{key}.vector_quantization_hidden_dim"))?;
        if filters != 64
            || hidden != 512
            || compress != 2
            || kernel != 7
            || residual != 3
            || last_kernel != 3
            || ratios != [8, 6, 5, 4]
            || codebook_size != 2048
            || codebook_dim != 256
        {
            return Err(invalid());
        }
        Ok((
            filters,
            hidden,
            compress,
            kernel,
            residual,
            last_kernel,
            ratios,
        ))
    }

    fn load_tail<S: CodecSource + ?Sized>(
        weights: &S,
        channels: usize,
        hidden: usize,
        last_kernel: usize,
        codebook_size: usize,
        codebook_dim: usize,
    ) -> io::Result<(CausalConv1d, CausalConv1d, RvqEncodeSide, RvqEncodeSide)> {
        Ok((
            conv(
                weights,
                "tok_enc.conv.14",
                channels,
                hidden,
                last_kernel,
                1,
                1,
                true,
                PadMode::Constant,
            )?,
            conv(
                weights,
                "tok_enc.downsample",
                hidden,
                hidden,
                4,
                1,
                2,
                false,
                PadMode::Replicate,
            )?,
            load_encode_side(
                weights,
                "tok_enc.vq_semantic",
                1,
                codebook_size,
                codebook_dim,
                hidden,
            )?,
            load_encode_side(
                weights,
                "tok_enc.vq_acoustic",
                15,
                codebook_size,
                codebook_dim,
                hidden,
            )?,
        ))
    }

    fn encode_cancellable(
        &self,
        samples: &[f32],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<[i32; 16]>> {
        cancel()?;
        if samples.len() < TOKENIZER_HOP_24K
            || samples.len() > 24_000 * 30
            || !samples.iter().all(|value| value.is_finite())
        {
            return Err(invalid());
        }
        // Preserve qt_extract_voice_ref's whole-frame reference alignment.
        // Generated references already contain an integral number of frames.
        let mut frames = samples.len() / TOKENIZER_HOP_24K * TOKENIZER_HOP_24K;
        let (mut hidden, _) =
            self.first
                .forward_parallel(&samples[..frames], frames, self.threads)?;
        for stage in &self.stages {
            cancel()?;
            // Keep the original residual. Apply ELU to the convolution's
            // padded input instead of copying the entire clip twice.
            let residual = hidden;
            (hidden, _) = stage.first.forward_parallel_with_activation(
                &residual,
                frames,
                self.threads,
                Some(elu_in_place_parallel),
            )?;
            elu_in_place_parallel(&mut hidden, self.threads);
            (hidden, _) = stage
                .second
                .forward_parallel(&hidden, frames, self.threads)?;
            add_in_place_parallel(&mut hidden, &residual, self.threads);
            drop(residual);
            elu_in_place_parallel(&mut hidden, self.threads);
            (hidden, frames) = stage.down.forward_parallel(&hidden, frames, self.threads)?;
        }
        cancel()?;
        elu_in_place_parallel(&mut hidden, self.threads);
        (hidden, frames) = self.last.forward_parallel(&hidden, frames, self.threads)?;
        let mut state = TransformerState::default();
        let mut scratch = CodecTransformerScratch::default();
        let mut transformed = Vec::with_capacity(hidden.len());
        cancel()?;
        self.transformer.forward_batch_with_scratch(
            &hidden,
            frames,
            &mut state,
            &mut scratch,
            &mut transformed,
        )?;
        cancel()?;
        (hidden, frames) = self
            .down
            .forward_parallel(&transformed, frames, self.threads)?;
        let mut flat = Vec::with_capacity(frames * 16);
        self.semantic
            .encode_parallel(&hidden, frames, self.threads, &mut flat)?;
        cancel()?;
        self.acoustic
            .encode_parallel(&hidden, frames, self.threads, &mut flat)?;
        codebook_major_to_frames(&flat, frames)
    }
}

#[allow(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn elu_slice_simd<S: Simd>(simd: S, values: &mut [f32]) {
    const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
    const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);

    let zero = f32x4::splat(simd, 0.0_f32);
    let one = f32x4::splat(simd, 1.0_f32);
    // exp(-18) is below half the spacing toward zero from -1 in f32.
    let min_input = f32x4::splat(simd, -18.0_f32);
    let c2 = f32x4::splat(simd, 0.5_f32);
    let c3 = f32x4::splat(simd, 1.0_f32 / 6.0_f32);
    let c4 = f32x4::splat(simd, 1.0_f32 / 24.0_f32);
    let c5 = f32x4::splat(simd, 1.0_f32 / 120.0_f32);
    let c6 = f32x4::splat(simd, 1.0_f32 / 720.0_f32);
    let c7 = f32x4::splat(simd, 1.0_f32 / 5_040.0_f32);
    let c8 = f32x4::splat(simd, 1.0_f32 / 40_320.0_f32);

    let (chunks, tail) = values.as_chunks_mut::<4>();
    for chunk in chunks {
        let x = f32x4::from_slice(simd, chunk);
        let negative = x.simd_lt(zero);
        if (!negative).all_true() {
            continue;
        }
        let z = negative.select(x.max(min_input), zero);
        let k = (z * f32x4::splat(simd, std::f32::consts::LOG2_E)).round_ties_even();
        let r = f32x4::splat(simd, -LN2_HI).mul_add(k, z);
        let r = f32x4::splat(simd, -LN2_LO).mul_add(k, r);

        // One polynomial covers the reduced interval |r| <= ln(2)/2. Degree eight
        // bounds its Taylor truncation below 3e-10 there. Reconstruct expm1
        // with an FMA so that the case k == 0 keeps the small polynomial result.
        let p = c8.mul_add(r, c7);
        let p = p.mul_add(r, c6);
        let p = p.mul_add(r, c5);
        let p = p.mul_add(r, c4);
        let p = p.mul_add(r, c3);
        let p = p.mul_add(r, c2);
        let expm1 = p.mul_add(r * r, r);
        let scale = ((i32x4::truncate_from(k) + 127) << 23_u32).bitcast::<f32x4<S>>();
        let activation = expm1.mul_add(scale, scale - one);
        negative.select(activation, x).store_slice(chunk);
    }
    for value in tail {
        if *value < 0.0 {
            *value = value.exp_m1();
        }
    }
}

fn elu_in_place_parallel(values: &mut [f32], threads: usize) {
    let level = Level::new();
    if threads > 1 && values.len() >= 4096 {
        crate::engine::row_workers::run_aligned(values, threads, 4, &|_, chunk| {
            dispatch!(level, simd => elu_slice_simd(simd, chunk));
        });
    } else {
        dispatch!(level, simd => elu_slice_simd(simd, values));
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn add_slice_in_place_simd<S: Simd>(simd: S, dst: &mut [f32], rhs: &[f32]) {
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    let (rhs_chunks, rhs_tail) = rhs.as_chunks::<4>();
    for (dc, rc) in dst_chunks.iter_mut().zip(rhs_chunks.iter()) {
        (f32x4::from_slice(simd, dc) + f32x4::from_slice(simd, rc)).store_slice(dc);
    }
    for (d, &r) in dst_tail.iter_mut().zip(rhs_tail.iter()) {
        *d += r;
    }
}

fn add_in_place_parallel(values: &mut [f32], rhs: &[f32], threads: usize) {
    let level = Level::new();
    if threads > 1 && values.len() >= 4096 {
        crate::engine::row_workers::run_aligned(values, threads, 4, &|offset, chunk| {
            let rhs_slice = &rhs[offset..offset + chunk.len()];
            dispatch!(level, simd => add_slice_in_place_simd(simd, chunk, rhs_slice));
        });
    } else {
        dispatch!(level, simd => add_slice_in_place_simd(simd, values, rhs));
    }
}

fn codebook_major_to_frames(codes: &[i32], frames: usize) -> io::Result<Vec<[i32; 16]>> {
    if codes.len() != frames.checked_mul(16).ok_or_else(invalid)? {
        return Err(invalid());
    }
    let mut output = vec![[0; 16]; frames];
    for (frame, row) in output.iter_mut().enumerate() {
        for (book, slot) in row.iter_mut().enumerate() {
            *slot = codes[book * frames + frame];
        }
    }
    Ok(output)
}

fn load_encoder_stage<S: CodecSource + ?Sized>(
    weights: &S,
    channels: usize,
    compress: usize,
    residual: usize,
    index: usize,
    ratio: usize,
) -> io::Result<EncoderStage> {
    let block = 1 + index * 3;
    Ok(EncoderStage {
        first: conv(
            weights,
            &format!("tok_enc.res.{block}.blk.1"),
            channels,
            channels / compress,
            residual,
            1,
            1,
            true,
            PadMode::Constant,
        )?,
        second: conv(
            weights,
            &format!("tok_enc.res.{block}.blk.3"),
            channels / compress,
            channels,
            1,
            1,
            1,
            true,
            PadMode::Constant,
        )?,
        down: conv(
            weights,
            &format!("tok_enc.conv.{}", block + 2),
            channels,
            channels * 2,
            ratio * 2,
            1,
            ratio,
            true,
            PadMode::Constant,
        )?,
    })
}

fn load_encode_side<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    count: usize,
    size: usize,
    width: usize,
    hidden: usize,
) -> io::Result<RvqEncodeSide> {
    let projection =
        weights.tensor_f32(&format!("{name}.input_proj.weight"), &[1, hidden, width])?;
    let codebooks = (0..count)
        .map(|index| weights.tensor_f32(&format!("{name}.{index}.codebook"), &[width, size]))
        .collect::<io::Result<Vec<_>>>()?;
    RvqEncodeSide::new(size, width, hidden, projection, codebooks)
}

fn load_rvq_group<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    count: usize,
    size: usize,
    width: usize,
    hidden: usize,
) -> io::Result<RvqGroup> {
    Ok(RvqGroup {
        num_codebooks: count,
        codebook_size: size,
        codebook_dim: width,
        hidden_dim: hidden,
        codebooks: (0..count)
            .map(|index| weights.tensor_f32(&format!("{name}.{index}.codebook"), &[width, size]))
            .collect::<io::Result<_>>()?,
        out_proj_w: weights
            .tensor_f32(&format!("{name}.output_proj.weight"), &[1, width, hidden])?,
    })
}

#[derive(Clone)]
struct DecodeState {
    audio: CodecStreamState,
    transformer: TransformerState,
}

pub(crate) struct Codec {
    threads: usize,
    weights_path: Option<std::path::PathBuf>,
    mapped_weights: Option<MappedWeights>,
    quantizer: RvqDecoder,
    pre: CausalConv1d,
    transformer: Transformer,
    upsample: Vec<Upsample>,
    dac: DacDecoder,
    encoder: Option<Encoder>,
    state: DecodeState,
    primed: Option<(Vec<[i32; 16]>, DecodeState)>,
    transformer_scratch: CodecTransformerScratch,
    flat_codes: Vec<i32>,
    decode_scratch: CodecDecodeScratch,
}

fn load_upsample_stage<S: CodecSource + ?Sized>(
    weights: &S,
    latent: usize,
    index: usize,
) -> io::Result<Upsample> {
    let name = format!("tok_dec.upsample.{index}");
    let dw_weight = weights.tensor_f32(&format!("{name}.dwconv.weight"), &[7, 1, latent])?;
    let pwconv1_w = weights.tensor_f32(&format!("{name}.pwconv1.weight"), &[latent, latent * 4])?;
    let pwconv1_b = weights.tensor_f32(&format!("{name}.pwconv1.bias"), &[latent * 4])?;
    let pwconv2_w = weights.tensor_f32(&format!("{name}.pwconv2.weight"), &[latent * 4, latent])?;
    let pwconv2_b = weights.tensor_f32(&format!("{name}.pwconv2.bias"), &[latent])?;
    Ok(Upsample {
        conv: trans_conv(weights, &format!("{name}.conv"), latent, latent, 2, 2)?,
        block: ConvNeXtBlock::from_weights_packed_only(
            latent,
            7,
            dw_weight,
            weights.tensor_f32(&format!("{name}.dwconv.bias"), &[latent])?,
            weights.tensor_f32(&format!("{name}.norm.weight"), &[latent])?,
            weights.tensor_f32(&format!("{name}.norm.bias"), &[latent])?,
            pwconv1_w,
            pwconv1_b,
            pwconv2_w,
            pwconv2_b,
            weights.tensor_f32(&format!("{name}.gamma"), &[latent])?,
        )?,
    })
}

fn load_dac_res_unit<S: CodecSource + ?Sized>(
    weights: &S,
    block_index: usize,
    next: usize,
    unit: usize,
    dilation: usize,
) -> io::Result<DacResUnit> {
    let unit_name = format!("tok_dec.dec.{}.res.{unit}", block_index + 1);
    Ok(DacResUnit {
        act1: snake(weights, &format!("{unit_name}.act1"), next)?,
        conv1: conv(
            weights,
            &format!("{unit_name}.conv1"),
            next,
            next,
            7,
            dilation,
            1,
            true,
            PadMode::Constant,
        )?,
        act2: snake(weights, &format!("{unit_name}.act2"), next)?,
        conv2: conv(
            weights,
            &format!("{unit_name}.conv2"),
            next,
            next,
            1,
            1,
            1,
            true,
            PadMode::Constant,
        )?,
    })
}

fn dac_layout(output_rate: u32) -> io::Result<(&'static [(usize, usize, usize)], usize)> {
    const STRIDES_24K: &[(usize, usize, usize)] =
        &[(0, 8, 1536), (1, 5, 768), (2, 4, 384), (3, 3, 192)];
    const STRIDES_48K: &[(usize, usize, usize)] = &[
        (0, 8, 1536),
        (1, 5, 768),
        (2, 4, 384),
        (3, 3, 192),
        (4, 2, 96),
    ];
    match output_rate {
        SAMPLE_RATE => Ok((STRIDES_24K, 96)),
        SAMPLE_RATE_48K => Ok((STRIDES_48K, 48)),
        _ => Err(invalid()),
    }
}

fn load_dac_decoder<S: CodecSource + ?Sized>(
    weights: &S,
    latent: usize,
    output_rate: u32,
    threads: usize,
) -> io::Result<DacDecoder> {
    let (strides, post_channels) = dac_layout(output_rate)?;
    load_dac_decoder_with_layout(
        weights,
        latent,
        output_rate,
        threads,
        strides,
        post_channels,
    )
}

fn load_dac_decoder_with_layout<S: CodecSource + ?Sized>(
    weights: &S,
    latent: usize,
    output_rate: u32,
    threads: usize,
    strides: &[(usize, usize, usize)],
    post_channels: usize,
) -> io::Result<DacDecoder> {
    const DILATIONS: [usize; 3] = [1, 3, 9];
    enum DacLoadItem {
        ConvPre(CausalConv1d),
        BlockHead(usize, SnakeBeta, CausalTransConv1d),
        ResUnit(usize, usize, DacResUnit),
        Post(SnakeBeta, CausalConv1d),
    }

    let first_channels = strides.first().map(|&(_, _, ch)| ch).ok_or_else(invalid)?;
    let num_blocks = strides.len();
    let total_tasks = 1 + num_blocks * 4 + 1;
    let post_task = total_tasks - 1;
    let post_snake_idx = num_blocks + 1;
    let post_conv_idx = num_blocks + 2;

    // 1 conv_pre + N * (1 block head + 3 res_units) + 1 post.
    let items = parallel_build(total_tasks, threads, |task| {
        if task == 0 {
            Ok(DacLoadItem::ConvPre(conv(
                weights,
                "tok_dec.dec.0.conv",
                latent,
                first_channels,
                7,
                1,
                1,
                true,
                PadMode::Constant,
            )?))
        } else if task == post_task {
            Ok(DacLoadItem::Post(
                snake(
                    weights,
                    &format!("tok_dec.dec.{post_snake_idx}.snake"),
                    post_channels,
                )?,
                conv(
                    weights,
                    &format!("tok_dec.dec.{post_conv_idx}.conv"),
                    post_channels,
                    1,
                    7,
                    1,
                    1,
                    true,
                    PadMode::Constant,
                )?,
            ))
        } else {
            let block_slot = (task - 1) / 4;
            let sub = (task - 1) % 4;
            let (idx, stride, channels) = strides[block_slot];
            let next = channels / 2;
            if sub == 0 {
                let name = format!("tok_dec.dec.{}", idx + 1);
                Ok(DacLoadItem::BlockHead(
                    block_slot,
                    snake(weights, &format!("{name}.snake"), channels)?,
                    trans_conv(
                        weights,
                        &format!("{name}.conv_t"),
                        channels,
                        next,
                        stride * 2,
                        stride,
                    )?,
                ))
            } else {
                let unit = sub - 1;
                Ok(DacLoadItem::ResUnit(
                    block_slot,
                    unit,
                    load_dac_res_unit(weights, idx, next, unit, DILATIONS[unit])?,
                ))
            }
        }
    })?;

    let mut conv_pre = None;
    let mut block_heads: Vec<Option<(SnakeBeta, CausalTransConv1d)>> = vec![None; num_blocks];
    let mut block_units: Vec<[Option<DacResUnit>; 3]> = vec![[None, None, None]; num_blocks];
    let mut post = None;
    for item in items {
        match item {
            DacLoadItem::ConvPre(c) => conv_pre = Some(c),
            DacLoadItem::BlockHead(b, s, tc) => {
                *block_heads.get_mut(b).ok_or_else(invalid)? = Some((s, tc));
            }
            DacLoadItem::ResUnit(b, u, ru) => {
                *block_units
                    .get_mut(b)
                    .and_then(|arr| arr.get_mut(u))
                    .ok_or_else(invalid)? = Some(ru);
            }
            DacLoadItem::Post(s, c) => post = Some((s, c)),
        }
    }
    let conv_pre = conv_pre.ok_or_else(invalid)?;
    let (snake_post, conv_post) = post.ok_or_else(invalid)?;
    let mut blocks = Vec::with_capacity(num_blocks);
    for (head_opt, [u0, u1, u2]) in block_heads.into_iter().zip(block_units) {
        let (snake1, trans_conv) = head_opt.ok_or_else(invalid)?;
        blocks.push(DacBlock {
            snake1,
            trans_conv,
            res_units: [
                u0.ok_or_else(invalid)?,
                u1.ok_or_else(invalid)?,
                u2.ok_or_else(invalid)?,
            ],
        });
    }
    let decoder = DacDecoder {
        conv_pre,
        blocks,
        snake_post,
        conv_post,
    };
    if decoder.sample_rate() != output_rate {
        return Err(invalid());
    }
    Ok(decoder)
}

impl Codec {
    #[expect(
        clippy::too_many_lines,
        reason = "Keep the complete pinned decoder tensor mapping together; each subgraph validates its own fixed geometry."
    )]
    pub(crate) fn load(weights: &Weights, threads: usize) -> io::Result<Self> {
        let output_rate = weights.u32("qwen3-tts-tokenizer.output_sample_rate")?;
        let decode_hop = match output_rate {
            SAMPLE_RATE => u32::try_from(TOKENIZER_HOP_24K).map_err(|_| invalid())?,
            SAMPLE_RATE_48K => u32::try_from(TOKENIZER_HOP_48K).map_err(|_| invalid())?,
            _ => return Err(invalid()),
        };
        let encode_hop = u32::try_from(TOKENIZER_HOP_24K).map_err(|_| invalid())?;
        for (key, expected) in [
            ("input_sample_rate", SAMPLE_RATE),
            ("decode_upsample_rate", decode_hop),
            ("encode_downsample_rate", encode_hop),
        ] {
            if weights.u32(&format!("qwen3-tts-tokenizer.{key}"))? != expected {
                return Err(invalid());
            }
        }
        let key = "qwen3-tts-tokenizer.decoder";
        let size = dimension(weights, &format!("{key}.codebook_size"))?;
        let width = dimension(weights, &format!("{key}.codebook_dim_internal"))?;
        let hidden = dimension(weights, &format!("{key}.vector_quantization_hidden_dim"))?;
        let latent = dimension(weights, &format!("{key}.latent_dim"))?;
        if dimension(weights, &format!("{key}.num_quantizers"))? != 16
            || dimension(weights, &format!("{key}.num_semantic_quantizers"))? != 1
            || size != 2048
            || width != 256
            || hidden != 512
            || latent != 1024
        {
            return Err(invalid());
        }
        let parallel = weights.is_mapped() && threads > 1;
        let step_threads = if parallel { threads } else { 1 };
        let load_quantizer = || {
            Ok::<_, io::Error>(RvqDecoder {
                semantic: load_rvq_group(weights, "tok_dec.vq_first", 1, size, width, hidden)?,
                acoustic: RvqGroup {
                    num_codebooks: 15,
                    codebook_size: size,
                    codebook_dim: width,
                    hidden_dim: hidden,
                    codebooks: parallel_build(15, step_threads, |idx| {
                        weights
                            .tensor_f32(&format!("tok_dec.vq_rest.{idx}.codebook"), &[width, size])
                    })?,
                    out_proj_w: weights
                        .tensor_f32("tok_dec.vq_rest.output_proj.weight", &[1, width, hidden])?,
                },
            })
        };
        let load_pre = || {
            conv(
                weights,
                "tok_dec.pre_conv",
                hidden,
                latent,
                3,
                1,
                1,
                true,
                PadMode::Constant,
            )
        };
        let load_upsample = || {
            parallel_build(2, step_threads.min(2), |index| {
                load_upsample_stage(weights, latent, index)
            })
        };
        let load_dac = || load_dac_decoder(weights, latent, output_rate, step_threads);
        let (quantizer, pre, transformer, upsample, dac) = if parallel {
            let (quantizer_res, pre_res, tfm_res, upsample_res, dac_res) =
                std::thread::scope(|scope| {
                    let q_job = scope.spawn(load_quantizer);
                    let tfm_job = scope.spawn(|| Transformer::load(weights, true, threads));
                    let up_job = scope.spawn(load_upsample);
                    let dac_job = scope.spawn(load_dac);
                    let pre_res = load_pre();
                    let q_res = q_job.join().unwrap_or_else(|_| Err(invalid()));
                    let tfm_res = tfm_job.join().unwrap_or_else(|_| Err(invalid()));
                    let up_res = up_job.join().unwrap_or_else(|_| Err(invalid()));
                    let dac_res = dac_job.join().unwrap_or_else(|_| Err(invalid()));
                    (q_res, pre_res, tfm_res, up_res, dac_res)
                });
            (quantizer_res?, pre_res?, tfm_res?, upsample_res?, dac_res?)
        } else {
            (
                load_quantizer()?,
                load_pre()?,
                Transformer::load(weights, true, threads)?,
                load_upsample()?,
                load_dac()?,
            )
        };
        let mut codec = Self {
            threads,
            weights_path: Some(weights.path().to_path_buf()),
            mapped_weights: weights.retain_mapped_view(),
            quantizer,
            pre,
            transformer,
            upsample,
            dac,
            encoder: None,
            state: DecodeState {
                audio: CodecStreamState::default(),
                transformer: TransformerState::default(),
            },
            primed: None,
            transformer_scratch: CodecTransformerScratch::default(),
            flat_codes: Vec::new(),
            decode_scratch: CodecDecodeScratch::default(),
        };
        codec.reset();
        Ok(codec)
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.dac.sample_rate()
    }

    pub(crate) fn hop(&self) -> usize {
        if self.sample_rate() == SAMPLE_RATE_48K {
            TOKENIZER_HOP_48K
        } else {
            TOKENIZER_HOP_24K
        }
    }

    pub(crate) fn discard_reference(&mut self) {
        self.primed = None;
    }

    pub(crate) fn reset(&mut self) {
        let audio = &mut self.state.audio;
        audio.pos = 0;
        zero_workspace(
            &mut audio.pre_conv,
            self.pre.stream_context_frames() * self.pre.in_c,
        );
        zero_workspace_group(
            &mut audio.upsample_dw,
            self.upsample
                .iter()
                .map(|stage| (stage.block.kernel - 1) * stage.block.channels),
        );
        zero_workspace(
            &mut audio.dac_pre,
            self.dac.conv_pre.stream_context_frames() * self.dac.conv_pre.in_c,
        );
        zero_workspace_group(
            &mut audio.dac_carry,
            self.dac
                .blocks
                .iter()
                .map(|block| block.trans_conv.carry_frames() * block.trans_conv.out_c),
        );
        audio
            .dac_ru
            .resize_with(self.dac.blocks.len(), Default::default);
        for (slot, block) in audio.dac_ru.iter_mut().zip(&self.dac.blocks) {
            for (buf, unit) in slot.iter_mut().zip(&block.res_units) {
                zero_workspace(buf, unit.conv1.stream_context_frames() * unit.conv1.in_c);
            }
        }
        zero_workspace(
            &mut audio.dac_post,
            self.dac.conv_post.stream_context_frames() * self.dac.conv_post.in_c,
        );
        audio.kv_k.clear();
        audio.kv_v.clear();
        self.state.transformer = TransformerState::default();
    }

    pub(crate) fn decode_cancellable(
        &mut self,
        codes: &[[i32; 16]],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<f32>> {
        self.reset();
        self.decode_stream_cancellable(codes, cancel)
            .map(Cow::into_owned)
    }

    fn step_codec_batch<'a>(
        &'a mut self,
        codes: &[[i32; 16]],
        run_audio: bool,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<&'a [f32]> {
        let count = codes.len();
        debug_assert!(count != 0);
        cancel()?;
        if count == 1 {
            self.quantizer
                .decode_into(&codes[0], 1, &mut self.decode_scratch)?;
        } else {
            self.flat_codes.clear();
            let needed_codes = count * 16;
            if self.flat_codes.capacity() < needed_codes {
                self.flat_codes
                    .reserve(needed_codes - self.flat_codes.capacity());
            }
            for row in codes {
                self.flat_codes.extend_from_slice(row);
            }
            self.quantizer
                .decode_into(&self.flat_codes, count, &mut self.decode_scratch)?;
        }
        self.pre.forward_stream_into(
            &self.decode_scratch.rvq_sem_out,
            count,
            &mut self.state.audio.pre_conv,
            self.threads,
            &mut self.decode_scratch.conv_ext,
            &mut self.decode_scratch.pre_out,
        )?;
        let pre_width = self.decode_scratch.pre_out.len() / count;
        if pre_width == 0 || pre_width * count != self.decode_scratch.pre_out.len() {
            return Err(invalid());
        }
        cancel()?;
        let tfm_res = self.transformer.forward_batch_with_scratch(
            &self.decode_scratch.pre_out,
            count,
            &mut self.state.transformer,
            &mut self.transformer_scratch,
            &mut self.decode_scratch.latents,
        );
        if !run_audio {
            self.decode_scratch.latents.clear();
        }
        tfm_res?;
        if !run_audio {
            self.state.audio.pos = self
                .state
                .audio
                .pos
                .checked_add(count)
                .ok_or_else(invalid)?;
            return Ok(&[]);
        }

        let mut frames = count;
        let mut has_upsampled = false;
        for (stage, context) in self.upsample.iter().zip(&mut self.state.audio.upsample_dw) {
            cancel()?;
            let input = if has_upsampled {
                self.decode_scratch.upsample_b.as_slice()
            } else {
                self.decode_scratch.latents.as_slice()
            };
            let next_frames = stage.conv.forward_into(
                input,
                frames,
                self.threads,
                &mut self.decode_scratch.trans_carry,
                &mut self.decode_scratch.upsample_a,
            )?;
            stage.block.forward_stream_into(
                &self.decode_scratch.upsample_a,
                next_frames,
                context,
                self.threads,
                &mut self.decode_scratch.conv_ext,
                &mut self.decode_scratch.upsample_b,
            )?;
            has_upsampled = true;
            frames = next_frames;
        }
        cancel()?;
        let dac_input = if has_upsampled {
            self.decode_scratch.upsample_b.as_slice()
        } else {
            self.decode_scratch.latents.as_slice()
        };
        let hop = self.hop();
        let samples = self.dac.forward_stream_with_dac_scratch(
            dac_input,
            frames,
            &mut self.state.audio,
            self.threads,
            &mut self.decode_scratch.dac,
        )?;
        let expected_samples = count.checked_mul(hop).ok_or_else(invalid)?;
        if samples.len() != expected_samples || !samples.iter().all(|value| value.is_finite()) {
            return Err(invalid());
        }
        self.state.audio.pos = self
            .state
            .audio
            .pos
            .checked_add(count)
            .ok_or_else(invalid)?;
        Ok(samples)
    }

    fn audio_batch_frames(&self) -> usize {
        // Overlapping upsample stages keep their existing per-frame path.
        if self
            .upsample
            .iter()
            .any(|stage| stage.conv.carry_frames() != 0)
        {
            1
        } else {
            // Preserve cancellation checkpoints during complete reference decode.
            16
        }
    }

    // A single decode batch can lend the complete PCM to its caller. Multiple
    // batches still need one contiguous result before the caller can deliver it.
    pub(crate) fn decode_stream_cancellable<'a>(
        &'a mut self,
        codes: &[[i32; 16]],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Cow<'a, [f32]>> {
        cancel()?;
        if codes.is_empty()
            || codes.len() > 1500
            || codes
                .iter()
                .flatten()
                .any(|&code| !(0..2048).contains(&code))
        {
            return Err(invalid());
        }
        let batch_frames = self.audio_batch_frames();
        if codes.len() <= batch_frames {
            return self
                .step_codec_batch(codes, true, cancel)
                .map(Cow::Borrowed);
        }
        let mut output = Vec::with_capacity(codes.len() * self.hop());
        for chunk in codes.chunks(batch_frames) {
            output.extend_from_slice(self.step_codec_batch(chunk, true, cancel)?);
        }
        Ok(Cow::Owned(output))
    }

    #[cfg(test)]
    pub(crate) fn prime_reference(&mut self, codes: &[[i32; 16]]) -> io::Result<()> {
        self.prime_reference_cancellable(codes, &mut || Ok(()))
    }

    pub(crate) fn prime_reference_cancellable(
        &mut self,
        codes: &[[i32; 16]],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<()> {
        cancel()?;
        if codes.is_empty()
            || codes.len() > (24_000 * 30) / TOKENIZER_HOP_24K
            || codes
                .iter()
                .flatten()
                .any(|&code| !(0..2048).contains(&code))
        {
            return Err(invalid());
        }
        if let Some((reference, state)) = &self.primed
            && reference == codes
        {
            self.state = state.clone();
            return Ok(());
        }
        self.reset();
        // Causal history of `upsample + dac` is strictly `< 8` DAC frames (`<= 12`
        // codec frames), so priming earlier frames only needs `quantizer + pre + transformer`
        // before running the final `<= 12` frames through the full audio graph.
        let audio_start = codes.len().saturating_sub(12);
        for chunk in codes[..audio_start].chunks(16) {
            self.step_codec_batch(chunk, false, cancel)?;
        }
        for chunk in codes[audio_start..].chunks(self.audio_batch_frames()) {
            self.step_codec_batch(chunk, true, cancel)?;
        }
        self.primed = Some((codes.to_vec(), self.state.clone()));
        Ok(())
    }

    pub(crate) fn encode_reference_cancellable(
        &mut self,
        samples: &[f32],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<[i32; 16]>> {
        if let Some(encoder) = &self.encoder {
            return encoder.encode_cancellable(samples, cancel);
        }
        if let Some(mapped) = &self.mapped_weights {
            let encoder = Encoder::load(mapped, self.threads)?;
            return encoder.encode_cancellable(samples, cancel);
        }
        let path = self.weights_path.as_deref().ok_or_else(invalid)?;
        let weights = Weights::open(path)?;
        let encoder = Encoder::load(&weights, self.threads)?;
        encoder.encode_cancellable(samples, cancel)
    }
}

pub(crate) struct Speaker {
    model: EcapaSpeakerEncoder,
    threads: usize,
}

fn tdnn<S: CodecSource + ?Sized>(
    weights: &S,
    name: &str,
    input: usize,
    output: usize,
    kernel: usize,
    dilation: usize,
) -> io::Result<TdnnConv1d> {
    Ok(TdnnConv1d {
        out_c: output,
        in_c: input,
        kernel,
        dilation,
        weight: convolution_weight(weights, &format!("{name}.weight"), [kernel, input, output])?,
        bias: weights.tensor_f32(&format!("{name}.bias"), &[output])?,
    })
}

fn load_speaker_block<S: CodecSource + ?Sized>(
    weights: &S,
    index: usize,
    dilation: usize,
) -> io::Result<SeRes2NetBlock> {
    let name = format!("spk_enc.blk.{}", index + 1);
    Ok(SeRes2NetBlock {
        tdnn1: tdnn(weights, &format!("{name}.tdnn1"), 512, 512, 1, 1)?,
        branches: (0..7)
            .map(|branch| {
                tdnn(
                    weights,
                    &format!("{name}.res2net.{branch}"),
                    64,
                    64,
                    3,
                    dilation,
                )
            })
            .collect::<io::Result<_>>()?,
        tdnn2: tdnn(weights, &format!("{name}.tdnn2"), 512, 512, 1, 1)?,
        se: SqueezeExcitation {
            conv1: tdnn(weights, &format!("{name}.se.conv1"), 512, 128, 1, 1)?,
            conv2: tdnn(weights, &format!("{name}.se.conv2"), 128, 512, 1, 1)?,
        },
        scale: 8,
    })
}

impl Speaker {
    pub(crate) fn load(weights: &Weights, threads: usize) -> io::Result<Self> {
        if weights.u32("qwen3-tts.spk_enc.embedding_length")? != 2048
            || weights.u32("qwen3-tts.spk_enc.sample_rate")? != SAMPLE_RATE
        {
            return Err(invalid());
        }
        let mel = MelSpectrogramExtractor::new(AudioMelConfig::default())?;
        let dilations = [2_usize, 3, 4];
        let load_rest = || {
            Ok::<_, io::Error>((
                tdnn(weights, "spk_enc.conv0", 128, 512, 5, 1)?,
                tdnn(weights, "spk_enc.mfa", 1536, 1536, 1, 1)?,
                AttentiveStatPool {
                    tdnn: tdnn(weights, "spk_enc.asp.tdnn", 4608, 128, 1, 1)?,
                    conv: tdnn(weights, "spk_enc.asp.conv", 128, 1536, 1, 1)?,
                },
                tdnn(weights, "spk_enc.fc", 3072, 2048, 1, 1)?,
            ))
        };
        let (blocks, (conv0, mfa, asp, fc)) = if weights.is_mapped() && threads > 1 {
            let (blocks_res, rest_res) = std::thread::scope(|scope| {
                let rest_job = scope.spawn(load_rest);
                let blocks_res = parallel_build(dilations.len(), threads, |idx| {
                    load_speaker_block(weights, idx, dilations[idx])
                });
                let rest_res = rest_job.join().unwrap_or_else(|_| Err(invalid()));
                (blocks_res, rest_res)
            });
            (blocks_res?, rest_res?)
        } else {
            let blocks = parallel_build(dilations.len(), 1, |idx| {
                load_speaker_block(weights, idx, dilations[idx])
            })?;
            (blocks, load_rest()?)
        };
        Ok(Self {
            model: EcapaSpeakerEncoder {
                mel,
                conv0,
                blocks: blocks.try_into().map_err(|_| invalid())?,
                mfa,
                asp,
                fc,
            },
            threads,
        })
    }

    pub(crate) fn extract_cancellable(
        &self,
        samples: &[f32],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<f32>> {
        cancel()?;
        if samples.is_empty()
            || samples.len() > 24_000 * 30
            || !samples.iter().all(|value| value.is_finite())
        {
            return Err(invalid());
        }
        let vector = self.model.extract_xvector_parallel(samples, self.threads)?;
        cancel()?;
        if vector.len() != 2048 || !vector.iter().all(|value| value.is_finite()) {
            return Err(invalid());
        }
        Ok(vector)
    }
}

#[cfg(test)]
#[path = "rust_codec/transaction_tests.rs"]
mod transaction_tests;

#[cfg(test)]
#[path = "rust_codec/independent_tests.rs"]
mod independent_tests;

#[cfg(test)]
#[path = "rust_codec/synthesis_tests.rs"]
mod synthesis_tests;

#[cfg(test)]
mod tests {
    use super::{KvState, append_attention, codebook_major_to_frames, gelu_erf, normalize};

    fn transformer_projection(
        input: usize,
        output: usize,
        salt: usize,
    ) -> std::io::Result<crate::engine::LinearProjection> {
        let mut values = Vec::with_capacity(input * output);
        for index in 0..input * output {
            let phase = u16::try_from((index * 7 + salt) % 29).map_err(std::io::Error::other)?;
            values.push(f32::from(phase).mul_add(0.001, -0.014));
        }
        crate::engine::LinearProjection::new(
            "codec-fixture.weight",
            input,
            output,
            crate::engine::WeightQuantization::F32(values),
            Some(vec![0.01; output]),
        )
    }

    fn transformer_fixture(decoder: bool) -> std::io::Result<super::Transformer> {
        let hidden = 64;
        let mut layers = Vec::new();
        for salt in 0..2 {
            layers.push(super::TransformerLayer {
                norm: vec![1.0; hidden],
                norm_bias: (!decoder).then(|| vec![0.01; hidden]),
                q: transformer_projection(hidden, hidden, salt)?,
                k: transformer_projection(hidden, hidden / 2, salt + 1)?,
                v: transformer_projection(hidden, hidden / 2, salt + 2)?,
                output: transformer_projection(hidden, hidden, salt + 3)?,
                attn_scale: vec![0.9; hidden],
                ffn_norm: vec![1.0; hidden],
                ffn_bias: (!decoder).then(|| vec![0.02; hidden]),
                gate: if decoder {
                    Some(transformer_projection(hidden, hidden * 2, salt + 4)?)
                } else {
                    None
                },
                up: transformer_projection(hidden, hidden * 2, salt + 5)?,
                down: transformer_projection(hidden * 2, hidden, salt + 6)?,
                ffn_scale: vec![0.8; hidden],
            });
        }
        Ok(super::Transformer {
            threads: 1,
            hidden,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            window: decoder.then_some(2),
            theta: 10_000.0,
            eps: 1e-5,
            input: Some(transformer_projection(hidden, hidden, 11)?),
            output: Some(transformer_projection(hidden, hidden, 12)?),
            final_norm: decoder.then(|| vec![1.0; hidden]),
            layers,
        })
    }

    #[test]
    fn codec_transformer_workers_preserve_streaming_outputs_and_complete_kv_state()
    -> std::io::Result<()> {
        for decoder in [false, true] {
            let mut graph = transformer_fixture(decoder)?;
            let mut sequential = super::TransformerState::default();
            let mut parallel = super::TransformerState::default();
            for step in 0_u16..5 {
                let input: Vec<_> = (0_u16..64)
                    .map(|index| f32::from(index + step).mul_add(0.01, -0.3))
                    .collect();
                graph.threads = 1;
                let expected = graph.step(&input, &mut sequential)?;
                graph.threads = 4;
                let actual = graph.step(&input, &mut parallel)?;
                assert_eq!(
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    actual
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(sequential.position, usize::from(step) + 1);
                assert_eq!(sequential.position, parallel.position);
                assert_eq!(sequential.layers.len(), parallel.layers.len());
                for (expected, actual) in sequential.layers.iter().zip(&parallel.layers) {
                    assert_eq!(
                        expected
                            .keys
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        actual
                            .keys
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(
                        expected
                            .values
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        actual
                            .values
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                    let retained = if decoder {
                        usize::from(step).min(1) + 1
                    } else {
                        usize::from(step) + 1
                    };
                    assert_eq!(actual.keys.len(), retained * 32);
                    assert_eq!(actual.values.len(), retained * 32);
                }
            }
        }
        Ok(())
    }

    struct ConvFixture(std::path::PathBuf);

    impl Drop for ConvFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn mono_convolution_fixture(shape: &[u64]) -> std::io::Result<ConvFixture> {
        use std::io::Write as _;
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend(2_u64.to_le_bytes());
        bytes.extend(0_u64.to_le_bytes());
        for (name, dimensions, offset) in [
            ("tok_dec.dec.6.conv.weight", shape, 0_u64),
            ("tok_dec.dec.6.conv.bias", &[1_u64][..], 7 * 96 * 4),
        ] {
            bytes.extend(
                u64::try_from(name.len())
                    .map_err(std::io::Error::other)?
                    .to_le_bytes(),
            );
            bytes.extend(name.bytes());
            bytes.extend(
                u32::try_from(dimensions.len())
                    .map_err(std::io::Error::other)?
                    .to_le_bytes(),
            );
            for dimension in dimensions {
                bytes.extend(dimension.to_le_bytes());
            }
            bytes.extend(0_u32.to_le_bytes()); // Independent ordinary F32 fixture.
            bytes.extend(offset.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        for value in 0_u16..7 * 96 {
            bytes.extend(f32::from(value).to_le_bytes());
        }
        bytes.extend(0.25_f32.to_le_bytes());
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(std::io::Error::other)?
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "Bonsai-MonoConv-{}-{nonce}.gguf",
            std::process::id()
        ));
        let fixture = ConvFixture(path);
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&fixture.0)?
            .write_all(&bytes)?;
        Ok(fixture)
    }

    #[test]
    fn pinned_mono_convolution_accepts_omitted_trailing_unit_axes_without_reshaping()
    -> std::io::Result<()> {
        use crate::{codec::PadMode, weights::Weights};
        for shape in [&[7, 96][..], &[7, 96, 1], &[7, 96, 1, 1]] {
            let fixture = mono_convolution_fixture(shape)?;
            let weights = Weights::open(&fixture.0)?;
            let layer = super::conv(
                &weights,
                "tok_dec.dec.6.conv",
                96,
                1,
                7,
                1,
                1,
                true,
                PadMode::Constant,
            )?;
            assert_eq!((layer.kernel, layer.in_c, layer.out_c), (7, 96, 1));
            assert!(layer.weight.is_empty());
            let okic = layer.weight_okic.as_deref().unwrap_or(&[]);
            assert_eq!(okic.len(), 7 * 96);
            for ic in 0..96 {
                for k in 0..7 {
                    assert_eq!(
                        okic[k * 96 + ic],
                        f32::from(u16::try_from(ic * 7 + k).unwrap_or(0))
                    );
                }
            }
            assert_eq!(layer.bias, Some(vec![0.25]));
        }
        for shape in [&[7, 1, 96][..], &[3, 224], &[7, 48, 2]] {
            let fixture = mono_convolution_fixture(shape)?;
            let weights = Weights::open(&fixture.0)?;
            assert!(
                super::conv(
                    &weights,
                    "tok_dec.dec.6.conv",
                    96,
                    1,
                    7,
                    1,
                    1,
                    true,
                    PadMode::Constant
                )
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn codec_attention_retains_only_the_causal_window_with_independent_heads() -> std::io::Result<()>
    {
        let mut state = KvState::default();
        let query = [0.0; 4];
        for (value, expected) in [(2.0_f32, 2.0_f32), (4.0, 3.0), (8.0, 6.0)] {
            let result = append_attention(
                &query,
                &[0.0; 4],
                &[value, value + 1.0, value * 10.0, value.mul_add(10.0, 1.0)],
                2,
                2,
                2,
                Some(2),
                &mut state,
            )?;
            assert_eq!(
                result,
                [
                    expected,
                    expected + 1.0,
                    expected * 10.0,
                    expected.mul_add(10.0, 1.0)
                ]
            );
        }
        // Physical eviction belongs to the complete transformer commit. The
        // last result already excludes the first frame before that commit.
        assert_eq!(state.keys.len(), 12);
        assert_eq!(state.values.len(), 12);
        Ok(())
    }

    #[test]
    fn codec_reference_code_layout_preserves_all_sixteen_books_and_final_frame()
    -> std::io::Result<()> {
        let input: Vec<_> = (0_i32..16)
            .flat_map(|book| [book * 10, book * 10 + 1, book * 10 + 2])
            .collect();
        let output = codebook_major_to_frames(&input, 3)?;
        assert_eq!(output.len(), 3);
        for (frame, row) in output.iter().enumerate() {
            for (book, &code) in row.iter().enumerate() {
                assert_eq!(usize::try_from(code).ok(), Some(book * 10 + frame));
            }
        }
        assert!(codebook_major_to_frames(&input[..47], 3).is_err());
        Ok(())
    }

    #[test]
    fn mimi_uses_layer_norm_bias_and_erf_gelu_instead_of_decoder_rms_norm() -> std::io::Result<()> {
        let result = normalize(&[1.0, 3.0], &[2.0, 3.0], Some(&[0.5, -0.5]), 1e-5)?;
        assert!((result[0] + 1.499_99).abs() < 1e-5);
        assert!((result[1] - 2.499_985).abs() < 1e-5);
        for (input, expected) in [
            (0.0, 0.0),
            (1.0, 0.841_344_7),
            (-1.0, -0.158_655_26),
            (2.0, 1.954_499_7),
        ] {
            assert!((gelu_erf(input) - expected).abs() < 3e-7);
        }
        Ok(())
    }

    #[test]
    fn codec_transformer_reused_rope_matches_per_layer_rope_bits() -> std::io::Result<()> {
        let mut scratch = super::CodecTransformerScratch::default();
        for (head_dim, num_heads, theta) in [(6_usize, 3_usize, 10_000.0_f32), (16, 4, 1_000_000.0)]
        {
            for pos in [0_usize, 1, 7, 15, 73] {
                scratch.prepare_rope_tables(head_dim, pos, theta)?;
                let original: Vec<f32> = (0..num_heads * head_dim)
                    .map(|i| (f32::from(u16::try_from(i % 23).unwrap_or(0)) - 11.0) * 0.0625)
                    .collect();
                let mut expected = original.clone();
                crate::engine::apply_rope_neox_in_place(
                    &mut expected,
                    num_heads,
                    head_dim,
                    pos,
                    theta,
                )?;
                let mut actual = original;
                crate::engine::apply_rope_neox_with_tables(
                    &mut actual,
                    num_heads,
                    head_dim,
                    &scratch.rope_cos,
                    &scratch.rope_sin,
                )?;
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "head_dim {head_dim} pos {pos}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tail_12_prime_and_batched_decode_match_full_decode_bits() -> std::io::Result<()> {
        use crate::codec::{
            CausalConv1d, CausalTransConv1d, CodecDecodeScratch, CodecStreamState, DacBlock,
            DacDecoder, DacResUnit, PadMode, RvqDecoder, RvqGroup, SnakeBeta,
        };
        let rvq_group = |num_codebooks: usize| RvqGroup {
            num_codebooks,
            codebook_size: 4,
            codebook_dim: 2,
            hidden_dim: 2,
            codebooks: (0..num_codebooks)
                .map(|b| {
                    vec![
                        0.1 + f32::from(u8::try_from(b).unwrap_or(0)) * 0.01,
                        -0.2,
                        0.3,
                        0.4,
                        -0.15,
                        0.25,
                        0.05,
                        -0.35,
                    ]
                })
                .collect(),
            out_proj_w: vec![1.0, 0.0, 0.0, 1.0],
        };
        let conv = |dilation: usize, gain: f32| CausalConv1d {
            out_c: 2,
            in_c: 2,
            kernel: 3,
            dilation,
            stride: 1,
            pad_mode: PadMode::Constant,
            weight: vec![gain * 0.25; 2 * 2 * 3],
            weight_okic: None,
            bias: Some(vec![0.01, -0.02]),
        };
        let res = |dilation: usize| -> std::io::Result<DacResUnit> {
            Ok(DacResUnit {
                act1: SnakeBeta::from_log_params(&[0.1, -0.2], &[0.0, 0.2])?,
                conv1: conv(dilation, 0.5),
                act2: SnakeBeta::from_log_params(&[0.2, 0.1], &[-0.1, 0.1])?,
                conv2: CausalConv1d {
                    out_c: 2,
                    in_c: 2,
                    kernel: 1,
                    dilation: 1,
                    stride: 1,
                    pad_mode: PadMode::Constant,
                    weight: vec![0.4, -0.1, 0.1, 0.4],
                    weight_okic: None,
                    bias: None,
                },
            })
        };
        let dac_blocks = [8, 5, 4, 3]
            .into_iter()
            .map(|stride| -> std::io::Result<DacBlock> {
                Ok(DacBlock {
                    snake1: SnakeBeta::from_log_params(&[0.0, 0.1], &[0.0, 0.0])?,
                    trans_conv: CausalTransConv1d::from_ic_oc_k(
                        2,
                        2,
                        2 * stride,
                        stride,
                        &vec![0.05; 2 * 2 * 2 * stride],
                        Some(vec![0.0, 0.01]),
                    )?,
                    res_units: [res(1)?, res(3)?, res(9)?],
                })
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        let make_codec = |overlap: bool| -> std::io::Result<super::Codec> {
            let upsamples = (0..2)
                .map(|index| -> std::io::Result<super::Upsample> {
                    let kernel = if overlap && index == 0 { 4 } else { 2 };
                    Ok(super::Upsample {
                        conv: CausalTransConv1d::from_ic_oc_k(
                            2,
                            2,
                            kernel,
                            2,
                            &[0.125; 2 * 2 * 4][..2 * 2 * kernel],
                            Some(vec![0.0, -0.01]),
                        )?,
                        block: crate::codec::ConvNeXtBlock {
                            channels: 2,
                            kernel: 3,
                            dw_weight: vec![0.05; 2 * 3],
                            dw_weight_kc: None,
                            dw_bias: vec![0.0; 2],
                            norm_w: vec![1.0; 2],
                            norm_b: vec![0.0; 2],
                            pwconv1_w: vec![0.02; 8 * 2],
                            pwconv1_w_packed: None,
                            pwconv1_b: vec![0.0; 8],
                            pwconv2_w: vec![0.02; 2 * 8],
                            pwconv2_w_packed: None,
                            pwconv2_b: vec![0.0; 2],
                            gamma: vec![0.1; 2],
                        },
                    })
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            Ok(super::Codec {
                threads: 2,
                weights_path: None,
                mapped_weights: None,
                quantizer: RvqDecoder {
                    semantic: rvq_group(1),
                    acoustic: rvq_group(15),
                },
                pre: conv(1, 0.5),
                transformer: super::Transformer {
                    threads: 2,
                    hidden: 2,
                    heads: 1,
                    kv_heads: 1,
                    head_dim: 2,
                    window: Some(12),
                    theta: 10_000.0,
                    eps: 1e-5,
                    input: None,
                    output: None,
                    final_norm: None,
                    layers: vec![super::TransformerLayer {
                        norm: vec![1.0; 2],
                        norm_bias: None,
                        q: crate::engine::LinearProjection::new(
                            "q",
                            2,
                            2,
                            crate::engine::WeightQuantization::F32(vec![0.2, 0.1, -0.1, 0.2]),
                            None,
                        )?,
                        k: crate::engine::LinearProjection::new(
                            "k",
                            2,
                            2,
                            crate::engine::WeightQuantization::F32(vec![0.1, -0.2, 0.2, 0.1]),
                            None,
                        )?,
                        v: crate::engine::LinearProjection::new(
                            "v",
                            2,
                            2,
                            crate::engine::WeightQuantization::F32(vec![0.3, 0.0, 0.0, 0.3]),
                            None,
                        )?,
                        output: crate::engine::LinearProjection::new(
                            "o",
                            2,
                            2,
                            crate::engine::WeightQuantization::F32(vec![0.25, 0.0, 0.0, 0.25]),
                            None,
                        )?,
                        attn_scale: vec![1.0; 2],
                        ffn_norm: vec![1.0; 2],
                        ffn_bias: None,
                        gate: Some(crate::engine::LinearProjection::new(
                            "g",
                            2,
                            2,
                            crate::engine::WeightQuantization::F32(vec![0.2, 0.0, 0.0, 0.2]),
                            None,
                        )?),
                        up: crate::engine::LinearProjection::new(
                            "u",
                            2,
                            2,
                            crate::engine::WeightQuantization::F32(vec![0.1, 0.1, -0.1, 0.1]),
                            None,
                        )?,
                        down: crate::engine::LinearProjection::new(
                            "d",
                            2,
                            2,
                            crate::engine::WeightQuantization::F32(vec![0.2, 0.0, 0.0, 0.2]),
                            None,
                        )?,
                        ffn_scale: vec![1.0; 2],
                    }],
                },
                upsample: upsamples,
                dac: DacDecoder {
                    conv_pre: conv(1, 0.4),
                    blocks: dac_blocks.clone(),
                    snake_post: SnakeBeta::from_log_params(&[0.0, 0.0], &[0.0, 0.0])?,
                    conv_post: CausalConv1d {
                        out_c: 1,
                        in_c: 2,
                        kernel: 3,
                        dilation: 1,
                        stride: 1,
                        pad_mode: PadMode::Constant,
                        weight: vec![0.1; 6],
                        weight_okic: None,
                        bias: None,
                    },
                },
                encoder: None,
                state: super::DecodeState {
                    audio: CodecStreamState {
                        pos: 0,
                        pre_conv: vec![0.0; 4],
                        upsample_dw: vec![vec![0.0; 4], vec![0.0; 4]],
                        dac_pre: vec![0.0; 4],
                        dac_carry: [8, 5, 4, 3].into_iter().map(|s| vec![0.0; s * 2]).collect(),
                        dac_ru: (0..4)
                            .map(|_| [vec![0.0; 4], vec![0.0; 12], vec![0.0; 36]])
                            .collect(),
                        dac_post: vec![0.0; 4],
                        ..CodecStreamState::default()
                    },
                    transformer: super::TransformerState::default(),
                },
                primed: None,
                transformer_scratch: super::CodecTransformerScratch::default(),
                flat_codes: Vec::new(),
                decode_scratch: CodecDecodeScratch::default(),
            })
        };

        let codes: Vec<[i32; 16]> = (0..20_usize)
            .map(|t| std::array::from_fn(|b| i32::try_from((t + b) % 4).unwrap_or(0)))
            .collect();
        let mut full = make_codec(false)?;
        let mut batched = make_codec(false)?;
        let mut primed = make_codec(false)?;
        let (per_frame, dyadic) = std::thread::scope(|scope| -> std::io::Result<_> {
            let full_h = scope.spawn(|| -> std::io::Result<Vec<f32>> {
                let mut out = Vec::new();
                for row in &codes {
                    let pcm =
                        full.decode_stream_cancellable(std::slice::from_ref(row), &mut || Ok(()))?;
                    assert!(matches!(pcm, super::Cow::Borrowed(_)));
                    out.extend_from_slice(&pcm);
                }
                Ok(out)
            });
            let batched_h = scope.spawn(|| -> std::io::Result<Vec<f32>> {
                let mut out = Vec::new();
                for (start, len) in [(0, 1), (1, 2), (3, 4), (7, 8), (15, 5)] {
                    let pcm = batched
                        .decode_stream_cancellable(&codes[start..start + len], &mut || Ok(()))?;
                    assert!(matches!(pcm, super::Cow::Borrowed(_)));
                    out.extend_from_slice(&pcm);
                }
                Ok(out)
            });
            let primed_h = scope.spawn(|| primed.prime_reference(&codes));
            let per_frame = full_h
                .join()
                .map_err(|_| std::io::Error::other("full codec worker panicked"))??;
            let dyadic = batched_h
                .join()
                .map_err(|_| std::io::Error::other("batched codec worker panicked"))??;
            primed_h
                .join()
                .map_err(|_| std::io::Error::other("primed codec worker panicked"))??;
            Ok((per_frame, dyadic))
        })?;
        assert_eq!(
            dyadic.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            per_frame.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let complete = make_codec(false)?.decode_cancellable(&codes, &mut || Ok(()))?;
        assert!(
            complete
                .iter()
                .map(|v| v.to_bits())
                .eq(per_frame.iter().map(|v| v.to_bits()))
        );

        let mut overlap = make_codec(true)?;
        let mut overlap_per_frame = make_codec(true)?;
        let mut checks = 0;
        let first = overlap_per_frame
            .decode_stream_cancellable(&codes[..1], &mut || {
                checks += 1;
                Ok(())
            })?
            .into_owned();
        let first_frame_checks = checks;
        let second = overlap_per_frame.decode_stream_cancellable(&codes[1..2], &mut || Ok(()))?;
        let pcm = overlap.decode_stream_cancellable(&codes[..2], &mut || Ok(()))?;
        assert!(matches!(pcm, super::Cow::Owned(_)));
        assert!(
            pcm.iter()
                .map(|v| v.to_bits())
                .eq(first.iter().chain(second.iter()).map(|v| v.to_bits()))
        );

        overlap.reset();
        checks = 0;
        let error = overlap
            .decode_stream_cancellable(&codes[..2], &mut || {
                checks += 1;
                if checks > first_frame_checks {
                    Err(std::io::Error::from(std::io::ErrorKind::Interrupted))
                } else {
                    Ok(())
                }
            })
            .err()
            .ok_or_else(|| std::io::Error::other("overlap decode should cancel"))?;
        assert_eq!(error.kind(), std::io::ErrorKind::Interrupted);
        assert_eq!(overlap.state.audio.pos, 1);

        assert_eq!(primed.state.audio.pos, full.state.audio.pos);
        assert_eq!(primed.state.audio.pre_conv, full.state.audio.pre_conv);
        assert_eq!(primed.state.audio.upsample_dw, full.state.audio.upsample_dw);
        assert_eq!(primed.state.audio.dac_pre, full.state.audio.dac_pre);
        assert_eq!(primed.state.audio.dac_carry, full.state.audio.dac_carry);
        assert_eq!(primed.state.audio.dac_ru, full.state.audio.dac_ru);
        assert_eq!(primed.state.audio.dac_post, full.state.audio.dac_post);
        assert_eq!(
            primed.state.transformer.position,
            full.state.transformer.position
        );
        for (a, b) in primed
            .state
            .transformer
            .layers
            .iter()
            .zip(&full.state.transformer.layers)
        {
            assert_eq!(a.keys, b.keys);
            assert_eq!(a.values, b.values);
        }
        Ok(())
    }

    fn repack_test_layer(
        layer: &mut super::TransformerLayer,
        mut repack: impl FnMut(&mut super::LinearProjection),
    ) {
        for projection in [
            &mut layer.q,
            &mut layer.k,
            &mut layer.v,
            &mut layer.output,
            &mut layer.up,
            &mut layer.down,
        ] {
            repack(projection);
        }
        if let Some(gate) = &mut layer.gate {
            repack(gate);
        }
    }

    #[test]
    fn mimi_transformer_repacks_aligned_q4_k_projections_with_parity() -> std::io::Result<()> {
        let make_q4_proj = |name: &str, in_dim: usize, out_dim: usize, seed: usize| {
            let blocks_per_row = in_dim / 256;
            let mut bytes = Vec::with_capacity(out_dim * blocks_per_row * 144);
            for row in 0..out_dim {
                for blk in 0..blocks_per_row {
                    let d =
                        0.01_f32 * f32::from(u8::try_from((seed + row + blk) % 7 + 1).unwrap_or(1));
                    let dmin = 0.002_f32
                        * f32::from(u8::try_from((seed + row * 3 + blk) % 5 + 1).unwrap_or(1));
                    bytes.extend_from_slice(&bonsai_ternary::float_to_half(d).to_le_bytes());
                    bytes.extend_from_slice(&bonsai_ternary::float_to_half(dmin).to_le_bytes());
                    for i in 0..12 {
                        bytes.push(
                            u8::try_from((seed * 13 + row * 7 + blk * 11 + i * 17) % 251)
                                .unwrap_or(0),
                        );
                    }
                    for i in 0..128 {
                        bytes.push(
                            u8::try_from((seed * 31 + row * 19 + blk * 23 + i * 37) % 256)
                                .unwrap_or(0),
                        );
                    }
                }
            }
            crate::engine::LinearProjection::new(
                name,
                in_dim,
                out_dim,
                crate::engine::WeightQuantization::Packed {
                    ggml_type: 12,
                    bytes,
                },
                None,
            )
        };

        let hidden = 256_usize;
        let raw_layer = super::TransformerLayer {
            norm: vec![1.0; hidden],
            norm_bias: Some(vec![0.01; hidden]),
            q: make_q4_proj("tok_enc.blk.0.attn_q.weight", hidden, hidden, 1)?,
            k: make_q4_proj("tok_enc.blk.0.attn_k.weight", hidden, hidden, 2)?,
            v: make_q4_proj("tok_enc.blk.0.attn_v.weight", hidden, hidden, 3)?,
            output: make_q4_proj("tok_enc.blk.0.attn_output.weight", hidden, hidden, 4)?,
            attn_scale: vec![0.9; hidden],
            ffn_norm: vec![1.0; hidden],
            ffn_bias: Some(vec![0.02; hidden]),
            gate: Some(make_q4_proj(
                "tok_enc.blk.0.ffn_gate.weight",
                hidden,
                hidden,
                5,
            )?),
            up: make_q4_proj("tok_enc.blk.0.ffn_up.weight", hidden, hidden, 6)?,
            down: make_q4_proj("tok_enc.blk.0.ffn_down.weight", hidden, hidden, 7)?,
            ffn_scale: vec![0.8; hidden],
        };
        let mut repacked_layer = super::TransformerLayer {
            norm: raw_layer.norm.clone(),
            norm_bias: raw_layer.norm_bias.clone(),
            q: raw_layer.q.clone(),
            k: raw_layer.k.clone(),
            v: raw_layer.v.clone(),
            output: raw_layer.output.clone(),
            attn_scale: raw_layer.attn_scale.clone(),
            ffn_norm: raw_layer.ffn_norm.clone(),
            ffn_bias: raw_layer.ffn_bias.clone(),
            gate: raw_layer.gate.clone(),
            up: raw_layer.up.clone(),
            down: raw_layer.down.clone(),
            ffn_scale: raw_layer.ffn_scale.clone(),
        };
        repack_test_layer(
            &mut repacked_layer,
            super::LinearProjection::repack_q4_k_if_aligned,
        );
        if bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect().dotprod {
            for proj in [
                &repacked_layer.q,
                &repacked_layer.k,
                &repacked_layer.v,
                &repacked_layer.output,
                &repacked_layer.up,
                &repacked_layer.down,
            ] {
                assert!(matches!(
                    proj.weight,
                    crate::engine::WeightQuantization::RepackedQ4K8 { .. }
                ));
            }
            assert!(matches!(
                repacked_layer.gate.as_ref().map(|g| &g.weight),
                Some(crate::engine::WeightQuantization::RepackedQ4K8 { .. })
            ));
        }

        let make_tfm = |layer| super::Transformer {
            threads: 2,
            hidden,
            heads: 4,
            kv_heads: 4,
            head_dim: 64,
            window: Some(8),
            theta: 10_000.0,
            eps: 1e-5,
            input: None,
            output: None,
            final_norm: None,
            layers: vec![layer],
        };
        let raw_tfm = make_tfm(raw_layer);
        let repacked_tfm = make_tfm(repacked_layer);
        let mut raw_state = super::TransformerState::default();
        let mut repacked_state = super::TransformerState::default();
        let input: Vec<f32> = (0..hidden)
            .map(|i| f32::from(i16::try_from((i * 13) % 31).unwrap_or(0) - 15) * 0.05)
            .collect();
        let raw_out = raw_tfm.step(&input, &mut raw_state)?;
        let repacked_out = repacked_tfm.step(&input, &mut repacked_state)?;
        for (a, b) in repacked_out.iter().zip(&raw_out) {
            assert!((a - b).abs() <= 1e-6, "repacked={a} raw={b}");
        }
        Ok(())
    }

    #[test]
    fn mimi_transformer_repacks_aligned_q6_k_projections_with_parity() -> std::io::Result<()> {
        let make_q6_proj = |name: &str, in_dim: usize, out_dim: usize, seed: usize| {
            let blocks_per_row = in_dim / 256;
            let mut bytes = Vec::with_capacity(out_dim * blocks_per_row * 210);
            for row in 0..out_dim {
                for blk in 0..blocks_per_row {
                    for i in 0..128 {
                        bytes.push(
                            u8::try_from((seed * 29 + row * 13 + blk * 17 + i * 23) % 256)
                                .unwrap_or(0),
                        );
                    }
                    for i in 0..64 {
                        bytes.push(
                            u8::try_from((seed * 19 + row * 7 + blk * 11 + i * 31) % 256)
                                .unwrap_or(0),
                        );
                    }
                    for i in 0..16 {
                        let s = i8::try_from(
                            i16::try_from((seed * 11 + row * 5 + blk * 3 + i * 19) % 127)
                                .unwrap_or(0)
                                - 63,
                        )
                        .unwrap_or(0);
                        bytes.push(s.cast_unsigned());
                    }
                    let d =
                        0.01_f32 * f32::from(u8::try_from((seed + row + blk) % 7 + 1).unwrap_or(1));
                    bytes.extend_from_slice(&bonsai_ternary::float_to_half(d).to_le_bytes());
                }
            }
            crate::engine::LinearProjection::new(
                name,
                in_dim,
                out_dim,
                crate::engine::WeightQuantization::Packed {
                    ggml_type: 14,
                    bytes,
                },
                None,
            )
        };

        let hidden = 256_usize;
        let raw_layer = super::TransformerLayer {
            norm: vec![1.0; hidden],
            norm_bias: Some(vec![0.01; hidden]),
            q: make_q6_proj("tok_enc.blk.0.attn_q.weight", hidden, hidden, 1)?,
            k: make_q6_proj("tok_enc.blk.0.attn_k.weight", hidden, hidden, 2)?,
            v: make_q6_proj("tok_enc.blk.0.attn_v.weight", hidden, hidden, 3)?,
            output: make_q6_proj("tok_enc.blk.0.attn_output.weight", hidden, hidden, 4)?,
            attn_scale: vec![0.9; hidden],
            ffn_norm: vec![1.0; hidden],
            ffn_bias: Some(vec![0.02; hidden]),
            gate: Some(make_q6_proj(
                "tok_enc.blk.0.ffn_gate.weight",
                hidden,
                hidden,
                5,
            )?),
            up: make_q6_proj("tok_enc.blk.0.ffn_up.weight", hidden, hidden, 6)?,
            down: make_q6_proj("tok_enc.blk.0.ffn_down.weight", hidden, hidden, 7)?,
            ffn_scale: vec![0.8; hidden],
        };
        let mut repacked_layer = super::TransformerLayer {
            norm: raw_layer.norm.clone(),
            norm_bias: raw_layer.norm_bias.clone(),
            q: raw_layer.q.clone(),
            k: raw_layer.k.clone(),
            v: raw_layer.v.clone(),
            output: raw_layer.output.clone(),
            attn_scale: raw_layer.attn_scale.clone(),
            ffn_norm: raw_layer.ffn_norm.clone(),
            ffn_bias: raw_layer.ffn_bias.clone(),
            gate: raw_layer.gate.clone(),
            up: raw_layer.up.clone(),
            down: raw_layer.down.clone(),
            ffn_scale: raw_layer.ffn_scale.clone(),
        };
        repack_test_layer(
            &mut repacked_layer,
            super::LinearProjection::repack_q6_k_if_aligned,
        );
        if bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect().dotprod {
            for proj in [
                &repacked_layer.q,
                &repacked_layer.k,
                &repacked_layer.v,
                &repacked_layer.output,
                &repacked_layer.up,
                &repacked_layer.down,
            ] {
                assert!(matches!(
                    proj.weight,
                    crate::engine::WeightQuantization::RepackedQ6K8 { .. }
                ));
            }
            assert!(matches!(
                repacked_layer.gate.as_ref().map(|g| &g.weight),
                Some(crate::engine::WeightQuantization::RepackedQ6K8 { .. })
            ));
        }

        let make_tfm = |layer| super::Transformer {
            threads: 2,
            hidden,
            heads: 4,
            kv_heads: 4,
            head_dim: 64,
            window: Some(8),
            theta: 10_000.0,
            eps: 1e-5,
            input: None,
            output: None,
            final_norm: None,
            layers: vec![layer],
        };
        let raw_tfm = make_tfm(raw_layer);
        let repacked_tfm = make_tfm(repacked_layer);
        let mut raw_state = super::TransformerState::default();
        let mut repacked_state = super::TransformerState::default();
        let input: Vec<f32> = (0..hidden)
            .map(|i| f32::from(i16::try_from((i * 13) % 31).unwrap_or(0) - 15) * 0.05)
            .collect();
        let raw_out = raw_tfm.step(&input, &mut raw_state)?;
        let repacked_out = repacked_tfm.step(&input, &mut repacked_state)?;
        assert_eq!(
            repacked_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            raw_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn simd_mimi_append_attention_matches_scalar_and_parallel_bits() -> std::io::Result<()> {
        let scalar_ref = |query: &[f32],
                          keys: &[f32],
                          values: &[f32],
                          heads: usize,
                          kv_heads: usize,
                          width: usize,
                          window: Option<usize>|
         -> Vec<f32> {
            let stride = kv_heads * width;
            let total = keys.len() / stride;
            let frames = window.map_or(total, |w| total.min(w));
            let first = total - frames;
            let scale = 1.0_f32 / crate::numerics::usize_to_f32(width).sqrt();
            let gqa = heads / kv_heads;
            let mut out = vec![0.0_f32; heads * width];
            for head in 0..heads {
                let kvh = head / gqa;
                let q = &query[head * width..(head + 1) * width];
                let mut scores = Vec::with_capacity(frames);
                let mut max_s = f32::NEG_INFINITY;
                for frame in 0..frames {
                    let off = (first + frame) * stride + kvh * width;
                    let s = q
                        .iter()
                        .zip(&keys[off..off + width])
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut sum = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for (frame, &sc) in scores.iter().enumerate() {
                    let off = (first + frame) * stride + kvh * width;
                    for (dst, &val) in out[head * width..(head + 1) * width]
                        .iter_mut()
                        .zip(&values[off..off + width])
                    {
                        *dst = (sc / sum).mul_add(val, *dst);
                    }
                }
            }
            out
        };

        for (heads, kv_heads, width, window) in [
            (4_usize, 2_usize, 65_usize, Some(7_usize)),
            (8, 8, 16, None),
            (10, 1, 17, Some(5)),
        ] {
            let stride = kv_heads * width;
            let mut seq_state = KvState::default();
            let mut par_state = KvState::default();
            let mut scores = Vec::new();
            let mut seq_out = Vec::new();
            let mut par_out = Vec::new();

            for step in 0..11_usize {
                let q: Vec<f32> = (0..heads * width)
                    .map(|i| {
                        f32::from(i16::try_from((i * 11 + step * 7) % 31).unwrap_or(0) - 15) * 0.05
                    })
                    .collect();
                let k: Vec<f32> = (0..stride)
                    .map(|i| {
                        f32::from(i16::try_from((i * 13 + step * 5) % 29).unwrap_or(0) - 14) * 0.04
                    })
                    .collect();
                let v: Vec<f32> = (0..stride)
                    .map(|i| {
                        f32::from(i16::try_from((i * 17 + step * 3) % 23).unwrap_or(0) - 11) * 0.03
                    })
                    .collect();

                super::append_attention_into(
                    &q,
                    &k,
                    &v,
                    heads,
                    kv_heads,
                    width,
                    window,
                    1,
                    &mut seq_state,
                    &mut scores,
                    &mut seq_out,
                )?;
                super::append_attention_into(
                    &q,
                    &k,
                    &v,
                    heads,
                    kv_heads,
                    width,
                    window,
                    4,
                    &mut par_state,
                    &mut scores,
                    &mut par_out,
                )?;

                assert_eq!(
                    par_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    seq_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "parallel vs serial mismatch heads={heads} kv_heads={kv_heads} width={width} step={step}"
                );
                assert_eq!(seq_state.keys, par_state.keys);
                assert_eq!(seq_state.values, par_state.values);

                let expected = scalar_ref(
                    &q,
                    &seq_state.keys,
                    &seq_state.values,
                    heads,
                    kv_heads,
                    width,
                    window,
                );
                for (a, b) in seq_out.iter().zip(&expected) {
                    assert!((a - b).abs() <= 2e-6, "got={a} want={b}");
                }
            }
        }

        // Verify dot-product overflow to +inf rejects cleanly.
        let mut overflow_state = KvState::default();
        let mut scores = Vec::new();
        let mut out = Vec::new();
        assert!(
            super::append_attention_into(
                &[f32::MAX; 4],
                &[1e10; 4],
                &[1.0; 4],
                2,
                2,
                2,
                None,
                2,
                &mut overflow_state,
                &mut scores,
                &mut out,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn seanet_elu_in_convolution_storage_matches_separate_activation() -> std::io::Result<()> {
        use crate::codec::{CausalConv1d, PadMode};

        let frames = 1025;
        let residual: Vec<f32> = (0..frames * 5)
            .map(|i| f32::from(i16::try_from(i % 17).unwrap_or(0) - 8) * 0.125)
            .collect();
        for (kernel, stride, padding) in [
            (3, 1, PadMode::Constant),
            (4, 2, PadMode::Replicate),
            (1, 1, PadMode::Constant),
        ] {
            let conv = CausalConv1d::from_oc_ic_k(
                3,
                5,
                kernel,
                1,
                stride,
                padding,
                vec![0.125; 15 * kernel],
                None,
            )?;
            for threads in [1, 4] {
                let mut activated = residual.clone();
                super::elu_in_place_parallel(&mut activated, threads);
                let (expected, count) = conv.forward_parallel(&activated, frames, threads)?;
                let (actual, got) = conv.forward_parallel_with_activation(
                    &residual,
                    frames,
                    threads,
                    Some(super::elu_in_place_parallel),
                )?;
                assert_eq!(got, count);
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::as_conversions,
        reason = "Round the independent f64 ELU oracle to the f32 output type before comparing bits."
    )]
    fn seanet_simd_elu_matches_f64_expm1_within_two_ulp() {
        let mut samples = vec![0.0_f32, -0.0, f32::INFINITY, f32::NAN];
        let saturation = -25.0 * std::f32::consts::LN_2;
        samples.extend([
            f32::NEG_INFINITY,
            f32::MIN,
            (-18.0_f32).next_up(),
            saturation.next_down(),
            saturation,
            saturation.next_up(),
            (-0.125_f32).next_down(),
            -0.125,
            (-0.125_f32).next_up(),
            -1e-7,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
        ]);
        samples.extend((1..=8192_u16).map(|i| -18.0 * f32::from(i) / 8192.0));
        for i in 0..26_u16 {
            let boundary = -(f32::from(i) + 0.5) * std::f32::consts::LN_2;
            samples.extend([boundary.next_down(), boundary, boundary.next_up(), 2.0]);
        }
        samples.push(-0.1251);

        let mut serial = samples.clone();
        let mut parallel = samples.clone();
        super::elu_in_place_parallel(&mut serial, 1);
        super::elu_in_place_parallel(&mut parallel, 4);
        for (&x, (&got, &worker)) in samples.iter().zip(serial.iter().zip(&parallel)) {
            assert_eq!(got.to_bits(), worker.to_bits(), "ELU x={x}");
            if x < 0.0 {
                let want = f64::from(x).exp_m1() as f32;
                assert!(got.is_sign_negative(), "ELU x={x} got={got}");
                let ulp = got.to_bits().abs_diff(want.to_bits());
                assert!(ulp <= 2, "ELU x={x} got={got} want={want} ulp={ulp}");
            } else {
                assert_eq!(got.to_bits(), x.to_bits(), "ELU x={x}");
            }
        }
    }

    #[test]
    fn simd_mimi_normalize_gelu_and_scaled_residual_match_scalar_and_overflow_controls()
    -> std::io::Result<()> {
        for len in [1_usize, 3, 4, 7, 64, 513] {
            let input: Vec<f32> = (0..len)
                .map(|i| f32::from(i16::try_from((i * 13 + 5) % 41).unwrap_or(0) - 20) * 0.075)
                .collect();
            let weight: Vec<f32> = (0..len)
                .map(|i| 0.5 + f32::from(u8::try_from(i % 11).unwrap_or(0)) * 0.1)
                .collect();
            let bias: Vec<f32> = (0..len)
                .map(|i| f32::from(i16::try_from((i * 7) % 19).unwrap_or(0) - 9) * 0.05)
                .collect();

            // LayerNorm with bias vs scalar f64 reference
            let got_ln = normalize(&input, &weight, Some(&bias), 1e-5)?;
            let count = f64::from(u16::try_from(len).map_err(std::io::Error::other)?);
            let mean = input.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
            let var = input
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / count;
            let inv = 1.0_f64 / (var + 1e-5_f64).sqrt();
            for (idx, ((&g, &w), &b)) in got_ln.iter().zip(&weight).zip(&bias).enumerate() {
                let want = ((f64::from(input[idx]) - mean) * inv) * f64::from(w) + f64::from(b);
                assert!(
                    (f64::from(g) - want).abs() <= 2e-6,
                    "ln len={len} idx={idx} got={g} want={want}"
                );
            }

            // RMSNorm without bias vs scalar f64 reference
            let got_rms = normalize(&input, &weight, None, 1e-5)?;
            let mean_sq = input.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / count;
            let inv_rms = 1.0_f64 / (mean_sq + 1e-5_f64).sqrt();
            for (idx, (&g, &w)) in got_rms.iter().zip(&weight).enumerate() {
                let want = (f64::from(input[idx]) * inv_rms) * f64::from(w);
                assert!(
                    (f64::from(g) - want).abs() <= 2e-6,
                    "rms len={len} idx={idx} got={g} want={want}"
                );
            }
        }

        // Finite reduction overflow / NaN rejection controls for both LayerNorm and RMSNorm
        for input in [
            [f32::MAX; 8],
            [
                f32::MAX,
                -f32::MAX,
                f32::MAX,
                -f32::MAX,
                f32::MAX,
                -f32::MAX,
                f32::MAX,
                -f32::MAX,
            ],
        ] {
            assert!(normalize(&input, &[1.0; 8], Some(&[0.0; 8]), 1.0).is_err());
            assert!(normalize(&input, &[1.0; 8], None, 1.0).is_err());
        }
        assert!(normalize(&[f32::NAN, 0.0, 1.0, 2.0], &[1.0; 4], None, 1e-5).is_err());
        assert!(normalize(&[1.0; 4], &[1.0; 4], None, 0.0).is_err());

        // GELU erf SIMD vs scalar gelu_erf across 4096 samples + edges
        let mut samples = vec![
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            2.0,
            -2.0,
            10.0,
            -10.0,
            20.0,
            -20.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for i in 0..4096_usize {
            let v = -20.0_f32 + 40.0_f32 * (f32::from(u16::try_from(i).unwrap_or(0)) / 4095.0_f32);
            samples.push(v);
        }
        let expected_gelu: Vec<f32> = samples.iter().copied().map(gelu_erf).collect();
        let mut actual_gelu = samples;
        super::gelu_erf_in_place(&mut actual_gelu);
        for (idx, (&got, &want)) in actual_gelu.iter().zip(&expected_gelu).enumerate() {
            if want.is_nan() {
                assert!(got.is_nan(), "gelu idx={idx} got={got}");
            } else if want.is_infinite() {
                assert_eq!(got.to_bits(), want.to_bits(), "gelu idx={idx}");
            } else {
                assert!(
                    (got - want).abs() <= 5e-7,
                    "gelu idx={idx} got={got} want={want}"
                );
            }
        }

        // Scaled residual add parity across tail lengths
        for len in [0_usize, 1, 3, 4, 13, 67] {
            let init: Vec<f32> = (0..len)
                .map(|i| f32::from(u8::try_from(i).unwrap_or(0)) * 0.25)
                .collect();
            let val: Vec<f32> = (0..len)
                .map(|i| {
                    f32::from(i8::try_from(i32::try_from(i % 19).unwrap_or(0) - 9).unwrap_or(0))
                        * 0.1
                })
                .collect();
            let scale: Vec<f32> = (0..len)
                .map(|i| {
                    f32::from(
                        i8::try_from(i32::try_from((i * 3) % 17).unwrap_or(0) - 8).unwrap_or(0),
                    ) * 0.2
                })
                .collect();
            let mut got = init.clone();
            super::scaled_residual_add(&mut got, &val, &scale);
            for (idx, ((&g, &a), (&v, &s))) in got
                .iter()
                .zip(&init)
                .zip(val.iter().zip(&scale))
                .enumerate()
            {
                let want = v.mul_add(s, a);
                assert!(
                    (g - want).abs() <= 1e-6,
                    "res len={len} idx={idx} got={g} want={want}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mimi_transformer_batch_and_ring_buffer_match_sequential_bit_exact() -> std::io::Result<()> {
        for decoder in [false, true] {
            let mut graph = transformer_fixture(decoder)?;
            graph.threads = 4;
            let total_steps = 9_usize;
            let mut inputs = Vec::with_capacity(total_steps * 64);
            let mut seq_state = super::TransformerState::default();
            let mut seq_out = Vec::with_capacity(total_steps * 64);
            for step in 0..total_steps {
                let row: Vec<f32> = (0_u16..64)
                    .map(|idx| {
                        f32::from(idx + u16::try_from(step).unwrap_or(0)).mul_add(0.01, -0.3)
                    })
                    .collect();
                inputs.extend_from_slice(&row);
                seq_out.extend_from_slice(&graph.step(&row, &mut seq_state)?);
            }

            // Exercise two batch sizes (1 warmup + 3 crossing window + 5 exceeding window).
            let mut batch_state = super::TransformerState::default();
            let mut batch_scratch = super::CodecTransformerScratch::default();
            let mut batch_out = Vec::new();
            let mut actual_all = Vec::with_capacity(total_steps * 64);
            for (start, count) in [(0_usize, 1_usize), (1, 3), (4, 5)] {
                let slice = &inputs[start * 64..(start + count) * 64];
                graph.forward_batch_with_scratch(
                    slice,
                    count,
                    &mut batch_state,
                    &mut batch_scratch,
                    &mut batch_out,
                )?;
                actual_all.extend_from_slice(&batch_out);
            }

            assert_eq!(
                actual_all.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                seq_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "batched Mimi transformer mismatch for decoder={decoder}"
            );
            assert_eq!(batch_state.position, seq_state.position);
            assert_eq!(batch_state.layers.len(), seq_state.layers.len());
            for (b_layer, s_layer) in batch_state.layers.iter().zip(&seq_state.layers) {
                assert_eq!(
                    b_layer
                        .ordered_keys()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    s_layer
                        .ordered_keys()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    b_layer
                        .ordered_values()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    s_layer
                        .ordered_values()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rvq_encode_parallel_matches_serial_bit_exact() -> std::io::Result<()> {
        let frames = 32_usize;
        let hidden_size = 16_usize;
        let codebook_dim = 8_usize;
        let codebook_size = 32_usize;
        let num_layers = 4_usize;
        let input_proj: Vec<f32> = (0..codebook_dim * hidden_size)
            .map(|i| f32::from(u8::try_from(i % 23).unwrap_or(0)).mul_add(0.03, -0.3))
            .collect();
        let codebooks: Vec<Vec<f32>> = (0..num_layers)
            .map(|l| {
                (0..codebook_size * codebook_dim)
                    .map(|i| {
                        f32::from(u8::try_from((i + l * 7) % 31).unwrap_or(0)).mul_add(0.05, -0.7)
                    })
                    .collect()
            })
            .collect();
        let side = crate::codec::RvqEncodeSide::new(
            codebook_size,
            codebook_dim,
            hidden_size,
            input_proj,
            codebooks,
        )?;
        let hidden: Vec<f32> = (0..frames * hidden_size)
            .map(|i| f32::from(u8::try_from(i % 29).unwrap_or(0)).mul_add(0.04, -0.5))
            .collect();
        let mut serial_codes = Vec::new();
        let mut parallel_codes = Vec::new();
        side.encode(&hidden, frames, &mut serial_codes)?;
        side.encode_parallel(&hidden, frames, 4, &mut parallel_codes)?;
        assert_eq!(parallel_codes, serial_codes);
        Ok(())
    }

    #[test]
    fn apply_rope_batch_validates_dimensions_and_matches_serial_in_parallel() -> std::io::Result<()>
    {
        let count = 4_usize;
        let num_heads = 2_usize;
        let head_dim = 4_usize;
        let half = head_dim / 2;
        let width = num_heads * head_dim;
        let cos = vec![1.0_f32; count * half];
        let sin = vec![0.0_f32; count * half];
        let mut valid = vec![0.5_f32; count * width];

        // Reject invalid head_dim (0 and odd), zero num_heads, and buffer/trig mismatches.
        assert!(super::apply_rope_batch(&mut valid, count, num_heads, 0, &cos, &sin, 2).is_err());
        assert!(super::apply_rope_batch(&mut valid, count, num_heads, 3, &cos, &sin, 2).is_err());
        assert!(super::apply_rope_batch(&mut valid, count, 0, head_dim, &cos, &sin, 2).is_err());
        assert!(
            super::apply_rope_batch(
                &mut valid[..width],
                count,
                num_heads,
                head_dim,
                &cos,
                &sin,
                2
            )
            .is_err()
        );
        assert!(
            super::apply_rope_batch(&mut valid, count, num_heads, head_dim, &cos[..1], &sin, 2)
                .is_err()
        );
        assert!(
            super::apply_rope_batch(&mut valid, count, num_heads, head_dim, &cos, &sin[..1], 2)
                .is_err()
        );

        let mut serial = (0..count * width)
            .map(|i| f32::from(u8::try_from(i).unwrap_or(0)) * 0.1)
            .collect::<Vec<_>>();
        let mut parallel = serial.clone();
        let cos_rot: Vec<f32> = (0..count * half)
            .map(|i| (f32::from(u8::try_from(i).unwrap_or(0)) * 0.2).cos())
            .collect();
        let sin_rot: Vec<f32> = (0..count * half)
            .map(|i| (f32::from(u8::try_from(i).unwrap_or(0)) * 0.2).sin())
            .collect();
        super::apply_rope_batch(
            &mut serial,
            count,
            num_heads,
            head_dim,
            &cos_rot,
            &sin_rot,
            1,
        )?;
        super::apply_rope_batch(
            &mut parallel,
            count,
            num_heads,
            head_dim,
            &cos_rot,
            &sin_rot,
            4,
        )?;
        assert_eq!(serial, parallel);

        // Edge cases: count == 0, checked_mul overflow, serial path with count == 1.
        super::apply_rope_batch(&mut [], 0, num_heads, head_dim, &[], &[], 2)?;
        assert!(super::apply_rope_batch(&mut [], 1, usize::MAX, 2, &[], &[], 1).is_err());
        let mut single = vec![1.0_f32, 0.0, 1.0, 0.0];
        super::apply_rope_batch(&mut single, 1, 1, 4, &[0.0, 0.0], &[1.0, 1.0], 1)?;

        // dac_layout rejects unsupported sample rates and preserves production 24k/48k schedules;
        // load_dac_decoder_with_layout builds a 48 kHz 5-block decoder without 430 MiB zero tensors.
        let (strides_24k, post_24k) = super::dac_layout(super::SAMPLE_RATE)?;
        assert_eq!(
            strides_24k,
            &[(0, 8, 1536), (1, 5, 768), (2, 4, 384), (3, 3, 192)]
        );
        assert_eq!(post_24k, 96);
        let (strides_48k, post_48k) = super::dac_layout(super::SAMPLE_RATE_48K)?;
        assert_eq!(
            strides_48k,
            &[
                (0, 8, 1536),
                (1, 5, 768),
                (2, 4, 384),
                (3, 3, 192),
                (4, 2, 96)
            ]
        );
        assert_eq!(post_48k, 48);
        assert!(super::dac_layout(16_000).is_err());

        const SCALED_48K: &[(usize, usize, usize)] =
            &[(0, 8, 32), (1, 5, 16), (2, 4, 8), (3, 3, 4), (4, 2, 2)];
        struct ZeroCodecSource {
            shapes: std::collections::HashMap<String, Vec<usize>>,
        }
        impl ZeroCodecSource {
            fn for_scaled_48k() -> Self {
                let mut shapes = std::collections::HashMap::new();
                shapes.insert("tok_dec.dec.0.conv.weight".into(), vec![7, 8, 32]);
                shapes.insert("tok_dec.dec.7.conv.weight".into(), vec![7, 1, 1]);
                for &(idx, stride, channels) in SCALED_48K {
                    let next = channels / 2;
                    shapes.insert(
                        format!("tok_dec.dec.{}.conv_t.weight", idx + 1),
                        vec![stride * 2, next, channels],
                    );
                    for unit in 0..3 {
                        shapes.insert(
                            format!("tok_dec.dec.{}.res.{unit}.conv1.weight", idx + 1),
                            vec![7, next, next],
                        );
                        shapes.insert(
                            format!("tok_dec.dec.{}.res.{unit}.conv2.weight", idx + 1),
                            vec![1, next, next],
                        );
                    }
                }
                Self { shapes }
            }
        }
        impl super::CodecSource for ZeroCodecSource {
            fn parallel_load(&self) -> bool {
                false
            }
            fn u32_meta(&self, _key: &str) -> std::io::Result<u32> {
                Err(super::invalid())
            }
            fn f32_meta(&self, _key: &str) -> std::io::Result<f32> {
                Err(super::invalid())
            }
            fn u32_array_meta(&self, _key: &str) -> std::io::Result<Vec<u32>> {
                Err(super::invalid())
            }
            fn tensor_shape(&self, name: &str) -> std::io::Result<&[usize]> {
                self.shapes
                    .get(name)
                    .map(Vec::as_slice)
                    .ok_or_else(super::invalid)
            }
            fn tensor_f32(&self, _name: &str, shape: &[usize]) -> std::io::Result<Vec<f32>> {
                let len = shape
                    .iter()
                    .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(super::invalid)?;
                Ok(vec![0.0_f32; len])
            }
            fn projection_repacked(
                &self,
                _name: &str,
                _in_dim: usize,
                _out_dim: usize,
            ) -> std::io::Result<super::LinearProjection> {
                Err(super::invalid())
            }
        }
        let zero_src = ZeroCodecSource::for_scaled_48k();
        assert!(super::load_dac_decoder(&zero_src, 8, 16_000, 1).is_err());
        let dac_48k = super::load_dac_decoder_with_layout(
            &zero_src,
            8,
            super::SAMPLE_RATE_48K,
            2,
            SCALED_48K,
            1,
        )?;
        assert_eq!(dac_48k.sample_rate(), super::SAMPLE_RATE_48K);
        assert_eq!(dac_48k.blocks.len(), 5);
        Ok(())
    }
}
