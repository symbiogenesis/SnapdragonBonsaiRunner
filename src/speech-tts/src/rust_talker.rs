//! CPU Talker/CodePredictor serving for the pinned ordinary Qwen GGUF models.
//!
//! Prompt and frame ordering follows the reviewed qwentts.cpp revision recorded
//! by `ENGINE_REVISION`. This module opens no files, devices or network connections.
#![forbid(unsafe_code)]
#![expect(
    clippy::redundant_pub_crate,
    reason = "Keep the serving types private to this crate."
)]

use std::io;

use crate::{
    engine::{
        CodePredictorModel, DecoupledSamplingParams, LayerKvCache, LinearProjection,
        LoraProjectionPatch, QwenDecoderLayer, TOTAL_CODE_GROUPS, TalkerLoraAdapter,
        decoder_workspace::DecoderWorkspace, predictor_workspace::PredictorWorkspace,
        rms_norm_into,
    },
    observation::{PredictorObservation, TalkerObservation},
    sampling::{self, SampleTopKPParams},
    tokenizer::Tokenizer,
    weights::{ProjectionPacking, Weights},
};

pub(crate) const REFERENCE_TEXT: &str = "The bright morning light warms the quiet courtyard path near the old glass arch in clear weather.";
const VOICE_SEED: i64 = 42;
const MAX_NEW_TOKENS: usize = 1500;
const MAX_CONTEXT: usize = 4096;
const MAX_REFERENCE_FRAMES: usize = 375;
// A retained snapshot and its restored request copy together consume at most
// 96 MiB (~211 prefix rows for 1.7B Talker). Ordinary request KV growth remains
// subject to the existing budget.
const MAX_PREFILL_ROWS: usize = 256;
const MAX_PREFILL_CACHE_BYTES: usize = 48 * 1024 * 1024;

pub(crate) struct Reference {
    pub(crate) speaker: Vec<f32>,
    pub(crate) codes: Vec<[i32; TOTAL_CODE_GROUPS]>,
}

struct Geometry {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    rope_theta: f32,
    norm_eps: f32,
}

impl Geometry {
    fn load(weights: &Weights, prefix: &str) -> io::Result<Self> {
        let n = |suffix: &str, max: usize| -> io::Result<usize> {
            let value = usize::try_from(weights.u32(&format!("{prefix}.{suffix}"))?)
                .map_err(|_| invalid("Speech geometry is out of range."))?;
            if value == 0 || value > max {
                return Err(invalid("Speech geometry is out of range."));
            }
            Ok(value)
        };
        let result = Self {
            hidden: n("embedding_length", 4096)?,
            intermediate: n("feed_forward_length", 32_768)?,
            layers: n("block_count", 64)?,
            heads: n("attention.head_count", 64)?,
            kv_heads: n("attention.head_count_kv", 64)?,
            head_dim: n("attention.key_length", 256)?,
            vocab: n("vocab_size", 8192)?,
            rope_theta: weights.f32_metadata(&format!("{prefix}.rope.freq_base"))?,
            norm_eps: weights
                .f32_metadata(&format!("{prefix}.attention.layer_norm_rms_epsilon"))?,
        };
        if !result.heads.is_multiple_of(result.kv_heads)
            || !result.head_dim.is_multiple_of(2)
            || !result.rope_theta.is_finite()
            || result.rope_theta <= 0.0
            || !result.norm_eps.is_finite()
            || result.norm_eps <= 0.0
        {
            return Err(invalid("Unsupported speech attention geometry."));
        }
        Ok(result)
    }
}

fn load_codebook_pair(
    weights: &Weights,
    hidden: usize,
    cp_hidden: usize,
    cp_vocab: usize,
    codebook: usize,
) -> io::Result<(LinearProjection, LinearProjection)> {
    let embd = weights.projection(
        &format!("code_pred.codec_embd.{codebook}.weight"),
        hidden,
        cp_vocab,
    )?;
    let head = weights.projection_repacked(
        &format!("code_pred.lm_head.{codebook}.weight"),
        cp_hidden,
        cp_vocab,
        ProjectionPacking::KQuantAndQ8,
    )?;
    Ok((embd, head))
}

impl Geometry {
    fn load_layer(
        &self,
        weights: &Weights,
        prefix: &str,
        index: usize,
    ) -> io::Result<QwenDecoderLayer> {
        let q = self.heads * self.head_dim;
        let kv = self.kv_heads * self.head_dim;
        let name = format!("{prefix}.blk.{index}");
        let packing = if prefix == "code_pred" {
            ProjectionPacking::KQuantAndQ8
        } else {
            ProjectionPacking::KQuant
        };
        let projection = |suffix, input, output| {
            weights.projection_repacked(&format!("{name}.{suffix}.weight"), input, output, packing)
        };
        Ok(QwenDecoderLayer {
            attn_norm_w: weights.tensor_f32(&format!("{name}.attn_norm.weight"), &[self.hidden])?,
            q_proj: projection("attn_q", self.hidden, q)?,
            k_proj: projection("attn_k", self.hidden, kv)?,
            v_proj: projection("attn_v", self.hidden, kv)?,
            o_proj: projection("attn_output", q, self.hidden)?,
            q_norm_w: weights
                .tensor_f32(&format!("{name}.attn_q_norm.weight"), &[self.head_dim])?,
            k_norm_w: weights
                .tensor_f32(&format!("{name}.attn_k_norm.weight"), &[self.head_dim])?,
            ffn_norm_w: weights.tensor_f32(&format!("{name}.ffn_norm.weight"), &[self.hidden])?,
            gate_proj: projection("ffn_gate", self.hidden, self.intermediate)?,
            up_proj: projection("ffn_up", self.hidden, self.intermediate)?,
            down_proj: projection("ffn_down", self.intermediate, self.hidden)?,
        })
    }
}

struct Specials {
    pad: i32,
    bos: i32,
    eos: i32,
    nothink: i32,
    think_bos: i32,
    think_eos: i32,
    text_pad: i32,
    text_bos: i32,
    text_eos: i32,
}

impl Specials {
    fn load(weights: &Weights, vocab: usize, text_vocab: usize) -> io::Result<Self> {
        let id = |name: &str, limit: usize| -> io::Result<i32> {
            let value = weights.u32(&format!("qwen3-tts.{name}"))?;
            if usize::try_from(value).map_or(true, |n| n >= limit) {
                return Err(invalid("Speech special token is out of range."));
            }
            i32::try_from(value).map_err(|_| invalid("Speech special token is out of range."))
        };
        Ok(Self {
            pad: id("codec.pad_id", vocab)?,
            bos: id("codec.bos_id", vocab)?,
            eos: id("codec.eos_id", vocab)?,
            nothink: id("codec.nothink_id", vocab)?,
            think_bos: id("codec.think_bos_id", vocab)?,
            think_eos: id("codec.think_eos_id", vocab)?,
            text_pad: id("text.tts_pad_id", text_vocab)?,
            text_bos: id("text.tts_bos_id", text_vocab)?,
            text_eos: id("text.tts_eos_id", text_vocab)?,
        })
    }
}

pub(crate) struct Talker {
    geometry: Geometry,
    layers: Vec<QwenDecoderLayer>,
    norm: Vec<f32>,
    head: LinearProjection,
    text_embedding: LinearProjection,
    text_fc1: LinearProjection,
    text_fc2: LinearProjection,
    codec_embedding: LinearProjection,
    predictor: CodePredictorModel,
    tokenizer: Tokenizer,
    specials: Specials,
    tts_pad: Vec<f32>,
    tts_bos: Vec<f32>,
    tts_eos: Vec<f32>,
    reference_text_rows: Vec<Vec<f32>>,
    threads: usize,
    base: bool,
    prefill_cache: Option<PrefillCache>,
    reference_cache: Option<ReferencePromptCache>,
    workspace: Option<PredictorWorkspace>,
    lora: Option<TalkerLoraAdapter>,
}

struct ReferencePromptCache {
    codes: Vec<[i32; TOTAL_CODE_GROUPS]>,
    text_rows: Vec<Vec<f32>>,
    codec_rows: Vec<Vec<f32>>,
    role: Option<RoleProjection>,
}

struct RoleProjection {
    ids: [i32; 3],
    rows: Vec<Vec<f32>>,
}

struct Prompt {
    rows: Vec<Vec<f32>>,
    trailing: Vec<Vec<f32>>,
    cacheable_rows: usize,
}

struct PrefillCache {
    rows: Vec<Vec<f32>>,
    layers: Vec<LayerKvCache>,
    hidden: Vec<f32>,
}

fn copy_f32(values: &[f32]) -> Option<Vec<f32>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len()).ok()?;
    copy.extend_from_slice(values);
    Some(copy)
}

fn copy_u16(values: &[u16]) -> Option<Vec<u16>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len()).ok()?;
    copy.extend_from_slice(values);
    Some(copy)
}

fn copy_layers(layers: &[LayerKvCache]) -> Option<Vec<LayerKvCache>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(layers.len()).ok()?;
    for layer in layers {
        copy.push(LayerKvCache {
            k: copy_u16(&layer.k)?,
            v: copy_u16(&layer.v)?,
            seq_len: layer.seq_len,
        });
    }
    Some(copy)
}

impl PrefillCache {
    fn row_limit(hidden: usize, kv_width: usize, layers: usize) -> Option<usize> {
        let hidden_bytes = hidden.checked_mul(size_of::<f32>())?;
        let fixed = size_of::<Self>()
            .checked_add(layers.checked_mul(size_of::<LayerKvCache>())?)?
            .checked_add(hidden_bytes)?;
        let per_row = kv_width
            .checked_mul(layers)?
            .checked_mul(2)?
            .checked_mul(size_of::<u16>())?
            .checked_add(hidden_bytes)?
            .checked_add(size_of::<Vec<f32>>())?;
        Some(
            MAX_PREFILL_CACHE_BYTES
                .checked_sub(fixed)?
                .checked_div(per_row)?
                .min(MAX_PREFILL_ROWS),
        )
    }

    fn bytes(rows: &[Vec<f32>], layers: &[LayerKvCache], hidden: &[f32]) -> Option<usize> {
        let mut bytes = size_of::<Self>()
            .checked_add(rows.len().checked_mul(size_of::<Vec<f32>>())?)?
            .checked_add(layers.len().checked_mul(size_of::<LayerKvCache>())?)?
            .checked_add(hidden.len().checked_mul(size_of::<f32>())?)?;
        for row in rows {
            bytes = bytes.checked_add(row.len().checked_mul(size_of::<f32>())?)?;
        }
        for layer in layers {
            bytes = bytes.checked_add(
                layer
                    .k
                    .len()
                    .checked_add(layer.v.len())?
                    .checked_mul(size_of::<u16>())?,
            )?;
        }
        Some(bytes)
    }

    fn capture(rows: &[Vec<f32>], layers: &[LayerKvCache], hidden: &[f32]) -> Option<Self> {
        Self::capture_with_limit(rows, layers, hidden, MAX_PREFILL_CACHE_BYTES)
    }

    fn capture_with_limit(
        rows: &[Vec<f32>],
        layers: &[LayerKvCache],
        hidden: &[f32],
        max_bytes: usize,
    ) -> Option<Self> {
        if rows.is_empty()
            || rows.len() > MAX_PREFILL_ROWS
            || Self::bytes(rows, layers, hidden)? > max_bytes
        {
            return None;
        }
        let mut copied_rows = Vec::new();
        copied_rows.try_reserve_exact(rows.len()).ok()?;
        for row in rows {
            copied_rows.push(copy_f32(row)?);
        }
        let snapshot = Self {
            rows: copied_rows,
            layers: copy_layers(layers)?,
            hidden: copy_f32(hidden)?,
        };
        (snapshot.allocated_bytes()? <= max_bytes).then_some(snapshot)
    }

    fn allocated_bytes(&self) -> Option<usize> {
        let mut bytes = size_of::<Self>()
            .checked_add(self.rows.capacity().checked_mul(size_of::<Vec<f32>>())?)?
            .checked_add(
                self.layers
                    .capacity()
                    .checked_mul(size_of::<LayerKvCache>())?,
            )?
            .checked_add(self.hidden.capacity().checked_mul(size_of::<f32>())?)?;
        for row in &self.rows {
            bytes = bytes.checked_add(row.capacity().checked_mul(size_of::<f32>())?)?;
        }
        for layer in &self.layers {
            bytes = bytes.checked_add(
                layer
                    .k
                    .capacity()
                    .checked_add(layer.v.capacity())?
                    .checked_mul(size_of::<u16>())?,
            )?;
        }
        Some(bytes)
    }

    fn matches(&self, rows: &[Vec<f32>], layer_count: usize) -> bool {
        self.layers.len() == layer_count
            && self.rows.len() == rows.len()
            && self.rows.iter().zip(rows).all(|(cached, row)| {
                cached.len() == row.len()
                    && cached
                        .iter()
                        .zip(row)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            })
    }

    fn restore(&self) -> Option<(Vec<LayerKvCache>, Vec<f32>)> {
        let restored = Self {
            rows: Vec::new(),
            layers: copy_layers(&self.layers)?,
            hidden: copy_f32(&self.hidden)?,
        };
        if restored.allocated_bytes()? > MAX_PREFILL_CACHE_BYTES {
            return None;
        }
        Some((restored.layers, restored.hidden))
    }
}

impl Talker {
    pub(crate) fn load(
        weights: &Weights,
        tokenizer: Tokenizer,
        threads: usize,
    ) -> io::Result<Self> {
        Self::load_components(weights, Some(tokenizer), threads)
    }

    pub(crate) fn load_with_weights(weights: &Weights, threads: usize) -> io::Result<Self> {
        Self::load_components(weights, None, threads)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Load and validate the complete pinned Talker/predictor tensor inventory atomically."
    )]
    fn load_components(
        weights: &Weights,
        provided_tokenizer: Option<Tokenizer>,
        threads: usize,
    ) -> io::Result<Self> {
        enum TalkerLoadItem {
            Tokenizer(Tokenizer),
            TextFc1(LinearProjection),
            TextFc2(LinearProjection),
            CodecEmbedding(LinearProjection),
            Head(LinearProjection),
            NormsAndMtp(Vec<f32>, Option<LinearProjection>, Vec<f32>),
            Layer(QwenDecoderLayer),
            CpLayer(QwenDecoderLayer),
            Codebook(LinearProjection, LinearProjection),
        }

        if !(1..=256).contains(&threads) {
            return Err(invalid("Invalid speech CPU worker count."));
        }
        let base = match weights.string("qwen3-tts.model_type")? {
            "base" => true,
            "voice_design" => false,
            _ => return Err(invalid("Unsupported speech model type.")),
        };
        if weights.u32("qwen3-tts.num_code_groups")? != 16 {
            return Err(invalid("Speech requires sixteen codebooks."));
        }
        let geometry = Geometry::load(weights, "qwen3-tts.talker")?;
        let predictor_geometry = Geometry::load(weights, "qwen3-tts.code_pred")?;
        let text_shape = weights.tensor_shape("talker.text_embd.weight")?;
        if text_shape.len() != 2 || text_shape[0] == 0 || text_shape[0] > 4096 {
            return Err(invalid("Unsupported speech text embedding geometry."));
        }
        let text_dim = text_shape[0];
        let text_vocab = text_shape[1];
        if text_vocab
            != usize::try_from(weights.u32("qwen3-tts.talker.text_vocab_size")?)
                .map_err(|_| invalid("Unsupported speech text vocabulary."))?
            || text_vocab > 200_000
            || geometry.vocab <= 1024
            || predictor_geometry.vocab != geometry.vocab - 1024
        {
            return Err(invalid("Unsupported speech vocabulary geometry."));
        }
        let specials = Specials::load(weights, geometry.vocab, text_vocab)?;

        let text_embedding = weights.projection_with_threads(
            "talker.text_embd.weight",
            text_dim,
            text_vocab,
            threads,
        )?;
        let tokenizer_offset = usize::from(provided_tokenizer.is_none());
        let text_fc1_task = tokenizer_offset;
        let text_fc2_task = text_fc1_task + 1;
        let codec_emb_task = text_fc2_task + 1;
        let head_task = codec_emb_task + 1;
        let norms_task = head_task + 1;
        let layer_start = norms_task + 1;
        let cp_start = layer_start + geometry.layers;
        let codebook_start = cp_start + predictor_geometry.layers;
        let total_tasks = codebook_start + 15;
        let build_threads = if weights.is_mapped() { threads } else { 1 };
        let items = crate::weights::parallel_build(total_tasks, build_threads, |task| {
            if task < tokenizer_offset {
                Ok(TalkerLoadItem::Tokenizer(Tokenizer::from_weights(weights)?))
            } else if task == text_fc1_task {
                let mut text_fc1 = weights.projection_repacked(
                    "talker.text_proj.fc1.weight",
                    text_dim,
                    text_dim,
                    ProjectionPacking::KQuant,
                )?;
                text_fc1.bias = Some(weights.tensor_f32("talker.text_proj.fc1.bias", &[text_dim])?);
                Ok(TalkerLoadItem::TextFc1(text_fc1))
            } else if task == text_fc2_task {
                let mut text_fc2 = weights.projection_repacked(
                    "talker.text_proj.fc2.weight",
                    text_dim,
                    geometry.hidden,
                    ProjectionPacking::KQuant,
                )?;
                text_fc2.bias =
                    Some(weights.tensor_f32("talker.text_proj.fc2.bias", &[geometry.hidden])?);
                Ok(TalkerLoadItem::TextFc2(text_fc2))
            } else if task == codec_emb_task {
                Ok(TalkerLoadItem::CodecEmbedding(weights.projection(
                    "talker.codec_embd.weight",
                    geometry.hidden,
                    geometry.vocab,
                )?))
            } else if task == head_task {
                Ok(TalkerLoadItem::Head(weights.projection_repacked(
                    "talker.codec_head.weight",
                    geometry.hidden,
                    geometry.vocab,
                    ProjectionPacking::KQuant,
                )?))
            } else if task == norms_task {
                let norm = weights.tensor_f32("talker.output_norm.weight", &[geometry.hidden])?;
                let mtp_proj = if predictor_geometry.hidden == geometry.hidden {
                    None
                } else {
                    let mut projection = weights.projection_repacked(
                        "code_pred.mtp_proj.weight",
                        geometry.hidden,
                        predictor_geometry.hidden,
                        ProjectionPacking::KQuantAndQ8,
                    )?;
                    projection.bias = Some(
                        weights
                            .tensor_f32("code_pred.mtp_proj.bias", &[predictor_geometry.hidden])?,
                    );
                    Some(projection)
                };
                let cp_norm_w = weights
                    .tensor_f32("code_pred.output_norm.weight", &[predictor_geometry.hidden])?;
                Ok(TalkerLoadItem::NormsAndMtp(norm, mtp_proj, cp_norm_w))
            } else if task < cp_start {
                Ok(TalkerLoadItem::Layer(geometry.load_layer(
                    weights,
                    "talker",
                    task - layer_start,
                )?))
            } else if task < codebook_start {
                Ok(TalkerLoadItem::CpLayer(predictor_geometry.load_layer(
                    weights,
                    "code_pred",
                    task - cp_start,
                )?))
            } else {
                let (embd, head) = load_codebook_pair(
                    weights,
                    geometry.hidden,
                    predictor_geometry.hidden,
                    predictor_geometry.vocab,
                    task - codebook_start,
                )?;
                Ok(TalkerLoadItem::Codebook(embd, head))
            }
        })?;

        let mut tokenizer = provided_tokenizer;
        let mut text_fc1 = None;
        let mut text_fc2 = None;
        let mut codec_embedding = None;
        let mut head = None;
        let mut norms_and_mtp = None;
        let mut layers = Vec::with_capacity(geometry.layers);
        let mut cp_layers = Vec::with_capacity(predictor_geometry.layers);
        let mut codec_embeddings = Vec::with_capacity(15);
        let mut lm_heads = Vec::with_capacity(15);
        for item in items {
            match item {
                TalkerLoadItem::Tokenizer(tok) => tokenizer = Some(tok),
                TalkerLoadItem::TextFc1(p) => text_fc1 = Some(p),
                TalkerLoadItem::TextFc2(p) => text_fc2 = Some(p),
                TalkerLoadItem::CodecEmbedding(p) => codec_embedding = Some(p),
                TalkerLoadItem::Head(p) => head = Some(p),
                TalkerLoadItem::NormsAndMtp(norm, mtp_proj, cp_norm_w) => {
                    norms_and_mtp = Some((norm, mtp_proj, cp_norm_w));
                }
                TalkerLoadItem::Layer(layer) => layers.push(layer),
                TalkerLoadItem::CpLayer(layer) => cp_layers.push(layer),
                TalkerLoadItem::Codebook(embd, cb_head) => {
                    codec_embeddings.push(embd);
                    lm_heads.push(cb_head);
                }
            }
        }
        let tokenizer = tokenizer.ok_or_else(|| invalid("Missing Talker tokenizer."))?;
        let text_fc1 = text_fc1.ok_or_else(|| invalid("Missing Talker text_fc1."))?;
        let text_fc2 = text_fc2.ok_or_else(|| invalid("Missing Talker text_fc2."))?;
        let codec_embedding =
            codec_embedding.ok_or_else(|| invalid("Missing Talker codec embedding."))?;
        let head = head.ok_or_else(|| invalid("Missing Talker codec head."))?;
        let (norm, mtp_proj, cp_norm_w) =
            norms_and_mtp.ok_or_else(|| invalid("Missing Talker norms."))?;

        let predictor = CodePredictorModel {
            hidden_size: predictor_geometry.hidden,
            num_q_heads: predictor_geometry.heads,
            num_kv_heads: predictor_geometry.kv_heads,
            head_dim: predictor_geometry.head_dim,
            vocab_size: predictor_geometry.vocab,
            num_acoustic_codebooks: 15,
            rope_theta: predictor_geometry.rope_theta,
            rms_norm_eps: predictor_geometry.norm_eps,
            mtp_proj,
            layers: cp_layers,
            norm_w: cp_norm_w,
            codec_embeddings,
            lm_heads,
        };
        let mut result = Self {
            geometry,
            layers,
            norm,
            head,
            text_embedding,
            text_fc1,
            text_fc2,
            codec_embedding,
            predictor,
            tokenizer,
            specials,
            tts_pad: Vec::new(),
            tts_bos: Vec::new(),
            tts_eos: Vec::new(),
            reference_text_rows: Vec::new(),
            threads,
            base,
            prefill_cache: None,
            reference_cache: None,
            workspace: None,
            lora: None,
        };
        result.tts_pad = result.project_text(result.specials.text_pad)?;
        result.tts_bos = result.project_text(result.specials.text_bos)?;
        result.tts_eos = result.project_text(result.specials.text_eos)?;
        if base {
            result.reference_text_rows = result
                .project_reference_text_rows(&mut || Ok(()))
                .unwrap_or_default();
        }
        Ok(result)
    }

    #[cfg(test)]
    pub(crate) const fn has_lora(&self) -> bool {
        self.lora.is_some()
    }

    #[cfg(test)]
    pub(crate) fn tts_pad_snapshot(&self) -> &[f32] {
        &self.tts_pad
    }

    #[cfg(test)]
    pub(crate) fn set_text_fc1_name(&mut self, name: &str) {
        self.text_fc1.name = name.into();
    }

    fn projection_for_site(&self, site: &str) -> Option<&LinearProjection> {
        if site == self.text_fc1.name {
            return Some(&self.text_fc1);
        }
        if site == self.text_fc2.name {
            return Some(&self.text_fc2);
        }
        if site == self.head.name {
            return Some(&self.head);
        }
        for layer in &self.layers {
            for proj in [
                &layer.q_proj,
                &layer.k_proj,
                &layer.v_proj,
                &layer.o_proj,
                &layer.gate_proj,
                &layer.up_proj,
                &layer.down_proj,
            ] {
                if site == proj.name {
                    return Some(proj);
                }
            }
        }
        None
    }

    pub(crate) fn set_lora(&mut self, lora: Option<TalkerLoraAdapter>) -> io::Result<()> {
        if let Some(adapter) = &lora {
            adapter.validate()?;
            for (site, patch) in &adapter.patches {
                let proj = self.projection_for_site(site).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Unknown Talker LoRA projection site.",
                    )
                })?;
                patch.validate_shape(proj.in_dim, proj.out_dim)?;
            }
        }
        let has_text_patch = |adapter: &TalkerLoraAdapter| {
            adapter.patches.contains_key(&self.text_fc1.name)
                || adapter.patches.contains_key(&self.text_fc2.name)
        };
        let had_text_proj = self.lora.as_ref().is_some_and(has_text_patch);
        let has_text_proj = lora.as_ref().is_some_and(has_text_patch);
        let recomputed_text = if had_text_proj || has_text_proj {
            let tts_pad = self.project_text_with(self.specials.text_pad, lora.as_ref())?;
            let tts_bos = self.project_text_with(self.specials.text_bos, lora.as_ref())?;
            let tts_eos = self.project_text_with(self.specials.text_eos, lora.as_ref())?;
            let reference_text_rows = if self.base {
                Some(self.project_reference_text_rows_with(lora.as_ref(), &mut || Ok(()))?)
            } else {
                None
            };
            Some((tts_pad, tts_bos, tts_eos, reference_text_rows))
        } else {
            None
        };
        if let Some((tts_pad, tts_bos, tts_eos, reference_text_rows)) = recomputed_text {
            self.tts_pad = tts_pad;
            self.tts_bos = tts_bos;
            self.tts_eos = tts_eos;
            if let Some(rows) = reference_text_rows {
                self.reference_text_rows = rows;
            }
        }
        self.lora = lora;
        self.prefill_cache = None;
        self.reference_cache = None;
        Ok(())
    }

    fn lora_patch(&self, site: &str) -> Option<&LoraProjectionPatch> {
        Self::lora_patch_for(self.lora.as_ref(), site)
    }

    fn lora_patch_for<'a>(
        lora: Option<&'a TalkerLoraAdapter>,
        site: &str,
    ) -> Option<&'a LoraProjectionPatch> {
        lora.and_then(|adapter| adapter.patches.get(site))
    }

    fn project_text(&self, id: i32) -> io::Result<Vec<f32>> {
        self.project_text_with(id, self.lora.as_ref())
    }

    fn project_text_with(&self, id: i32, lora: Option<&TalkerLoraAdapter>) -> io::Result<Vec<f32>> {
        let id = usize::try_from(id).map_err(|_| invalid("Negative speech text token."))?;
        let row = self.text_embedding.row(id)?;
        let mut h = self.text_fc1.forward_vec_parallel(
            &row,
            Self::lora_patch_for(lora, &self.text_fc1.name),
            self.threads,
        )?;
        for value in &mut h {
            *value /= 1.0 + (-*value).exp();
        }
        self.text_fc2.forward_vec_parallel(
            &h,
            Self::lora_patch_for(lora, &self.text_fc2.name),
            self.threads,
        )
    }

    fn project_text_batch(
        &self,
        ids: &[i32],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<Vec<f32>>> {
        self.project_text_batch_with(ids, self.lora.as_ref(), cancel)
    }

    fn project_text_batch_with(
        &self,
        ids: &[i32],
        lora: Option<&TalkerLoraAdapter>,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<Vec<f32>>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        if ids.len() == 1 {
            cancel()?;
            return Ok(vec![self.project_text_with(ids[0], lora)?]);
        }
        let seq_len = ids.len();
        let in_dim = self.text_fc1.in_dim;
        let out_dim = self.text_fc2.out_dim;
        let mut emb = vec![0.0_f32; seq_len * in_dim];
        for (t, &id) in ids.iter().enumerate() {
            cancel()?;
            let id = usize::try_from(id).map_err(|_| invalid("Negative speech text token."))?;
            self.text_embedding
                .row_into(id, &mut emb[t * in_dim..(t + 1) * in_dim])?;
        }
        let mut h = Vec::new();
        self.text_fc1.forward_batch_into(
            &emb,
            seq_len,
            Self::lora_patch_for(lora, &self.text_fc1.name),
            self.threads,
            &mut h,
        )?;
        for value in &mut h {
            *value /= 1.0 + (-*value).exp();
        }
        let mut projected = Vec::new();
        self.text_fc2.forward_batch_into(
            &h,
            seq_len,
            Self::lora_patch_for(lora, &self.text_fc2.name),
            self.threads,
            &mut projected,
        )?;
        Ok(projected
            .chunks_exact(out_dim)
            .map(<[f32]>::to_vec)
            .collect())
    }

    fn codec_row_into(&self, id: i32, row: &mut Vec<f32>) -> io::Result<()> {
        let index = usize::try_from(id).map_err(|_| invalid("Negative speech codec token."))?;
        row.resize(self.geometry.hidden, 0.0);
        self.codec_embedding
            .row_into(index, row)
            .map_err(|_| invalid("Speech codec token exceeds embedding bounds."))
    }

    fn codec_row(&self, id: i32) -> io::Result<Vec<f32>> {
        let mut row = Vec::new();
        self.codec_row_into(id, &mut row)?;
        Ok(row)
    }

    fn add_codec_row(&self, id: i32, accum: &mut [f32]) -> io::Result<()> {
        let index = usize::try_from(id).map_err(|_| invalid("Negative speech codec token."))?;
        self.codec_embedding
            .add_row_into(index, accum)
            .map_err(|_| invalid("Speech codec token exceeds embedding bounds."))
    }

    fn sum_codes_into(
        &self,
        frame: &[i32; TOTAL_CODE_GROUPS],
        row: &mut Vec<f32>,
    ) -> io::Result<()> {
        self.codec_row_into(frame[0], row)?;
        for (table, &code) in self.predictor.codec_embeddings.iter().zip(&frame[1..]) {
            let index =
                usize::try_from(code).map_err(|_| invalid("Negative speech codec token."))?;
            table
                .add_row_into(index, row)
                .map_err(|_| invalid("Speech codec token exceeds embedding bounds."))?;
        }
        Ok(())
    }

    fn sum_codes(&self, frame: &[i32; TOTAL_CODE_GROUPS]) -> io::Result<Vec<f32>> {
        let mut row = Vec::new();
        self.sum_codes_into(frame, &mut row)?;
        Ok(row)
    }

    fn framed_ids(&self, text: &str) -> io::Result<Vec<i32>> {
        let ids = self.tokenizer.encode(
            format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n").as_bytes(),
            false,
        )?;
        if ids.len() <= 8 || ids.len() > MAX_CONTEXT {
            return Err(invalid("Speech prompt framing is invalid or too long."));
        }
        Ok(ids)
    }

    fn project_reference_text_rows(
        &self,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<Vec<f32>>> {
        self.project_reference_text_rows_with(self.lora.as_ref(), cancel)
    }

    fn project_reference_text_rows_with(
        &self,
        lora: Option<&TalkerLoraAdapter>,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<Vec<f32>>> {
        let reference_ids = self.framed_ids(REFERENCE_TEXT)?;
        let reference_body = &reference_ids[3..reference_ids.len() - 5];
        self.project_text_batch_with(reference_body, lora, cancel)
    }

    fn compute_reference_codec_rows(
        &self,
        reference: &Reference,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Vec<Vec<f32>>> {
        let mut rows = Vec::with_capacity(reference.codes.len() + 1);
        rows.push(self.codec_row(self.specials.bos)?);
        for frame in &reference.codes {
            cancel()?;
            rows.push(self.sum_codes(frame)?);
        }
        Ok(rows)
    }

    fn ensure_reference_cache<'a>(
        &self,
        reference: &Reference,
        slot: &'a mut Option<ReferencePromptCache>,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<&'a ReferencePromptCache> {
        let needs_text = self.reference_text_rows.is_empty();
        // Polonius lets the populated branch lend its cache while the empty
        // branch inserts one into the same slot.
        if let Some(cached) = slot.as_mut() {
            // Finish any fallible projections before updating a partial hit.
            let text_rows = if needs_text && cached.text_rows.is_empty() {
                Some(self.project_reference_text_rows(cancel)?)
            } else {
                None
            };
            if cached.codes != reference.codes {
                let codec_rows = self.compute_reference_codec_rows(reference, cancel)?;
                cached.codes = reference.codes.clone();
                cached.codec_rows = codec_rows;
                if !needs_text {
                    cached.text_rows = Vec::new();
                }
            }
            if let Some(text_rows) = text_rows {
                cached.text_rows = text_rows;
            }
            return Ok(cached);
        }
        let text_rows = if needs_text {
            self.project_reference_text_rows(cancel)?
        } else {
            Vec::new()
        };
        let codec_rows = self.compute_reference_codec_rows(reference, cancel)?;
        Ok(slot.insert(ReferencePromptCache {
            codes: reference.codes.clone(),
            text_rows,
            codec_rows,
            role: None,
        }))
    }

    fn assemble_icl_text_rows(
        &self,
        ref_text: &[Vec<f32>],
        body: &[i32],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<(Vec<Vec<f32>>, usize)> {
        let ref_text_count = ref_text.len();
        let mut full_text_rows = Vec::with_capacity(ref_text_count + body.len() + 1);
        full_text_rows.extend_from_slice(ref_text);
        full_text_rows.extend(self.project_text_batch(body, cancel)?);
        full_text_rows.push(self.tts_eos.clone());
        Ok((full_text_rows, ref_text_count))
    }

    fn build_reference_icl(
        &self,
        reference: &Reference,
        body: &[i32],
        cache_slot: Option<&mut Option<ReferencePromptCache>>,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<(Prompt, usize)> {
        if let Some(slot) = cache_slot {
            let cached = self.ensure_reference_cache(reference, slot, cancel)?;
            let ref_text = if self.reference_text_rows.is_empty() {
                &cached.text_rows
            } else {
                &self.reference_text_rows
            };
            let (full_text_rows, ref_text_count) =
                self.assemble_icl_text_rows(ref_text, body, cancel)?;
            return Ok((
                align_icl(full_text_rows, &cached.codec_rows, &self.tts_pad)?,
                ref_text_count,
            ));
        }
        let existing = self.reference_cache.as_ref();
        let owned_ref_text;
        let ref_text: &[Vec<f32>] = if !self.reference_text_rows.is_empty() {
            &self.reference_text_rows
        } else if let Some(cached) = existing.filter(|c| !c.text_rows.is_empty()) {
            &cached.text_rows
        } else {
            owned_ref_text = self.project_reference_text_rows(cancel)?;
            &owned_ref_text
        };
        let (full_text_rows, ref_text_count) =
            self.assemble_icl_text_rows(ref_text, body, cancel)?;
        let owned_codec_rows;
        let codec_rows: &[Vec<f32>] =
            if let Some(cached) = existing.filter(|c| c.codes == reference.codes) {
                &cached.codec_rows
            } else {
                owned_codec_rows = self.compute_reference_codec_rows(reference, cancel)?;
                &owned_codec_rows
            };
        Ok((
            align_icl(full_text_rows, codec_rows, &self.tts_pad)?,
            ref_text_count,
        ))
    }

    #[cfg(test)]
    fn prompt(
        &self,
        text: &str,
        instruct: Option<&str>,
        reference: Option<&Reference>,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Prompt> {
        self.prompt_with_cache(text, instruct, reference, None, cancel)
    }

    fn prompt_with_cache(
        &self,
        text: &str,
        instruct: Option<&str>,
        reference: Option<&Reference>,
        mut reference_cache: Option<&mut Option<ReferencePromptCache>>,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<Prompt> {
        if self.base != reference.is_some() || (self.base && instruct.is_some()) {
            return Err(invalid(
                "Speech conditioning does not match the selected model.",
            ));
        }
        let ids = self.framed_ids(text)?;
        let mut rows = Vec::new();
        if let Some(instruct) = instruct.filter(|value| !value.is_empty()) {
            let head = self.tokenizer.encode(
                format!("<|im_start|>user\n{instruct}<|im_end|>\n").as_bytes(),
                false,
            )?;
            if head.len() > MAX_CONTEXT {
                return Err(invalid("Speech instruction is too long."));
            }
            rows.extend(self.project_text_batch(&head, cancel)?);
        }
        let role_ids = [ids[0], ids[1], ids[2]];
        let role_start = rows.len();
        let role = reference_cache
            .as_deref()
            .and_then(Option::as_ref)
            .or(self.reference_cache.as_ref())
            .and_then(|cache| cache.role.as_ref())
            .filter(|role| role.ids == role_ids);
        let role_miss = role.is_none();
        if let Some(role) = role {
            // Preserve the cancellation checkpoints of the three-token projection.
            for _ in role_ids {
                cancel()?;
            }
            rows.extend_from_slice(&role.rows);
        } else {
            rows.extend(self.project_text_batch(&role_ids, cancel)?);
        }
        let role_end = rows.len();
        for id in [
            self.specials.nothink,
            self.specials.think_bos,
            self.specials.think_eos,
        ] {
            let mut row = self.tts_pad.clone();
            self.add_codec_row(id, &mut row)?;
            rows.push(row);
        }
        if let Some(reference) = reference {
            if reference.speaker.len() != self.geometry.hidden
                || reference.speaker.iter().any(|value| !value.is_finite())
                || reference.codes.is_empty()
                || reference.codes.len() > MAX_REFERENCE_FRAMES
            {
                return Err(invalid("Invalid speech voice reference."));
            }
            let mut row = self.tts_pad.clone();
            add(&mut row, &reference.speaker)?;
            rows.push(row);
        }
        let mut prefix = self.tts_bos.clone();
        self.add_codec_row(self.specials.pad, &mut prefix)?;
        rows.push(prefix);

        let body = &ids[3..ids.len() - 5];
        let mut cacheable_rows = 0;
        let trailing = if let Some(reference) = reference {
            let (aligned, ref_text_count) =
                self.build_reference_icl(reference, body, reference_cache.as_deref_mut(), cancel)?;
            if role_miss && let Some(cached) = reference_cache.and_then(Option::as_mut) {
                cached.role = Some(RoleProjection {
                    ids: role_ids,
                    rows: rows[role_start..role_end].to_vec(),
                });
            }
            cacheable_rows =
                (rows.len() + ref_text_count.min(aligned.rows.len())).min(MAX_PREFILL_ROWS);
            rows.extend(aligned.rows);
            aligned.trailing
        } else {
            for mut row in self.project_text_batch(body, cancel)? {
                self.add_codec_row(self.specials.pad, &mut row)?;
                rows.push(row);
            }
            let mut eos = self.tts_eos.clone();
            self.add_codec_row(self.specials.pad, &mut eos)?;
            rows.push(eos);
            let mut end = self.tts_pad.clone();
            self.add_codec_row(self.specials.bos, &mut end)?;
            rows.push(end);
            vec![self.tts_pad.clone()]
        };
        if rows.len() >= MAX_CONTEXT {
            return Err(invalid("Speech prompt exceeds its context budget."));
        }
        Ok(Prompt {
            rows,
            trailing,
            cacheable_rows,
        })
    }

    fn forward_into_buffers(
        &self,
        h_a: &mut Vec<f32>,
        h_b: &mut Vec<f32>,
        caches: &mut [LayerKvCache],
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        workspace: &mut DecoderWorkspace,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        h_b.resize(h_a.len(), 0.0);
        for (layer, cache) in self.layers.iter().zip(caches) {
            cancel()?;
            layer.forward_step_into(
                h_a,
                self.geometry.heads,
                self.geometry.kv_heads,
                self.geometry.head_dim,
                self.geometry.rope_theta,
                self.geometry.norm_eps,
                cache,
                self.lora.as_ref(),
                self.threads,
                workspace,
                h_b,
            )?;
            std::mem::swap(h_a, h_b);
        }
        rms_norm_into(h_a, &self.norm, self.geometry.norm_eps, out)
    }

    #[cfg(test)]
    pub(crate) fn generate(
        &mut self,
        text: &str,
        instruct: Option<&str>,
        reference: Option<&Reference>,
        sink: &mut (impl FnMut([i32; TOTAL_CODE_GROUPS]) -> io::Result<()> + ?Sized),
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<()> {
        self.generate_with_observer(
            text,
            instruct,
            reference,
            sink,
            cancel,
            None::<&mut fn(TalkerObservation<'_>) -> io::Result<()>>,
        )
    }

    #[cfg(test)]
    pub(crate) fn generate_observed(
        &mut self,
        text: &str,
        instruct: Option<&str>,
        reference: Option<&Reference>,
        sink: &mut (impl FnMut([i32; TOTAL_CODE_GROUPS]) -> io::Result<()> + ?Sized),
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        observe: &mut (impl FnMut(TalkerObservation<'_>) -> io::Result<()> + ?Sized),
    ) -> io::Result<()> {
        self.generate_with_observer(text, instruct, reference, sink, cancel, Some(observe))
    }

    pub(crate) fn generate_with_observer(
        &mut self,
        text: &str,
        instruct: Option<&str>,
        reference: Option<&Reference>,
        sink: &mut (impl FnMut([i32; TOTAL_CODE_GROUPS]) -> io::Result<()> + ?Sized),
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        observe: Option<&mut (impl FnMut(TalkerObservation<'_>) -> io::Result<()> + ?Sized)>,
    ) -> io::Result<()> {
        // Take the snapshots before prompt construction: every failure, including
        // cancelled projection or sink output, discards all reusable state.
        let mut prefill_cache = self.prefill_cache.take();
        let mut reference_cache = self.reference_cache.take();
        let mut predictor_workspace = self.workspace.take().unwrap_or_default();
        let result = self.generate_inner(
            text,
            instruct,
            reference,
            sink,
            cancel,
            &mut prefill_cache,
            &mut reference_cache,
            &mut predictor_workspace,
            observe,
        );
        predictor_workspace.decoder().clear();
        self.workspace = Some(predictor_workspace);
        if result.is_ok() {
            self.prefill_cache = prefill_cache;
            self.reference_cache = reference_cache;
        }
        result
    }

    fn forward_batch_range(
        &self,
        rows: &[Vec<f32>],
        caches: &mut [LayerKvCache],
        final_ffn_last_only: bool,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        workspace: &mut DecoderWorkspace,
    ) -> io::Result<Vec<f32>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let seq_len = rows.len();
        let hidden = self.geometry.hidden;
        let mut cur = Vec::with_capacity(seq_len * hidden);
        for row in rows {
            cur.extend_from_slice(row);
        }
        let mut next = Vec::with_capacity(cur.len());
        let last_layer = self.layers.len().saturating_sub(1);
        for (layer_idx, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
            cancel()?;
            let slice_ffn = final_ffn_last_only && layer_idx == last_layer;
            layer.forward_batch_reusing(
                &cur,
                seq_len,
                self.geometry.heads,
                self.geometry.kv_heads,
                self.geometry.head_dim,
                self.geometry.rope_theta,
                self.geometry.norm_eps,
                cache,
                self.lora.as_ref(),
                self.threads,
                slice_ffn,
                workspace,
                &mut next,
            )?;
            std::mem::swap(&mut cur, &mut next);
        }
        let last_start = (seq_len - 1) * hidden;
        let mut normed = Vec::with_capacity(hidden);
        rms_norm_into(
            &cur[last_start..],
            &self.norm,
            self.geometry.norm_eps,
            &mut normed,
        )?;
        Ok(normed)
    }

    fn prefill(
        &self,
        prompt: &Prompt,
        snapshot: &mut Option<PrefillCache>,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        workspace: &mut DecoderWorkspace,
    ) -> io::Result<(Vec<LayerKvCache>, Vec<f32>)> {
        cancel()?;
        let prefix = prompt
            .cacheable_rows
            .min(MAX_PREFILL_ROWS)
            .min(
                self.geometry
                    .kv_heads
                    .checked_mul(self.geometry.head_dim)
                    .and_then(|width| {
                        PrefillCache::row_limit(self.geometry.hidden, width, self.layers.len())
                    })
                    .unwrap_or(0),
            )
            .min(prompt.rows.len());
        let restored = snapshot
            .as_ref()
            .filter(|cache| cache.matches(&prompt.rows[..prefix], self.layers.len()))
            .and_then(PrefillCache::restore);
        let reused = restored.is_some();
        if !reused {
            *snapshot = None;
        }
        let (mut caches, cached_hidden) = restored
            .unwrap_or_else(|| (vec![LayerKvCache::default(); self.layers.len()], Vec::new()));
        let hidden = if reused {
            if prefix == prompt.rows.len() {
                cached_hidden
            } else {
                self.forward_batch_range(
                    &prompt.rows[prefix..],
                    &mut caches,
                    true,
                    cancel,
                    workspace,
                )?
            }
        } else if prefix > 0 && prefix < prompt.rows.len() {
            let prefix_hidden = self.forward_batch_range(
                &prompt.rows[..prefix],
                &mut caches,
                true,
                cancel,
                workspace,
            )?;
            *snapshot = PrefillCache::capture(&prompt.rows[..prefix], &caches, &prefix_hidden);
            self.forward_batch_range(&prompt.rows[prefix..], &mut caches, true, cancel, workspace)?
        } else {
            let full_hidden =
                self.forward_batch_range(&prompt.rows, &mut caches, true, cancel, workspace)?;
            if prefix != 0 && prefix == prompt.rows.len() {
                *snapshot = PrefillCache::capture(&prompt.rows[..prefix], &caches, &full_hidden);
            }
            full_hidden
        };
        Ok((caches, hidden))
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Keep ordered serving arithmetic and observer failure inside the existing snapshot transaction."
    )]
    fn generate_inner(
        &self,
        text: &str,
        instruct: Option<&str>,
        reference: Option<&Reference>,
        sink: &mut (impl FnMut([i32; TOTAL_CODE_GROUPS]) -> io::Result<()> + ?Sized),
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        prefill_cache: &mut Option<PrefillCache>,
        reference_cache: &mut Option<ReferencePromptCache>,
        predictor_workspace: &mut PredictorWorkspace,
        mut observe: Option<&mut (impl FnMut(TalkerObservation<'_>) -> io::Result<()> + ?Sized)>,
    ) -> io::Result<()> {
        cancel()?;
        let prompt =
            self.prompt_with_cache(text, instruct, reference, Some(reference_cache), cancel)?;
        if let Some(observe) = observe.as_deref_mut() {
            observe(TalkerObservation::Prompt {
                rows: &prompt.rows,
                trailing: &prompt.trailing,
                cacheable_rows: prompt.cacheable_rows,
            })?;
        }
        let (mut caches, mut hidden) = self.prefill(
            &prompt,
            prefill_cache,
            cancel,
            predictor_workspace.decoder(),
        )?;
        let mut history = Vec::with_capacity(MAX_NEW_TOKENS);
        let mut logits = Vec::with_capacity(self.geometry.vocab);
        // The sampler marks vocabulary entries while applying repetition
        // penalties after the first frame; its workspace is caller-owned.
        let mut scratch = sampling::SamplerScratch::new(self.geometry.vocab);
        // Acoustic frames have independent sessions. Retain only their buffer
        // capacities within this utterance; the frame guard clears all KV and
        // sampler lengths on every return, cancellation and unwind.
        let mut params = if self.base {
            DecoupledSamplingParams::base_clone()
        } else {
            DecoupledSamplingParams::voice_design()
        };
        // Current Base serving keeps the residual codebooks at full top-p.
        params.subtalker_top_p = 1.0;
        let mut h_a = Vec::with_capacity(self.geometry.hidden);
        let mut h_b = Vec::with_capacity(self.geometry.hidden);
        for step in 0..MAX_NEW_TOKENS {
            cancel()?;
            self.head.forward_vec_into(
                &hidden,
                None,
                self.lora_patch(&self.head.name),
                self.threads,
                &mut logits,
            )?;
            if let Some(observe) = observe.as_deref_mut() {
                observe(TalkerObservation::Logits {
                    frame: step,
                    hidden: &hidden,
                    logits: &logits,
                    cache: &caches,
                })?;
            }
            cancel()?;
            let vocab = i32::try_from(self.geometry.vocab)
                .map_err(|_| invalid("Speech vocabulary exceeds sampler limits."))?;
            sampling::suppress(&mut logits, vocab - 1024, vocab, self.specials.eos);
            let subsequence = i64::try_from(step * TOTAL_CODE_GROUPS)
                .map_err(|_| invalid("Speech sampler sequence overflow."))?;
            let token = sampling::sample_top_k_p_with_scratch(
                &mut logits,
                SampleTopKPParams {
                    temperature: params.temperature,
                    top_k: params.top_k,
                    top_p: params.top_p,
                    repetition_penalty: params.repetition_penalty,
                    seed: VOICE_SEED,
                    philox_subseq: subsequence,
                },
                &history,
                &mut scratch,
                None,
            )
            .ok_or_else(|| invalid("Speech semantic sampling failed."))?;
            let token =
                i32::try_from(token).map_err(|_| invalid("Invalid speech semantic token."))?;
            if let Some(observe) = observe.as_deref_mut() {
                observe(TalkerObservation::Decision {
                    frame: step,
                    token,
                    eos: token == self.specials.eos,
                })?;
            }
            if token == self.specials.eos {
                return Ok(());
            }
            let mut observe_predictor = observe.as_deref_mut().map(|observe| {
                move |observation: PredictorObservation<'_>| {
                    observe(TalkerObservation::Predictor {
                        frame: step,
                        observation,
                    })
                }
            });
            let frame = self.predictor.predict_frame_inner(
                &hidden,
                token,
                &self.codec_embedding,
                params,
                VOICE_SEED,
                subsequence,
                self.threads,
                cancel,
                predictor_workspace,
                observe_predictor.as_mut(),
            )?;
            if let Some(observe) = observe.as_deref_mut() {
                observe(TalkerObservation::Frame {
                    frame: step,
                    codes: &frame,
                })?;
            }
            sink(frame)?;
            history.push(token);
            if step + 1 == MAX_NEW_TOKENS {
                break;
            }
            if caches
                .first()
                .is_some_and(|cache| cache.seq_len >= MAX_CONTEXT)
            {
                return Err(invalid(
                    "Speech reached its context limit before a complete end marker.",
                ));
            }
            self.sum_codes_into(&frame, &mut h_a)?;
            let overlay = prompt.trailing.get(step).unwrap_or(&self.tts_pad);
            add(&mut h_a, overlay)?;
            self.forward_into_buffers(
                &mut h_a,
                &mut h_b,
                &mut caches,
                cancel,
                predictor_workspace.decoder(),
                &mut hidden,
            )?;
        }
        Err(invalid(
            "Speech reached its token ceiling before a complete end marker.",
        ))
    }
}

fn align_icl(mut text: Vec<Vec<f32>>, codec: &[Vec<f32>], pad: &[f32]) -> io::Result<Prompt> {
    if codec.is_empty() || pad.is_empty() {
        return Err(invalid("Invalid speech reference alignment."));
    }
    let trailing = if text.len() > codec.len() {
        text.split_off(codec.len())
    } else {
        vec![pad.to_vec()]
    };
    text.resize_with(codec.len(), || pad.to_vec());
    for (row, code) in text.iter_mut().zip(codec) {
        add(row, code)?;
    }
    Ok(Prompt {
        rows: text,
        trailing,
        cacheable_rows: 0,
    })
}

#[cfg(test)]
fn embedding_row(table: &[f32], hidden: usize, id: i32) -> io::Result<&[f32]> {
    let id = usize::try_from(id).map_err(|_| invalid("Negative speech codec token."))?;
    let start = id
        .checked_mul(hidden)
        .ok_or_else(|| invalid("Speech embedding offset overflow."))?;
    let end = start
        .checked_add(hidden)
        .ok_or_else(|| invalid("Speech embedding offset overflow."))?;
    table
        .get(start..end)
        .ok_or_else(|| invalid("Speech codec token is out of range."))
}

fn add(left: &mut [f32], right: &[f32]) -> io::Result<()> {
    if left.len() != right.len() {
        return Err(invalid("Speech embedding dimensions differ."));
    }
    for (left, right) in left.iter_mut().zip(right) {
        *left += right;
    }
    Ok(())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        Geometry, MAX_PREFILL_CACHE_BYTES, MAX_PREFILL_ROWS, PrefillCache, Prompt, REFERENCE_TEXT,
        Reference, Specials, Talker, align_icl, embedding_row,
    };
    use crate::{
        engine::{CodePredictorModel, LinearProjection, QwenDecoderLayer, WeightQuantization},
        tokenizer::Tokenizer,
    };

    pub(crate) fn prompt_fixture(base: bool) -> std::io::Result<Talker> {
        let mut tokenizer = Tokenizer::new();
        tokenizer.finish()?;
        for (text, id) in [
            ("<|im_start|>", 1),
            ("assistant", 2),
            ("\ny", 0),
            ("\n", 3),
            ("x", 4),
            ("<|im_end|>", 5),
            ("user", 6),
            ("i", 7),
            (REFERENCE_TEXT, 8),
        ] {
            tokenizer.add_special(text.as_bytes(), id)?;
        }
        let linear =
            || LinearProjection::new("fixture", 1, 1, WeightQuantization::F32(vec![1.0]), None);
        Ok(Talker {
            geometry: Geometry {
                hidden: 1,
                intermediate: 1,
                layers: 0,
                heads: 1,
                kv_heads: 1,
                head_dim: 2,
                vocab: 10,
                rope_theta: 1_000_000.0,
                norm_eps: 1e-6,
            },
            layers: Vec::new(),
            norm: vec![1.0],
            head: linear()?,
            text_embedding: LinearProjection::new(
                "fixture.text",
                1,
                9,
                WeightQuantization::F32(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                None,
            )?,
            text_fc1: linear()?,
            text_fc2: linear()?,
            codec_embedding: LinearProjection::new(
                "talker.codec_embd.weight",
                1,
                10,
                WeightQuantization::F32(vec![
                    0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0, 8000.0, 9000.0,
                ]),
                None,
            )?,
            predictor: CodePredictorModel {
                hidden_size: 1,
                num_q_heads: 1,
                num_kv_heads: 1,
                head_dim: 2,
                vocab_size: 2,
                num_acoustic_codebooks: 15,
                rope_theta: 1_000_000.0,
                rms_norm_eps: 1e-6,
                mtp_proj: None,
                layers: Vec::new(),
                norm_w: vec![1.0],
                codec_embeddings: (1_u8..=15)
                    .map(|codebook| {
                        LinearProjection::new(
                            &format!("code_pred.codec_embd.{}.weight", codebook - 1),
                            1,
                            2,
                            WeightQuantization::F32(vec![0.0, f32::from(codebook)]),
                            None,
                        )
                    })
                    .collect::<std::io::Result<Vec<_>>>()?,
                lm_heads: Vec::new(),
            },
            tokenizer,
            specials: Specials {
                pad: 0,
                bos: 1,
                eos: 2,
                nothink: 3,
                think_bos: 4,
                think_eos: 5,
                text_pad: 0,
                text_bos: 0,
                text_eos: 0,
            },
            tts_pad: vec![100.0],
            tts_bos: vec![200.0],
            tts_eos: vec![300.0],
            reference_text_rows: Vec::new(),
            threads: 1,
            base,
            prefill_cache: None,
            reference_cache: None,
            workspace: None,
            lora: None,
        })
    }

    fn assert_rows(rows: &[Vec<f32>], expected: &[f32]) {
        assert_eq!(rows.len(), expected.len());
        for (row, expected) in rows.iter().zip(expected) {
            assert_eq!(row.len(), 1);
            assert!(
                (row[0] - expected).abs() < 0.001,
                "unexpected prompt row: {} vs {expected}",
                row[0]
            );
        }
    }

    fn tiny_layer() -> std::io::Result<QwenDecoderLayer> {
        let projection = |name, input, output, values| {
            LinearProjection::new(name, input, output, WeightQuantization::F32(values), None)
        };
        Ok(QwenDecoderLayer {
            attn_norm_w: vec![1.0],
            q_proj: projection("fixture.q", 1, 2, vec![0.3, -0.7])?,
            k_proj: projection("fixture.k", 1, 2, vec![-0.8, 0.4])?,
            v_proj: projection("fixture.v", 1, 2, vec![0.2, 0.6])?,
            o_proj: projection("fixture.o", 2, 1, vec![-0.5, 0.9])?,
            q_norm_w: vec![1.0, 0.7],
            k_norm_w: vec![0.9, 1.2],
            ffn_norm_w: vec![1.1],
            gate_proj: projection("fixture.gate", 1, 2, vec![0.3, -0.9])?,
            up_proj: projection("fixture.up", 1, 2, vec![-0.4, 0.2])?,
            down_proj: projection("fixture.down", 2, 1, vec![0.7, -0.1])?,
        })
    }

    #[test]
    fn prefix_prefill_reuses_real_decoder_state_with_bit_exact_suffixes() -> std::io::Result<()> {
        let mut talker = prompt_fixture(true)?;
        talker.layers = vec![tiny_layer()?];
        let mut prompt = Prompt {
            rows: vec![vec![0.25], vec![-0.6], vec![0.125]],
            trailing: Vec::new(),
            cacheable_rows: 2,
        };
        let mut snapshot = None;
        let mut workspace = super::DecoderWorkspace::default();
        let mut cold_calls = 0;
        let cold = talker.prefill(
            &prompt,
            &mut snapshot,
            &mut || {
                cold_calls += 1;
                Ok(())
            },
            &mut workspace,
        )?;
        let mut warm_calls = 0;
        let warm = talker.prefill(
            &prompt,
            &mut snapshot,
            &mut || {
                warm_calls += 1;
                Ok(())
            },
            &mut workspace,
        )?;
        assert_eq!((cold_calls, warm_calls), (3, 2));
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let assert_state =
            |a: &(Vec<crate::engine::LayerKvCache>, Vec<f32>),
             b: &(Vec<crate::engine::LayerKvCache>, Vec<f32>)| {
                assert_eq!(bits(&a.1), bits(&b.1));
                assert_eq!(a.0.len(), b.0.len());
                for (a, b) in a.0.iter().zip(&b.0) {
                    assert_eq!(a.seq_len, b.seq_len);
                    assert_eq!(a.k, b.k);
                    assert_eq!(a.v, b.v);
                }
            };
        assert_state(&cold, &warm);
        prompt.rows[2][0] = -0.375;
        let edited_suffix =
            talker.prefill(&prompt, &mut snapshot, &mut || Ok(()), &mut workspace)?;
        let edited_cold = talker.prefill(&prompt, &mut None, &mut || Ok(()), &mut workspace)?;
        assert_state(&edited_suffix, &edited_cold);
        prompt.rows[0][0] = 0.5;
        let mut changed_calls = 0;
        let edited_prefix = talker.prefill(
            &prompt,
            &mut snapshot,
            &mut || {
                changed_calls += 1;
                Ok(())
            },
            &mut workspace,
        )?;
        assert_eq!(changed_calls, cold_calls);
        assert_state(
            &edited_prefix,
            &talker.prefill(&prompt, &mut None, &mut || Ok(()), &mut workspace)?,
        );
        Ok(())
    }

    #[test]
    fn prefix_snapshot_checks_bitwise_identity_row_and_byte_caps() {
        assert_eq!(PrefillCache::row_limit(2048, 8 * 128, 28), Some(256));
        assert_eq!(PrefillCache::row_limit(2048, 16 * 128, 28), Some(211));
        assert_eq!(PrefillCache::row_limit(2048, usize::MAX, 28), None);
        let rows = [vec![0.0]];
        let snapshot = PrefillCache::capture(&rows, &[], &[1.0]);
        assert!(
            snapshot
                .as_ref()
                .is_some_and(|cache| cache.matches(&rows, 0))
        );
        assert!(
            snapshot
                .as_ref()
                .is_some_and(|cache| !cache.matches(&[vec![-0.0]], 0))
        );
        assert!(PrefillCache::capture(&vec![vec![0.0]; MAX_PREFILL_ROWS + 1], &[], &[]).is_none());
        assert!(PrefillCache::capture(&[], &[], &[]).is_none());
        assert_eq!(MAX_PREFILL_CACHE_BYTES, 48 * 1024 * 1024);
        let oversized = vec![0.0; 128 / size_of::<f32>()];
        assert!(PrefillCache::capture_with_limit(&rows, &[], &oversized, 128).is_none());
    }

    #[test]
    fn prefix_snapshot_discards_on_cancelled_prompt_layer_and_output() -> std::io::Result<()> {
        let mut talker = prompt_fixture(true)?;
        talker.geometry.vocab = 1026;
        talker.codec_embedding = LinearProjection::new(
            "talker.codec_embd.weight",
            1,
            1026,
            WeightQuantization::F32(vec![0.0; 1026]),
            None,
        )?;
        talker.layers = vec![tiny_layer()?];
        let eos_head = |eos| {
            let mut bias = vec![-1000.0; 1026];
            bias[if eos { 2 } else { 0 }] = 1000.0;
            LinearProjection::new(
                "fixture.semantic",
                1,
                1026,
                WeightQuantization::F32(vec![0.0; 1026]),
                Some(bias),
            )
        };
        talker.head = eos_head(true)?;
        let reference = Reference {
            speaker: vec![6000.0],
            codes: vec![[1; 16]],
        };
        talker.generate("x", None, Some(&reference), &mut |_| Ok(()), &mut || Ok(()))?;
        assert!(talker.prefill_cache.is_some());
        let mut cancelled = || {
            Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "cancelled",
            ))
        };
        assert!(
            talker
                .generate("x", None, Some(&reference), &mut |_| Ok(()), &mut cancelled)
                .is_err()
        );
        assert!(talker.prefill_cache.is_none());
        talker.generate("x", None, Some(&reference), &mut |_| Ok(()), &mut || Ok(()))?;
        // Count prompt cancellation observations independently of layer work,
        // then interrupt the first uncached decoder position after restore.
        let mut prompt_checks = 0;
        let _ = talker.prompt("x", None, Some(&reference), &mut || {
            prompt_checks += 1;
            Ok(())
        })?;
        let mut checks = 0;
        assert!(
            talker
                .generate("x", None, Some(&reference), &mut |_| Ok(()), &mut || {
                    checks += 1;
                    if checks == prompt_checks + 3 {
                        cancelled()
                    } else {
                        Ok(())
                    }
                })
                .is_err()
        );
        assert!(talker.prefill_cache.is_none());
        talker.generate("x", None, Some(&reference), &mut |_| Ok(()), &mut || Ok(()))?;
        talker.head = eos_head(false)?;
        talker.predictor.codec_embeddings = (0..15)
            .map(|g| {
                LinearProjection::new(
                    &format!("code_pred.codec_embd.{g}.weight"),
                    1,
                    2,
                    WeightQuantization::F32(vec![0.0; 2]),
                    None,
                )
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        talker.predictor.lm_heads = (0..15)
            .map(|_| {
                LinearProjection::new(
                    "fixture.acoustic",
                    1,
                    2,
                    WeightQuantization::F32(vec![0.0; 2]),
                    Some(vec![1000.0, -1000.0]),
                )
            })
            .collect::<std::io::Result<_>>()?;
        assert!(
            talker
                .generate(
                    "x",
                    None,
                    Some(&reference),
                    &mut |_| { Err(std::io::Error::other("sink failed")) },
                    &mut || Ok(())
                )
                .is_err()
        );
        assert!(talker.prefill_cache.is_none());
        Ok(())
    }

    fn reference_fixture() -> std::io::Result<Talker> {
        let mut talker = prompt_fixture(false)?;
        talker.geometry.vocab = 1026;
        let mut codec_table = vec![0.0; talker.geometry.vocab];
        // Prompt's final codec BOS produces a positive hidden state. The first
        // emitted frame then produces a negative state, selecting EOS on the
        // second semantic sample after repetition history becomes nonempty.
        codec_table[0] = -3.0;
        codec_table[1] = 2.0;
        talker.codec_embedding = LinearProjection::new(
            "talker.codec_embd.weight",
            1,
            talker.geometry.vocab,
            WeightQuantization::F32(codec_table),
            None,
        )?;
        talker.tts_pad = vec![-1.0];
        let mut head = vec![0.0; talker.geometry.vocab];
        head[0] = 1000.0;
        head[2] = -1000.0;
        talker.head = LinearProjection::new(
            "fixture.semantic",
            1,
            talker.geometry.vocab,
            WeightQuantization::F32(head),
            None,
        )?;
        talker.predictor.codec_embeddings = (0..15)
            .map(|g| {
                LinearProjection::new(
                    &format!("code_pred.codec_embd.{g}.weight"),
                    1,
                    2,
                    WeightQuantization::F32(vec![0.0; 2]),
                    None,
                )
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        talker.predictor.lm_heads = (0..15)
            .map(|_| {
                LinearProjection::new(
                    "fixture.acoustic",
                    1,
                    2,
                    WeightQuantization::F32(vec![0.0; 2]),
                    Some(vec![1000.0, -1000.0]),
                )
            })
            .collect::<std::io::Result<_>>()?;
        Ok(talker)
    }

    #[test]
    fn reference_generation_reuses_vocabulary_workspace_through_second_sample_and_eos()
    -> std::io::Result<()> {
        let mut talker = reference_fixture()?;
        let mut frames = Vec::new();
        talker.generate(
            REFERENCE_TEXT,
            Some("i"),
            None,
            &mut |frame| {
                frames.push(frame);
                Ok(())
            },
            &mut || Ok(()),
        )?;
        assert_eq!(frames, [[0; 16]]);
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Retain one complete ordered miniature graph schedule through both semantic decisions and all fifteen residual codebooks."
    )]
    fn tts_observer_preserves_complete_prompt_logits_caches_codes_and_eos() -> std::io::Result<()> {
        use crate::observation::{PredictorObservation, TalkerObservation};

        let mut talker = reference_fixture()?;
        talker.layers = vec![tiny_layer()?, tiny_layer()?];
        talker.predictor.layers = vec![tiny_layer()?, tiny_layer()?];
        let mut schedule = Vec::new();
        let mut prompt_len = 0;
        let mut frames = Vec::new();
        talker.generate_observed(
            "x",
            Some("i"),
            None,
            &mut |frame| {
                frames.push(frame);
                Ok(())
            },
            &mut || Ok(()),
            &mut |event| {
                match event {
                    TalkerObservation::Prompt {
                        rows,
                        trailing,
                        cacheable_rows,
                    } => {
                        prompt_len = rows.len();
                        assert_eq!(prompt_len, 16);
                        assert_eq!(rows[15], [1.0]);
                        assert_eq!(trailing, [vec![-1.0]]);
                        assert_eq!(cacheable_rows, 0);
                        schedule.push((0, 0));
                    }
                    TalkerObservation::Logits {
                        frame,
                        hidden,
                        logits,
                        cache,
                    } => {
                        assert_eq!(hidden.len(), 1);
                        assert_eq!(logits.len(), 1026);
                        assert!(logits[0] * (if frame == 0 { 1.0 } else { -1.0 }) > 900.0);
                        assert_eq!(logits[2].to_bits(), (-logits[0]).to_bits());
                        assert_eq!(cache.len(), 2);
                        for layer in cache {
                            assert_eq!(layer.seq_len, prompt_len + frame);
                            assert_eq!(layer.k.len(), 2 * layer.seq_len);
                            assert_eq!(layer.v.len(), 2 * layer.seq_len);
                            assert!(
                                layer
                                    .k
                                    .iter()
                                    .chain(&layer.v)
                                    .all(|n| (*n & 0x7c00) != 0x7c00)
                            );
                        }
                        // Reserved-token suppression has not yet replaced raw logits.
                        assert_eq!(logits[1025], 0.0);
                        schedule.push((1, frame));
                    }
                    TalkerObservation::Decision { frame, token, eos } => {
                        assert_eq!(
                            (token, eos),
                            if frame == 0 { (0, false) } else { (2, true) }
                        );
                        schedule.push((2, frame));
                    }
                    TalkerObservation::Predictor { frame, observation } => {
                        assert_eq!(frame, 0);
                        match observation {
                            PredictorObservation::Prefill { cache } => {
                                assert_eq!(cache.len(), 2);
                                assert!(cache.iter().all(|layer| layer.seq_len == 1
                                    && layer.k.len() == 2
                                    && layer.v.len() == 2));
                                schedule.push((3, 0));
                            }
                            PredictorObservation::Logits {
                                codebook,
                                hidden,
                                logits,
                                cache,
                            } => {
                                assert_eq!(hidden.len(), 1);
                                assert_eq!(logits, [1000.0, -1000.0]);
                                assert!(cache.iter().all(|layer| layer.seq_len == codebook + 2
                                    && layer.k.len() == (codebook + 2) * 2
                                    && layer.v.len() == (codebook + 2) * 2));
                                schedule.push((4, codebook));
                            }
                            PredictorObservation::Decision { codebook, token } => {
                                assert_eq!(token, 0);
                                schedule.push((5, codebook));
                            }
                        }
                    }
                    TalkerObservation::Frame { frame, codes } => {
                        assert_eq!((frame, *codes), (0, [0; 16]));
                        schedule.push((6, frame));
                    }
                }
                Ok(())
            },
        )?;
        let mut expected = vec![(0, 0), (1, 0), (2, 0), (3, 0)];
        for codebook in 0..15 {
            expected.extend([(4, codebook), (5, codebook)]);
        }
        expected.extend([(6, 0), (1, 1), (2, 1)]);
        assert_eq!(schedule, expected);
        assert_eq!(frames, [[0; 16]]);
        let mut serving_frames = Vec::new();
        talker.generate(
            "x",
            Some("i"),
            None,
            &mut |frame| {
                serving_frames.push(frame);
                Ok(())
            },
            &mut || Ok(()),
        )?;
        assert_eq!(serving_frames, frames);
        Ok(())
    }

    #[test]
    fn tts_observer_each_graph_boundary_can_refuse_or_unwind_without_partial_completion()
    -> std::io::Result<()> {
        use std::panic::AssertUnwindSafe;

        // Prompt, first raw semantic logits/decision, predictor prefill,
        // fifteen raw-logit/decision pairs, frame, final logits/EOS decision.
        let cases: Vec<(usize, bool)> = (1..=37_usize)
            .flat_map(|stop| [(stop, false), (stop, true)])
            .collect();
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .clamp(1, cases.len());
        let chunk_len = cases.len().div_ceil(workers);
        std::thread::scope(|scope| -> std::io::Result<()> {
            let handles: Vec<_> = cases
                .chunks(chunk_len)
                .map(|chunk| {
                    scope.spawn(move || -> std::io::Result<()> {
                        let mut talker = reference_fixture()?;
                        talker.layers = vec![tiny_layer()?, tiny_layer()?];
                        talker.predictor.layers = vec![tiny_layer()?, tiny_layer()?];
                        for &(stop, unwind) in chunk {
                            let mut seen = 0;
                            let mut delivered = 0;
                            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                                talker.generate_observed(
                                    "x",
                                    Some("i"),
                                    None,
                                    &mut |_| {
                                        delivered += 1;
                                        Ok(())
                                    },
                                    &mut || Ok(()),
                                    &mut |_| {
                                        seen += 1;
                                        if seen == stop {
                                            if unwind {
                                                std::panic::resume_unwind(Box::new(
                                                    "observer refused",
                                                ));
                                            }
                                            return Err(std::io::Error::other("observer refused"));
                                        }
                                        Ok(())
                                    },
                                )
                            }));
                            assert_eq!(seen, stop);
                            assert!(result.map_or(unwind, |result| result.is_err()));
                            assert_eq!(delivered, usize::from(stop > 35));
                            assert!(talker.prefill_cache.is_none());
                            let mut fresh_frames = Vec::new();
                            talker.generate(
                                "x",
                                Some("i"),
                                None,
                                &mut |frame| {
                                    fresh_frames.push(frame);
                                    Ok(())
                                },
                                &mut || Ok(()),
                            )?;
                            assert_eq!(fresh_frames, [[0; 16]]);
                        }
                        Ok(())
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| std::io::Error::other("talker boundary worker panicked"))??;
            }
            Ok(())
        })
    }

    #[test]
    fn tts_observer_refusal_and_unwind_invalidate_prefix_before_fresh_replay() -> std::io::Result<()>
    {
        use std::panic::AssertUnwindSafe;

        let mut talker = prompt_fixture(true)?;
        talker.geometry.vocab = 1026;
        talker.codec_embedding = LinearProjection::new(
            "talker.codec_embd.weight",
            1,
            1026,
            WeightQuantization::F32(vec![0.0; 1026]),
            None,
        )?;
        talker.layers = vec![tiny_layer()?, tiny_layer()?];
        let mut bias = vec![-1000.0; 1026];
        bias[2] = 1000.0;
        talker.head = LinearProjection::new(
            "fixture.semantic",
            1,
            1026,
            WeightQuantization::F32(vec![0.0; 1026]),
            Some(bias),
        )?;
        let reference = Reference {
            speaker: vec![6000.0],
            codes: vec![[1; 16]],
        };
        for stop in 1..=3 {
            for unwind in [false, true] {
                talker.generate("x", None, Some(&reference), &mut |_| Ok(()), &mut || Ok(()))?;
                assert!(talker.prefill_cache.is_some());
                let mut seen = 0;
                let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    talker.generate_observed(
                        "x",
                        None,
                        Some(&reference),
                        &mut |_| Ok(()),
                        &mut || Ok(()),
                        &mut |_| {
                            seen += 1;
                            if seen == stop {
                                if unwind {
                                    std::panic::resume_unwind(Box::new("observer refused"));
                                }
                                return Err(std::io::Error::other("observer refused"));
                            }
                            Ok(())
                        },
                    )
                }));
                assert_eq!(seen, stop);
                assert!(result.map_or(unwind, |result| result.is_err()));
                assert!(talker.prefill_cache.is_none());
            }
        }
        talker.generate("x", None, Some(&reference), &mut |_| Ok(()), &mut || Ok(()))?;
        assert!(talker.prefill_cache.is_some());
        Ok(())
    }

    #[test]
    fn complete_design_prompt_keeps_instruction_role_codec_and_text_order() -> std::io::Result<()> {
        let talker = prompt_fixture(false)?;
        let prompt = talker.prompt("x", Some("i"), None, &mut || Ok(()))?;
        // Independent one-dimensional sentinel vectors identify every prompt slot.
        // Noninteger entries are fixed SiLU(1..=7) observations, not an execution oracle.
        assert_rows(
            &prompt.rows,
            &[
                0.731_058_6,
                5.985_164_6,
                2.857_722_5,
                6.993_623,
                4.966_535_6,
                2.857_722_5,
                0.731_058_6,
                1.761_594,
                2.857_722_5,
                3100.0,
                4100.0,
                5100.0,
                200.0,
                3.928_055,
                300.0,
                1100.0,
            ],
        );
        assert_rows(&prompt.trailing, &[100.0]);
        Ok(())
    }

    #[test]
    fn complete_base_prompt_inserts_speaker_and_keeps_reference_text_suffix() -> std::io::Result<()>
    {
        let talker = prompt_fixture(true)?;
        let mut frame = [1; 16];
        frame[0] = 6;
        let reference = Reference {
            speaker: vec![6000.0],
            codes: vec![frame],
        };
        let prompt = talker.prompt("x", None, Some(&reference), &mut || Ok(()))?;
        assert_rows(
            &prompt.rows,
            &[
                0.731_058_6,
                1.761_594,
                2.857_722_5,
                3100.0,
                4100.0,
                5100.0,
                6100.0,
                200.0,
                1_007.997_3,
                6_123.928,
            ],
        );
        assert_rows(&prompt.trailing, &[300.0]);
        assert!(
            talker
                .prompt("x", Some("i"), Some(&reference), &mut || Ok(()))
                .is_err()
        );
        let cancelled = talker.prompt("x", None, Some(&reference), &mut || {
            Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "cancelled",
            ))
        });
        assert!(cancelled.is_err_and(|error| error.kind() == std::io::ErrorKind::Interrupted));
        Ok(())
    }

    #[test]
    fn icl_alignment_retains_unconsumed_text_and_pads_short_text() -> std::io::Result<()> {
        let long = align_icl(
            vec![vec![1.0], vec![2.0], vec![3.0]],
            &[vec![10.0], vec![20.0]],
            &[100.0],
        )?;
        assert_eq!(long.rows, [vec![11.0], vec![22.0]]);
        assert_eq!(long.trailing, [vec![3.0]]);
        let short = align_icl(vec![vec![1.0]], &[vec![10.0], vec![20.0]], &[100.0])?;
        assert_eq!(short.rows, [vec![11.0], vec![120.0]]);
        assert_eq!(short.trailing, [vec![100.0]]);
        let equal = align_icl(vec![vec![1.0]], &[vec![10.0]], &[100.0])?;
        assert_eq!(equal.trailing, [vec![100.0]]);
        Ok(())
    }

    #[test]
    fn codec_embedding_lookup_rejects_negative_and_out_of_range_codes() {
        assert_eq!(
            embedding_row(&[1.0, 2.0, 3.0, 4.0], 2, 1).ok(),
            Some(&[3.0, 4.0][..])
        );
        assert!(embedding_row(&[1.0, 2.0], 2, -1).is_err());
        assert!(embedding_row(&[1.0, 2.0], 2, 1).is_err());
        assert!(embedding_row(&[1.0], usize::MAX, 2).is_err());
    }

    #[test]
    fn cached_reference_prompt_matches_cold_prompt_bits_and_skips_recomputation()
    -> std::io::Result<()> {
        let mut talker = prompt_fixture(true)?;
        let reference = Reference {
            speaker: vec![6000.0],
            codes: vec![[6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
        };
        let mut cold_polls = 0;
        let cold = talker.prompt("x", None, Some(&reference), &mut || {
            cold_polls += 1;
            Ok(())
        })?;
        assert!(talker.reference_cache.is_none());

        let mut cache_slot = None;
        let _ = talker.prompt_with_cache(
            "x",
            None,
            Some(&reference),
            Some(&mut cache_slot),
            &mut || Ok(()),
        )?;
        assert!(cache_slot.is_some());
        talker.reference_cache = cache_slot;

        let mut warm_polls = 0;
        let warm = talker.prompt("x", None, Some(&reference), &mut || {
            warm_polls += 1;
            Ok(())
        })?;
        assert!(
            warm_polls < cold_polls,
            "warm polls {warm_polls} should be less than cold polls {cold_polls}"
        );
        let row_bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
            rows.iter()
                .map(|r| r.iter().map(|v| v.to_bits()).collect())
                .collect()
        };
        assert_eq!(row_bits(&warm.rows), row_bits(&cold.rows));
        assert_eq!(row_bits(&warm.trailing), row_bits(&cold.trailing));
        assert_eq!(warm.cacheable_rows, cold.cacheable_rows);

        // Changing reference.codes must invalidate the cached codec rows cleanly.
        let reference_changed = Reference {
            speaker: vec![6000.0],
            codes: vec![[7, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
        };
        let mut cache_mut = talker.reference_cache.take();
        let cached = cache_mut.as_ref().ok_or(std::io::ErrorKind::InvalidData)?;
        let text_rows = cached.text_rows.as_ptr();
        let codec_rows = cached.codec_rows.as_ptr();
        assert!(matches!(
            talker.ensure_reference_cache(&reference_changed, &mut cache_mut, &mut || {
                Err(std::io::ErrorKind::Interrupted.into())
            }),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted
        ));
        let cached = cache_mut.as_ref().ok_or(std::io::ErrorKind::InvalidData)?;
        assert_eq!(cached.codes, reference.codes);
        assert_eq!(cached.text_rows.as_ptr(), text_rows);
        assert_eq!(cached.codec_rows.as_ptr(), codec_rows);

        let warm_changed = talker.prompt_with_cache(
            "x",
            None,
            Some(&reference_changed),
            Some(&mut cache_mut),
            &mut || Ok(()),
        )?;
        let cached = cache_mut.as_mut().ok_or(std::io::ErrorKind::InvalidData)?;
        assert_eq!(cached.text_rows.as_ptr(), text_rows);
        let codec_rows = cached.codec_rows.as_ptr();
        cached.text_rows.clear();
        let repaired =
            talker.ensure_reference_cache(&reference_changed, &mut cache_mut, &mut || Ok(()))?;
        assert_eq!(repaired.codec_rows.as_ptr(), codec_rows);
        assert!(!repaired.text_rows.is_empty());

        talker.reference_cache = None;
        let cold_changed = talker.prompt("x", None, Some(&reference_changed), &mut || Ok(()))?;
        assert_eq!(row_bits(&warm_changed.rows), row_bits(&cold_changed.rows));
        assert_eq!(
            row_bits(&warm_changed.trailing),
            row_bits(&cold_changed.trailing)
        );
        assert_eq!(warm_changed.cacheable_rows, cold_changed.cacheable_rows);
        Ok(())
    }

    #[test]
    fn cached_assistant_role_requires_exact_tokens_and_retains_cancellation_polls()
    -> std::io::Result<()> {
        let mut talker = prompt_fixture(true)?;
        let reference = Reference {
            speaker: vec![6000.0],
            codes: vec![[1; super::TOTAL_CODE_GROUPS]],
        };
        let mut cache = None;
        let cold =
            talker.prompt_with_cache("x", None, Some(&reference), Some(&mut cache), &mut || {
                Ok(())
            })?;
        let role = |cache: &Option<super::ReferencePromptCache>| {
            cache
                .as_ref()
                .and_then(|cache| cache.role.as_ref())
                .map(|role| role.ids)
        };
        assert_eq!(role(&cache), Some([1, 2, 3]));

        // Only the assistant header uses this embedding row. Change it after
        // capture so this test can detect a re-run of the text projections.
        let WeightQuantization::F32(text_weights) = &mut talker.text_embedding.weight else {
            return Err(std::io::Error::other("fixture must use F32 text weights"));
        };
        text_weights[2] *= 2.0;
        let mut polls = 0;
        assert!(matches!(
            talker.prompt_with_cache("x", None, Some(&reference), Some(&mut cache), &mut || {
                polls += 1;
                if polls == 3 {
                    Err(std::io::ErrorKind::Interrupted.into())
                } else {
                    Ok(())
                }
            }),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted
        ));
        assert_eq!(role(&cache), Some([1, 2, 3]));
        let warm =
            talker.prompt_with_cache("x", None, Some(&reference), Some(&mut cache), &mut || {
                Ok(())
            })?;
        assert_eq!(warm.rows[1][0].to_bits(), cold.rows[1][0].to_bits());

        // This first body character joins the role newline in the tokenizer.
        // The different third token forces a fresh three-row projection.
        let changed = talker.prompt_with_cache(
            "yx",
            None,
            Some(&reference),
            Some(&mut cache),
            &mut || Ok(()),
        )?;
        assert_eq!(role(&cache), Some([1, 2, 0]));
        let uncached = talker.prompt("yx", None, Some(&reference), &mut || Ok(()))?;
        assert_eq!(changed.rows[1][0].to_bits(), uncached.rows[1][0].to_bits());
        assert_ne!(changed.rows[1][0].to_bits(), cold.rows[1][0].to_bits());
        Ok(())
    }

    struct TempGguf(std::path::PathBuf);
    impl Drop for TempGguf {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn make_q4_k_matrix(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
        let blocks_per_row = in_dim / 256;
        let mut bytes = Vec::with_capacity(out_dim * blocks_per_row * 144);
        for row in 0..out_dim {
            for blk in 0..blocks_per_row {
                let d = 0.01_f32 * f32::from(u8::try_from((seed + row + blk) % 7 + 1).unwrap_or(1));
                let dmin = 0.003_f32
                    * f32::from(u8::try_from((seed + row * 3 + blk) % 5 + 1).unwrap_or(1));
                bytes.extend_from_slice(&bonsai_ternary::float_to_half(d).to_le_bytes());
                bytes.extend_from_slice(&bonsai_ternary::float_to_half(dmin).to_le_bytes());
                for i in 0..12 {
                    bytes.push(
                        u8::try_from((seed * 13 + row * 7 + blk * 11 + i * 17) % 251).unwrap_or(0),
                    );
                }
                for i in 0..128 {
                    bytes.push(
                        u8::try_from((seed * 31 + row * 19 + blk * 23 + i * 37) % 256).unwrap_or(0),
                    );
                }
            }
        }
        bytes
    }

    fn make_q6_k_matrix(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
        let blocks_per_row = in_dim / 256;
        let mut bytes = Vec::with_capacity(out_dim * blocks_per_row * 210);
        for row in 0..out_dim {
            for blk in 0..blocks_per_row {
                for i in 0..128 {
                    bytes.push(
                        u8::try_from((seed * 29 + row * 13 + blk * 17 + i * 23) % 256).unwrap_or(0),
                    );
                }
                for i in 0..64 {
                    bytes.push(
                        u8::try_from((seed * 19 + row * 7 + blk * 11 + i * 31) % 256).unwrap_or(0),
                    );
                }
                for i in 0..16 {
                    let s = i8::try_from(
                        i16::try_from((seed * 11 + row * 5 + blk * 3 + i * 19) % 127).unwrap_or(0)
                            - 63,
                    )
                    .unwrap_or(0);
                    bytes.push(s.cast_unsigned());
                }
                let d = 0.01_f32 * f32::from(u8::try_from((seed + row + blk) % 7 + 1).unwrap_or(1));
                bytes.extend_from_slice(&bonsai_ternary::float_to_half(d).to_le_bytes());
            }
        }
        bytes
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Builds one complete self-contained Q4_K GGUF fixture to exercise every Talker and CodePredictor projection."
    )]
    #[test]
    fn load_repacks_all_talker_and_predictor_projections_without_touching_embeddings()
    -> std::io::Result<()> {
        use std::io::Write as _;

        enum MetaVal<'a> {
            Str(&'a str),
            U32(u32),
            F32(f32),
        }

        let push_str = |buf: &mut Vec<u8>, s: &str| -> std::io::Result<()> {
            buf.extend_from_slice(
                &u64::try_from(s.len())
                    .map_err(std::io::Error::other)?
                    .to_le_bytes(),
            );
            buf.extend_from_slice(s.as_bytes());
            Ok(())
        };

        let meta: &[(&str, MetaVal<'_>)] = &[
            ("qwen3-tts.model_type", MetaVal::Str("voice_design")),
            ("qwen3-tts.num_code_groups", MetaVal::U32(16)),
            ("qwen3-tts.talker.embedding_length", MetaVal::U32(256)),
            ("qwen3-tts.talker.feed_forward_length", MetaVal::U32(256)),
            ("qwen3-tts.talker.block_count", MetaVal::U32(1)),
            ("qwen3-tts.talker.attention.head_count", MetaVal::U32(2)),
            ("qwen3-tts.talker.attention.head_count_kv", MetaVal::U32(2)),
            ("qwen3-tts.talker.attention.key_length", MetaVal::U32(128)),
            ("qwen3-tts.talker.vocab_size", MetaVal::U32(1032)),
            ("qwen3-tts.talker.rope.freq_base", MetaVal::F32(1_000_000.0)),
            (
                "qwen3-tts.talker.attention.layer_norm_rms_epsilon",
                MetaVal::F32(1e-6),
            ),
            ("qwen3-tts.talker.text_vocab_size", MetaVal::U32(8)),
            ("qwen3-tts.code_pred.embedding_length", MetaVal::U32(512)),
            ("qwen3-tts.code_pred.feed_forward_length", MetaVal::U32(512)),
            ("qwen3-tts.code_pred.block_count", MetaVal::U32(1)),
            ("qwen3-tts.code_pred.attention.head_count", MetaVal::U32(4)),
            (
                "qwen3-tts.code_pred.attention.head_count_kv",
                MetaVal::U32(4),
            ),
            (
                "qwen3-tts.code_pred.attention.key_length",
                MetaVal::U32(128),
            ),
            ("qwen3-tts.code_pred.vocab_size", MetaVal::U32(8)),
            (
                "qwen3-tts.code_pred.rope.freq_base",
                MetaVal::F32(1_000_000.0),
            ),
            (
                "qwen3-tts.code_pred.attention.layer_norm_rms_epsilon",
                MetaVal::F32(1e-6),
            ),
            ("qwen3-tts.codec.pad_id", MetaVal::U32(0)),
            ("qwen3-tts.codec.bos_id", MetaVal::U32(1)),
            ("qwen3-tts.codec.eos_id", MetaVal::U32(2)),
            ("qwen3-tts.codec.nothink_id", MetaVal::U32(3)),
            ("qwen3-tts.codec.think_bos_id", MetaVal::U32(4)),
            ("qwen3-tts.codec.think_eos_id", MetaVal::U32(5)),
            ("qwen3-tts.text.tts_pad_id", MetaVal::U32(0)),
            ("qwen3-tts.text.tts_bos_id", MetaVal::U32(1)),
            ("qwen3-tts.text.tts_eos_id", MetaVal::U32(2)),
        ];

        struct TensorSpec {
            name: String,
            shape: Vec<u64>,
            kind: u32,
            data: Vec<u8>,
        }
        let mut specs = Vec::new();
        let mut seed = 1_usize;
        let q4_spec = |name: String, in_dim: usize, out_dim: usize, seed: &mut usize| {
            let data = make_q4_k_matrix(in_dim, out_dim, *seed);
            *seed += 1;
            TensorSpec {
                name,
                shape: vec![
                    u64::try_from(in_dim).unwrap_or(0),
                    u64::try_from(out_dim).unwrap_or(0),
                ],
                kind: 12,
                data,
            }
        };
        let q6_spec = |name: String, in_dim: usize, out_dim: usize, seed: &mut usize| {
            let data = make_q6_k_matrix(in_dim, out_dim, *seed);
            *seed += 1;
            TensorSpec {
                name,
                shape: vec![
                    u64::try_from(in_dim).unwrap_or(0),
                    u64::try_from(out_dim).unwrap_or(0),
                ],
                kind: 14,
                data,
            }
        };
        let f32_spec = |name: String, len: usize, fill: f32| {
            let mut data = Vec::with_capacity(len * 4);
            for i in 0..len {
                let v = fill + f32::from(u8::try_from(i % 7).unwrap_or(0)) * 0.01;
                data.extend_from_slice(&v.to_le_bytes());
            }
            TensorSpec {
                name,
                shape: vec![u64::try_from(len).unwrap_or(0)],
                kind: 0,
                data,
            }
        };

        specs.push(q4_spec(
            "talker.text_embd.weight".to_owned(),
            256,
            8,
            &mut seed,
        ));
        specs.push(q4_spec(
            "talker.text_proj.fc1.weight".to_owned(),
            256,
            256,
            &mut seed,
        ));
        specs.push(f32_spec("talker.text_proj.fc1.bias".to_owned(), 256, 0.01));
        specs.push(q4_spec(
            "talker.text_proj.fc2.weight".to_owned(),
            256,
            256,
            &mut seed,
        ));
        specs.push(f32_spec("talker.text_proj.fc2.bias".to_owned(), 256, -0.02));
        specs.push(q4_spec(
            "talker.codec_embd.weight".to_owned(),
            256,
            1032,
            &mut seed,
        ));
        specs.push(q6_spec(
            "talker.codec_head.weight".to_owned(),
            256,
            1032,
            &mut seed,
        ));
        specs.push(f32_spec("talker.output_norm.weight".to_owned(), 256, 1.0));
        specs.push(q4_spec(
            "code_pred.mtp_proj.weight".to_owned(),
            256,
            512,
            &mut seed,
        ));
        specs.push(f32_spec("code_pred.mtp_proj.bias".to_owned(), 512, 0.02));
        specs.push(f32_spec(
            "code_pred.output_norm.weight".to_owned(),
            512,
            1.0,
        ));
        for suffix in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            if suffix == "ffn_down" {
                specs.push(q6_spec(
                    format!("talker.blk.0.{suffix}.weight"),
                    256,
                    256,
                    &mut seed,
                ));
            } else {
                specs.push(q4_spec(
                    format!("talker.blk.0.{suffix}.weight"),
                    256,
                    256,
                    &mut seed,
                ));
            }
            if suffix == "attn_v" {
                specs.push(q6_spec(
                    format!("code_pred.blk.0.{suffix}.weight"),
                    512,
                    512,
                    &mut seed,
                ));
            } else {
                specs.push(q4_spec(
                    format!("code_pred.blk.0.{suffix}.weight"),
                    512,
                    512,
                    &mut seed,
                ));
            }
        }
        specs.push(f32_spec(
            "talker.blk.0.attn_norm.weight".to_owned(),
            256,
            1.0,
        ));
        specs.push(f32_spec(
            "talker.blk.0.ffn_norm.weight".to_owned(),
            256,
            1.0,
        ));
        specs.push(f32_spec(
            "talker.blk.0.attn_q_norm.weight".to_owned(),
            128,
            1.0,
        ));
        specs.push(f32_spec(
            "talker.blk.0.attn_k_norm.weight".to_owned(),
            128,
            1.0,
        ));
        specs.push(f32_spec(
            "code_pred.blk.0.attn_norm.weight".to_owned(),
            512,
            1.0,
        ));
        specs.push(f32_spec(
            "code_pred.blk.0.ffn_norm.weight".to_owned(),
            512,
            1.0,
        ));
        specs.push(f32_spec(
            "code_pred.blk.0.attn_q_norm.weight".to_owned(),
            128,
            1.0,
        ));
        specs.push(f32_spec(
            "code_pred.blk.0.attn_k_norm.weight".to_owned(),
            128,
            1.0,
        ));
        for cb in 0..15_usize {
            specs.push(q4_spec(
                format!("code_pred.codec_embd.{cb}.weight"),
                256,
                8,
                &mut seed,
            ));
            specs.push(q4_spec(
                format!("code_pred.lm_head.{cb}.weight"),
                512,
                8,
                &mut seed,
            ));
        }

        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(
            &u64::try_from(specs.len())
                .map_err(std::io::Error::other)?
                .to_le_bytes(),
        );
        bytes.extend_from_slice(
            &u64::try_from(meta.len())
                .map_err(std::io::Error::other)?
                .to_le_bytes(),
        );
        for (key, val) in meta {
            push_str(&mut bytes, key)?;
            match val {
                MetaVal::Str(s) => {
                    bytes.extend_from_slice(&8_u32.to_le_bytes());
                    push_str(&mut bytes, s)?;
                }
                MetaVal::U32(v) => {
                    bytes.extend_from_slice(&4_u32.to_le_bytes());
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                MetaVal::F32(v) => {
                    bytes.extend_from_slice(&6_u32.to_le_bytes());
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let mut payload = Vec::new();
        for spec in &specs {
            let offset = u64::try_from(payload.len()).map_err(std::io::Error::other)?;
            push_str(&mut bytes, &spec.name)?;
            bytes.extend_from_slice(
                &u32::try_from(spec.shape.len())
                    .map_err(std::io::Error::other)?
                    .to_le_bytes(),
            );
            for dim in &spec.shape {
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(&spec.kind.to_le_bytes());
            bytes.extend_from_slice(&offset.to_le_bytes());
            payload.extend_from_slice(&spec.data);
            payload.resize(payload.len().next_multiple_of(32), 0);
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend_from_slice(&payload);

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(std::io::Error::other)?
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "Bonsai-TalkerRepack-{}-{nonce}.gguf",
            std::process::id()
        ));
        let fixture = TempGguf(path);
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&fixture.0)?
            .write_all(&bytes)?;

        let weights = crate::weights::Weights::open(&fixture.0)?;
        let mut tokenizer = Tokenizer::new();
        tokenizer.finish()?;
        let talker = Talker::load(&weights, tokenizer, 2)?;

        let has_dotprod = bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect().dotprod;
        let is_repacked_q4 = |proj: &LinearProjection| {
            matches!(proj.weight, WeightQuantization::RepackedQ4K8 { .. })
        };
        let is_repacked_q6 = |proj: &LinearProjection| {
            matches!(proj.weight, WeightQuantization::RepackedQ6K8 { .. })
        };
        let is_repacked = |proj: &LinearProjection| is_repacked_q4(proj) || is_repacked_q6(proj);

        assert!(!is_repacked(&talker.text_embedding));
        assert!(!is_repacked(&talker.codec_embedding));
        for embd in &talker.predictor.codec_embeddings {
            assert!(!is_repacked(embd));
        }

        // Verify embedding row lookups still succeed on un-repacked tables.
        let mut emb_row = vec![0.0_f32; 256];
        talker.text_embedding.row_into(3, &mut emb_row)?;
        talker.codec_embedding.add_row_into(7, &mut emb_row)?;
        talker.predictor.codec_embeddings[0].add_row_into(2, &mut emb_row)?;

        if has_dotprod {
            assert!(is_repacked_q4(&talker.text_fc1));
            assert!(is_repacked_q4(&talker.text_fc2));
            assert!(is_repacked_q6(&talker.head));
            let mtp = talker
                .predictor
                .mtp_proj
                .as_ref()
                .ok_or_else(|| std::io::Error::other("missing mtp_proj"))?;
            assert!(is_repacked_q4(mtp));
            for proj in [
                &talker.layers[0].q_proj,
                &talker.layers[0].k_proj,
                &talker.layers[0].v_proj,
                &talker.layers[0].o_proj,
                &talker.layers[0].gate_proj,
                &talker.layers[0].up_proj,
                &talker.predictor.layers[0].q_proj,
                &talker.predictor.layers[0].k_proj,
                &talker.predictor.layers[0].o_proj,
                &talker.predictor.layers[0].gate_proj,
                &talker.predictor.layers[0].up_proj,
                &talker.predictor.layers[0].down_proj,
            ] {
                assert!(
                    is_repacked_q4(proj),
                    "expected repacked Q4_K for {}",
                    proj.name
                );
            }
            for proj in [
                &talker.layers[0].down_proj,
                &talker.predictor.layers[0].v_proj,
            ] {
                assert!(
                    is_repacked_q6(proj),
                    "expected repacked Q6_K for {}",
                    proj.name
                );
            }
            for head in &talker.predictor.lm_heads {
                assert!(
                    is_repacked_q4(head),
                    "expected repacked Q4_K for {}",
                    head.name
                );
            }
        }

        // Verify 0-ULP parity of every repacked projection vs raw Q4_K / Q6_K weights.
        let x256: Vec<f32> = (0..256)
            .map(|i| f32::from(i16::try_from((i * 11) % 37).unwrap_or(0) - 18) * 0.05)
            .collect();
        let x512: Vec<f32> = (0..512)
            .map(|i| f32::from(i16::try_from((i * 7) % 41).unwrap_or(0) - 20) * 0.04)
            .collect();

        let assert_proj_parity = |repacked: &LinearProjection,
                                  raw_name: &str,
                                  in_d: usize,
                                  out_d: usize,
                                  x: &[f32],
                                  has_bias: bool|
         -> std::io::Result<()> {
            let mut raw = weights.projection(raw_name, in_d, out_d)?;
            if has_bias {
                raw.bias = repacked.bias.clone();
            }
            let got = repacked.forward_vec_parallel(x, None, 2)?;
            let want = raw.forward_vec_parallel(x, None, 2)?;
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "projection {raw_name} parity mismatch: got={a} want={b}"
                );
            }
            Ok(())
        };

        assert_proj_parity(
            &talker.head,
            "talker.codec_head.weight",
            256,
            1032,
            &x256,
            false,
        )?;
        assert_proj_parity(
            &talker.text_fc1,
            "talker.text_proj.fc1.weight",
            256,
            256,
            &x256,
            true,
        )?;
        assert_proj_parity(
            &talker.text_fc2,
            "talker.text_proj.fc2.weight",
            256,
            256,
            &x256,
            true,
        )?;
        if let Some(mtp) = &talker.predictor.mtp_proj {
            assert_proj_parity(mtp, "code_pred.mtp_proj.weight", 256, 512, &x256, true)?;
        }
        for (proj, suffix) in [
            (&talker.layers[0].q_proj, "attn_q"),
            (&talker.layers[0].k_proj, "attn_k"),
            (&talker.layers[0].v_proj, "attn_v"),
            (&talker.layers[0].o_proj, "attn_output"),
            (&talker.layers[0].gate_proj, "ffn_gate"),
            (&talker.layers[0].up_proj, "ffn_up"),
            (&talker.layers[0].down_proj, "ffn_down"),
        ] {
            assert_proj_parity(
                proj,
                &format!("talker.blk.0.{suffix}.weight"),
                256,
                256,
                &x256,
                false,
            )?;
        }
        for (cb, head) in talker.predictor.lm_heads.iter().enumerate() {
            assert_proj_parity(
                head,
                &format!("code_pred.lm_head.{cb}.weight"),
                512,
                8,
                &x512,
                false,
            )?;
        }
        assert_proj_parity(
            &talker.predictor.layers[0].v_proj,
            "code_pred.blk.0.attn_v.weight",
            512,
            512,
            &x512,
            false,
        )?;
        Ok(())
    }

    #[test]
    fn prefill_exact_prefix_hit_preserves_cached_hidden_state() -> std::io::Result<()> {
        let talker = reference_fixture()?;
        let prompt = Prompt {
            rows: vec![vec![0.5; talker.geometry.hidden]; 3],
            trailing: vec![vec![0.1; talker.geometry.hidden]],
            cacheable_rows: 3,
        };
        let mut snapshot = None;
        let mut workspace = super::DecoderWorkspace::default();
        let (caches_first, hidden_first) =
            talker.prefill(&prompt, &mut snapshot, &mut || Ok(()), &mut workspace)?;
        assert!(snapshot.is_some());
        assert_eq!(hidden_first.len(), talker.geometry.hidden);

        let (caches_second, hidden_second) =
            talker.prefill(&prompt, &mut snapshot, &mut || Ok(()), &mut workspace)?;
        assert_eq!(hidden_second, hidden_first);
        assert_eq!(caches_second.len(), caches_first.len());

        // Partial-prefix hit (reused && prefix < prompt.rows.len()) must match a cold prefill.
        let mut partial_snap = None;
        let short_prefix = Prompt {
            rows: prompt.rows[..2].to_vec(),
            trailing: vec![vec![0.2; talker.geometry.hidden]],
            cacheable_rows: 2,
        };
        let _ = talker.prefill(
            &short_prefix,
            &mut partial_snap,
            &mut || Ok(()),
            &mut workspace,
        )?;
        let extended = Prompt {
            rows: prompt.rows.clone(),
            trailing: prompt.trailing.clone(),
            cacheable_rows: 2,
        };
        let (reused_caches, reused_hidden) =
            talker.prefill(&extended, &mut partial_snap, &mut || Ok(()), &mut workspace)?;
        assert_eq!(reused_hidden, hidden_first);
        assert_eq!(reused_caches.len(), caches_first.len());
        Ok(())
    }

    #[test]
    fn talker_wires_lora_into_step_and_batch_prefill_with_zero_scale_bypass() -> std::io::Result<()>
    {
        use crate::engine::{LoraProjectionPatch, TalkerLoraAdapter};
        use std::collections::HashMap;

        let mut talker = prompt_fixture(true)?;
        let mut layer = tiny_layer()?;
        layer.q_proj.name = "talker.blk.0.attn_q.weight".into();
        layer.o_proj.name = "talker.blk.0.attn_output.weight".into();
        talker.layers = vec![layer];

        let make_adapter = |scale: f32, sparse: bool| -> std::io::Result<TalkerLoraAdapter> {
            let patch = if sparse {
                LoraProjectionPatch::sparse_rank1(
                    2,
                    1,
                    1.0,
                    scale,
                    vec![0, 1],
                    vec![0.4, -0.3],
                    vec![0.8],
                )?
            } else {
                LoraProjectionPatch::dense(2, 1, 1, 1.0, scale, vec![0.4, -0.3], vec![0.8])?
            };
            let mut patches = HashMap::new();
            patches.insert("talker.blk.0.attn_output.weight".into(), patch);
            TalkerLoraAdapter::new("talker-test", patches)
        };

        let prompt = Prompt {
            rows: vec![vec![0.25], vec![-0.5]],
            trailing: Vec::new(),
            cacheable_rows: 0,
        };
        let mut ws = super::DecoderWorkspace::default();
        let (_, base_batch) = talker.prefill(&prompt, &mut None, &mut || Ok(()), &mut ws)?;

        let mut step_caches = vec![crate::engine::LayerKvCache::default(); 1];
        let mut h_a = vec![0.25];
        let mut h_b = Vec::new();
        let mut base_step = Vec::new();
        talker.forward_into_buffers(
            &mut h_a,
            &mut h_b,
            &mut step_caches,
            &mut || Ok(()),
            &mut ws,
            &mut base_step,
        )?;

        // Zero scale is bit-exact bypass.
        talker.set_lora(Some(make_adapter(0.0, true)?))?;
        let (_, zero_batch) = talker.prefill(&prompt, &mut None, &mut || Ok(()), &mut ws)?;
        assert_eq!(
            base_batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            zero_batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );

        // Active dense vs sparse parity on batch prefill and single step.
        talker.set_lora(Some(make_adapter(1.0, false)?))?;
        let (_, dense_batch) = talker.prefill(&prompt, &mut None, &mut || Ok(()), &mut ws)?;
        let mut dense_caches = vec![crate::engine::LayerKvCache::default(); 1];
        h_a = vec![0.25];
        let mut dense_step = Vec::new();
        talker.forward_into_buffers(
            &mut h_a,
            &mut h_b,
            &mut dense_caches,
            &mut || Ok(()),
            &mut ws,
            &mut dense_step,
        )?;

        talker.set_lora(Some(make_adapter(1.0, true)?))?;
        let (_, sparse_batch) = talker.prefill(&prompt, &mut None, &mut || Ok(()), &mut ws)?;
        let mut sparse_caches = vec![crate::engine::LayerKvCache::default(); 1];
        h_a = vec![0.25];
        let mut sparse_step = Vec::new();
        talker.forward_into_buffers(
            &mut h_a,
            &mut h_b,
            &mut sparse_caches,
            &mut || Ok(()),
            &mut ws,
            &mut sparse_step,
        )?;

        assert_eq!(dense_batch, sparse_batch);
        assert_eq!(dense_step, sparse_step);
        assert_ne!(dense_batch, base_batch);
        assert_ne!(dense_step, base_step);
        Ok(())
    }

    #[test]
    fn talker_set_lora_recomputes_text_projections_on_toggle_and_is_atomic_on_error()
    -> std::io::Result<()> {
        use crate::engine::{LoraProjectionPatch, TalkerLoraAdapter};
        use std::collections::HashMap;

        let mut talker = prompt_fixture(true)?;
        talker.text_fc1.name = "talker.text_proj.fc1.weight".into();
        talker.text_fc2.name = "talker.text_proj.fc2.weight".into();
        talker.specials.text_pad = 1;
        talker.specials.text_bos = 2;
        talker.specials.text_eos = 3;
        let base_pad = talker.project_text(talker.specials.text_pad)?;
        let base_bos = talker.project_text(talker.specials.text_bos)?;
        let base_eos = talker.project_text(talker.specials.text_eos)?;
        let base_ref = talker.project_reference_text_rows(&mut || Ok(()))?;
        talker.tts_pad.clone_from(&base_pad);
        talker.tts_bos.clone_from(&base_bos);
        talker.tts_eos.clone_from(&base_eos);
        talker.reference_text_rows.clone_from(&base_ref);

        let make_fc1 = |id: &str,
                        in_dim: usize,
                        delta: f32|
         -> std::io::Result<TalkerLoraAdapter> {
            let patch =
                LoraProjectionPatch::dense(in_dim, 1, 1, 1.0, 1.0, vec![delta; in_dim], vec![0.5])?;
            let mut patches = HashMap::new();
            patches.insert("talker.text_proj.fc1.weight".into(), patch);
            TalkerLoraAdapter::new(id, patches)
        };

        talker.set_lora(Some(make_fc1("fc1-active", 1, 0.75)?))?;
        let patched_pad = talker.tts_pad.clone();
        let patched_bos = talker.tts_bos.clone();
        let patched_eos = talker.tts_eos.clone();
        let patched_ref = talker.reference_text_rows.clone();
        assert_ne!(patched_pad, base_pad);
        assert_ne!(patched_bos, base_bos);
        assert_ne!(patched_eos, base_eos);
        assert_ne!(patched_ref, base_ref);

        // Populate prefill_cache to verify a failed set_lora leaves caches and state untouched.
        let prompt = Prompt {
            rows: vec![vec![0.25]],
            trailing: Vec::new(),
            cacheable_rows: 1,
        };
        let mut ws = super::DecoderWorkspace::default();
        let mut cache_slot = None;
        let _ = talker.prefill(&prompt, &mut cache_slot, &mut || Ok(()), &mut ws)?;
        assert!(cache_slot.is_some());
        talker.prefill_cache = cache_slot;

        // Shape-mismatched fc1 patch fails before mutating existing LoRA, projections, or caches.
        let bad = make_fc1("fc1-bad", 2, 0.25)?;
        assert!(talker.set_lora(Some(bad)).is_err());
        assert_eq!(
            talker.lora.as_ref().map(|adapter| adapter.name.as_str()),
            Some("fc1-active")
        );
        assert!(talker.prefill_cache.is_some());
        assert_eq!(
            talker
                .tts_pad
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            patched_pad.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        assert_eq!(
            talker
                .tts_bos
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            patched_bos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        assert_eq!(
            talker
                .tts_eos
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            patched_eos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        assert_eq!(talker.reference_text_rows, patched_ref);

        // Clearing LoRA back to None restores bit-exact baseline projections.
        talker.set_lora(None)?;
        assert!(talker.lora.is_none());
        assert!(talker.prefill_cache.is_none());
        assert_eq!(
            talker
                .tts_pad
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            base_pad.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        assert_eq!(
            talker
                .tts_bos
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            base_bos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        assert_eq!(
            talker
                .tts_eos
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            base_eos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        assert_eq!(talker.reference_text_rows, base_ref);
        Ok(())
    }

    #[test]
    fn talker_set_lora_rejects_unknown_site_and_mismatched_dimensions_without_mutation()
    -> std::io::Result<()> {
        use crate::engine::{LoraProjectionPatch, TalkerLoraAdapter};
        use std::collections::HashMap;

        let mut talker = prompt_fixture(true)?;
        let mut layer = tiny_layer()?;
        layer.o_proj.name = "talker.blk.0.attn_output.weight".into();
        talker.layers = vec![layer];

        let valid_patch =
            LoraProjectionPatch::dense(2, 1, 1, 1.0, 1.0, vec![0.4, -0.3], vec![0.8])?;
        let mut valid_patches = HashMap::new();
        valid_patches.insert("talker.blk.0.attn_output.weight".into(), valid_patch);
        talker.set_lora(Some(TalkerLoraAdapter::new("valid-site", valid_patches)?))?;

        let unknown_patch =
            LoraProjectionPatch::dense(2, 1, 1, 1.0, 1.0, vec![0.1, 0.2], vec![0.3])?;
        let mut unknown_patches = HashMap::new();
        unknown_patches.insert("talker.blk.0.attn_typo.weight".into(), unknown_patch);
        let unknown_adapter = TalkerLoraAdapter::new("unknown-site", unknown_patches)?;
        assert!(talker.set_lora(Some(unknown_adapter)).is_err());
        assert_eq!(
            talker.lora.as_ref().map(|adapter| adapter.name.as_str()),
            Some("valid-site")
        );

        let mismatched_patch =
            LoraProjectionPatch::dense(3, 1, 1, 1.0, 1.0, vec![0.1, 0.2, 0.3], vec![0.3])?;
        let mut mismatched_patches = HashMap::new();
        mismatched_patches.insert("talker.blk.0.attn_output.weight".into(), mismatched_patch);
        let mismatched_adapter = TalkerLoraAdapter::new("mismatched-dims", mismatched_patches)?;
        assert!(talker.set_lora(Some(mismatched_adapter)).is_err());
        assert_eq!(
            talker.lora.as_ref().map(|adapter| adapter.name.as_str()),
            Some("valid-site")
        );
        Ok(())
    }
}
