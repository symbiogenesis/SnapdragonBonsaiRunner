//! Decode admitted source-bound tensor ranges into the independent Rust decoder.

use super::{AsrGgufIndex, invalid};
use crate::decoder::{Block, CachePrecision, Config, Model, Projection, WeightBytes};
use std::io::{self, Read, Seek, SeekFrom};

pub(super) trait BlockLoader {
    fn vector(&mut self, name: &str) -> io::Result<Vec<f32>>;
    fn projection(&mut self, name: &str) -> io::Result<Projection>;
}

pub(super) struct CancellableLoader<'a, 'b, R: ?Sized, C: ?Sized> {
    loader: &'a mut Loader<'b, R>,
    cancel: &'a mut C,
}

impl<'a, 'b, R: ?Sized, C: ?Sized> CancellableLoader<'a, 'b, R, C> {
    pub(super) const fn new(loader: &'a mut Loader<'b, R>, cancel: &'a mut C) -> Self {
        Self { loader, cancel }
    }
}

impl<R: Read + Seek + ?Sized, C: FnMut() -> bool + ?Sized> BlockLoader
    for CancellableLoader<'_, '_, R, C>
{
    fn vector(&mut self, name: &str) -> io::Result<Vec<f32>> {
        self.loader.vector(name, self.cancel)
    }

    fn projection(&mut self, name: &str) -> io::Result<Projection> {
        self.loader.projection(name, self.cancel)
    }
}

pub(super) fn decode_f16_bytes_into(bytes: &[u8], values: &mut Vec<f32>) -> io::Result<()> {
    let (chunks8, tail) = bytes.as_chunks::<16>();
    for raw_chunk in chunks8 {
        let pairs = raw_chunk.as_chunks::<2>().0;
        let bits: [u16; 8] = std::array::from_fn(|idx| u16::from_le_bytes(pairs[idx]));
        let [lo, hi] = bonsai_neon_dot::widen_f16_eight(&bits);
        for value in lo.into_iter().chain(hi) {
            if !value.is_finite() {
                return Err(invalid());
            }
            values.push(value);
        }
    }
    for &raw in tail.as_chunks::<2>().0 {
        values.push(decode_f16(u16::from_le_bytes(raw))?);
    }
    Ok(())
}

fn projection_dims_entry(tensor: &super::TensorEntry) -> io::Result<(usize, usize, u32)> {
    let input = usize::try_from(tensor.shape[0]).map_err(|_| invalid())?;
    // GGML fills omitted trailing dimensions with one. The common model
    // catalog admits that convention, so loading must preserve it too.
    let output =
        usize::try_from(tensor.shape.get(1).copied().unwrap_or(1)).map_err(|_| invalid())?;
    if tensor.shape.iter().skip(2).any(|axis| *axis != 1) {
        return Err(invalid());
    }
    Ok((input, output, tensor.kind))
}

#[cfg(all(windows, feature = "rust-service"))]
fn mapped_tensor_range(
    tensor: &super::TensorEntry,
    mapping_len: usize,
) -> io::Result<(usize, usize)> {
    let offset = usize::try_from(tensor.offset).map_err(|_| invalid())?;
    let len = usize::try_from(tensor.bytes).map_err(|_| invalid())?;
    let end = offset.checked_add(len).ok_or_else(invalid)?;
    if end > mapping_len {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
    }
    Ok((offset, len))
}

#[cfg(all(windows, feature = "rust-service"))]
pub(super) fn load_mapped_blocks<T: Send, Cancel: FnMut() -> bool + ?Sized>(
    count: usize,
    cancel: &mut Cancel,
    load_layer: impl Fn(usize) -> io::Result<T> + Sync,
) -> io::Result<Vec<T>> {
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    load_mapped_blocks_with_workers(count, workers, cancel, load_layer)
}

#[cfg(all(windows, feature = "rust-service"))]
fn run_block_worker<T>(work: impl FnOnce() -> T) -> io::Result<T> {
    // An unwinding worker owns only its partial results. Nothing gets
    // published until all workers have completed and their outcomes agree.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .map_err(|_| io::Error::other("ASR decoder block worker panicked."))
}

#[cfg(all(windows, feature = "rust-service"))]
fn load_mapped_blocks_with_workers<T: Send, Cancel: FnMut() -> bool + ?Sized>(
    count: usize,
    workers: usize,
    cancel: &mut Cancel,
    load_layer: impl Fn(usize) -> io::Result<T> + Sync,
) -> io::Result<Vec<T>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    if cancel() {
        return Err(io::Error::from(io::ErrorKind::Interrupted));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let workers = workers.clamp(1, crate::threads::MAX_WORKERS).min(count);
    let blocks = if workers <= 1 {
        run_block_worker(|| {
            let mut blocks = Vec::with_capacity(count);
            for layer in 0..count {
                if cancel() {
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                blocks.push(load_layer(layer)?);
            }
            Ok(blocks)
        })??
    } else {
        enum WorkerOutcome<U> {
            Ok(Vec<(usize, U)>),
            Cancelled,
            PeerAborted,
            LayerError(usize, io::Error),
            Panicked(io::Error),
        }

        struct UnwindAbort<'a>(&'a AtomicBool);
        impl Drop for UnwindAbort<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.store(true, Ordering::Release);
                }
            }
        }

        let next = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);
        let cancelled = AtomicBool::new(false);
        let run_worker = |mut poll: Option<&mut Cancel>| -> WorkerOutcome<T> {
            let _unwind_abort = UnwindAbort(&abort);
            let mut items = Vec::new();
            loop {
                if cancelled.load(Ordering::Acquire) {
                    return WorkerOutcome::Cancelled;
                }
                if let Some(poll_cancel) = poll.as_deref_mut()
                    && poll_cancel()
                {
                    cancelled.store(true, Ordering::Release);
                    return WorkerOutcome::Cancelled;
                }
                if abort.load(Ordering::Acquire) {
                    return WorkerOutcome::PeerAborted;
                }
                let layer = next.fetch_add(1, Ordering::Relaxed);
                if layer >= count {
                    return WorkerOutcome::Ok(items);
                }
                match load_layer(layer) {
                    Ok(item) => items.push((layer, item)),
                    Err(error) => {
                        abort.store(true, Ordering::Release);
                        return WorkerOutcome::LayerError(layer, error);
                    }
                }
            }
        };
        let run = |poll: Option<&mut Cancel>| {
            run_block_worker(|| run_worker(poll)).unwrap_or_else(WorkerOutcome::Panicked)
        };
        let outcomes = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers - 1);
            for _ in 1..workers {
                handles.push(scope.spawn(|| run(None)));
            }
            let mut outcomes = Vec::with_capacity(workers);
            outcomes.push(run(Some(cancel)));
            for handle in handles {
                outcomes.push(handle.join().unwrap_or_else(|_| {
                    WorkerOutcome::Panicked(io::Error::other("ASR decoder block worker panicked."))
                }));
            }
            outcomes
        });
        if cancelled.load(Ordering::Acquire)
            || outcomes
                .iter()
                .any(|outcome| matches!(outcome, WorkerOutcome::Cancelled))
        {
            return Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        let mut best_layer_err: Option<(usize, io::Error)> = None;
        let mut panic_error = None;
        let mut peer_aborted = false;
        let mut pairs = Vec::with_capacity(count);
        for outcome in outcomes {
            match outcome {
                WorkerOutcome::Ok(items) => pairs.extend(items),
                WorkerOutcome::Cancelled => {
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                WorkerOutcome::LayerError(layer, err) => {
                    if best_layer_err
                        .as_ref()
                        .is_none_or(|(best_layer, _)| layer < *best_layer)
                    {
                        best_layer_err = Some((layer, err));
                    }
                }
                WorkerOutcome::Panicked(error) => panic_error = Some(error),
                WorkerOutcome::PeerAborted => peer_aborted = true,
            }
        }
        if let Some((_, err)) = best_layer_err {
            return Err(err);
        }
        if let Some(error) = panic_error {
            return Err(error);
        }
        if peer_aborted {
            return Err(invalid());
        }
        if pairs.len() != count {
            return Err(invalid());
        }
        pairs.sort_unstable_by_key(|(layer, _)| *layer);
        pairs.into_iter().map(|(_, item)| item).collect()
    };
    if cancel() {
        return Err(io::Error::from(io::ErrorKind::Interrupted));
    }
    Ok(blocks)
}

pub(super) struct Loader<'a, R: ?Sized> {
    pub(super) index: &'a AsrGgufIndex,
    pub(super) source: &'a mut R,
    pub(super) remaining: u64,
    #[cfg(all(windows, feature = "rust-service"))]
    pub(super) mapping: Option<&'a std::sync::Arc<bonsai_windows_process::MappedFile>>,
}

impl<'a, R: ?Sized> Loader<'a, R> {
    pub(super) const fn new(index: &'a AsrGgufIndex, source: &'a mut R) -> Self {
        Self::with_limit(index, source, 8 * 1024 * 1024 * 1024)
    }

    const fn with_limit(index: &'a AsrGgufIndex, source: &'a mut R, remaining: u64) -> Self {
        Self {
            index,
            source,
            remaining,
            #[cfg(all(windows, feature = "rust-service"))]
            mapping: None,
        }
    }

    #[cfg(all(windows, feature = "rust-service"))]
    pub(super) const fn new_mapped(
        index: &'a AsrGgufIndex,
        source: &'a mut R,
        mapping: &'a std::sync::Arc<bonsai_windows_process::MappedFile>,
    ) -> Self {
        Self {
            index,
            source,
            remaining: 8 * 1024 * 1024 * 1024,
            mapping: Some(mapping),
        }
    }
}

impl<'a, R: Read + Seek + ?Sized> Loader<'a, R> {
    pub(super) fn optional_vector(
        &mut self,
        name: &str,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<Option<Vec<f32>>> {
        let Some(tensor) = self.index.tensors.get(name) else {
            return Ok(None);
        };
        self.vector_entry(tensor, cancel).map(Some)
    }

    fn count(&self, suffix: &str) -> io::Result<usize> {
        self.index.count("stt.qwen3_asr.decoder", suffix)
    }

    fn scalar(&self, suffix: &str) -> io::Result<f32> {
        self.index.scalar("stt.qwen3_asr.decoder", suffix)
    }

    fn bytes_entry(
        &mut self,
        tensor: &super::TensorEntry,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<(u32, Vec<u8>)> {
        self.remaining = self
            .remaining
            .checked_sub(tensor.bytes)
            .ok_or_else(invalid)?;
        let count = usize::try_from(tensor.bytes).map_err(|_| invalid())?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(count).map_err(io::Error::other)?;
        self.source.seek(SeekFrom::Start(tensor.offset))?;
        while bytes.len() < count {
            if cancel() {
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            let start = bytes.len();
            let end = count.min(start + 64 * 1024);
            bytes.resize(end, 0);
            self.source.read_exact(&mut bytes[start..end])?;
        }
        Ok((tensor.kind, bytes))
    }

    fn projection_bytes_entry(
        &mut self,
        tensor: &super::TensorEntry,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<(u32, WeightBytes)> {
        #[cfg(all(windows, feature = "rust-service"))]
        if let Some(mapping) = self.mapping {
            self.remaining = self
                .remaining
                .checked_sub(tensor.bytes)
                .ok_or_else(invalid)?;
            if cancel() {
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            let (offset, len) = mapped_tensor_range(tensor, mapping.len())?;
            return Ok((
                tensor.kind,
                WeightBytes::Mapped {
                    _mapping: std::sync::Arc::clone(mapping),
                    offset,
                    len,
                },
            ));
        }
        let (kind, raw) = self.bytes_entry(tensor, cancel)?;
        Ok((kind, WeightBytes::Owned(raw)))
    }

    fn stream_tensor_entry(
        &mut self,
        tensor: &super::TensorEntry,
        expected_kind: u32,
        elem_bytes: usize,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
        mut decode_chunk: impl FnMut(&[u8], &mut Vec<f32>) -> io::Result<()>,
    ) -> io::Result<Vec<f32>> {
        let elem_bytes_u64 = u64::try_from(elem_bytes).map_err(|_| invalid())?;
        if tensor.kind != expected_kind || !tensor.bytes.is_multiple_of(elem_bytes_u64) {
            return Err(invalid());
        }
        self.remaining = self
            .remaining
            .checked_sub(tensor.bytes)
            .ok_or_else(invalid)?;
        let byte_count = usize::try_from(tensor.bytes).map_err(|_| invalid())?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(byte_count / elem_bytes)
            .map_err(io::Error::other)?;
        self.source.seek(SeekFrom::Start(tensor.offset))?;
        let mut scratch = [0_u8; 64 * 1024];
        let max_step = (scratch.len() / elem_bytes) * elem_bytes;
        let mut read_bytes = 0_usize;
        while read_bytes < byte_count {
            if cancel() {
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            let step = (byte_count - read_bytes).min(max_step);
            self.source.read_exact(&mut scratch[..step])?;
            decode_chunk(&scratch[..step], &mut values)?;
            read_bytes += step;
        }
        Ok(values)
    }

    pub(super) fn vector(
        &mut self,
        name: &str,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<Vec<f32>> {
        let tensor = self.index.tensors.get(name).ok_or_else(invalid)?;
        self.vector_entry(tensor, cancel)
    }

    fn vector_entry(
        &mut self,
        tensor: &super::TensorEntry,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<Vec<f32>> {
        self.stream_tensor_entry(tensor, 0, 4, cancel, |chunk, values| {
            for &raw in chunk.as_chunks::<4>().0 {
                values.push(f32::from_le_bytes(raw));
            }
            Ok(())
        })
    }

    fn f16_vector_entry(
        &mut self,
        tensor: &super::TensorEntry,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<Vec<f32>> {
        self.stream_tensor_entry(tensor, 1, 2, cancel, decode_f16_bytes_into)
    }

    pub(super) fn projection(
        &mut self,
        name: &str,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<Projection> {
        let tensor = self.index.tensors.get(name).ok_or_else(invalid)?;
        let (input, output, kind) = projection_dims_entry(tensor)?;
        match kind {
            0 => Projection::f32(input, output, self.vector_entry(tensor, cancel)?),
            1 => Projection::f16_decoded(input, output, self.f16_vector_entry(tensor, cancel)?),
            8 => Projection::q8_bytes(
                input,
                output,
                self.projection_bytes_entry(tensor, cancel)?.1,
            ),
            12 => Projection::q4_k_bytes(
                input,
                output,
                self.projection_bytes_entry(tensor, cancel)?.1,
            ),
            14 => Projection::q6_k_bytes(
                input,
                output,
                self.projection_bytes_entry(tensor, cancel)?.1,
            ),
            _ => Err(invalid()),
        }
    }

    pub(super) fn convolution(
        &mut self,
        name: &str,
        cancel: &mut (impl FnMut() -> bool + ?Sized),
    ) -> io::Result<Projection> {
        let tensor = self.index.tensors.get(name).ok_or_else(invalid)?;
        let (input, output, kind) = convolution_dims_entry(tensor)?;
        match kind {
            0 => Projection::f32(input, output, self.vector_entry(tensor, cancel)?),
            1 => Projection::f16_decoded(input, output, self.f16_vector_entry(tensor, cancel)?),
            _ => Err(invalid()),
        }
    }
}

fn convolution_dims_entry(tensor: &super::TensorEntry) -> io::Result<(usize, usize, u32)> {
    if tensor.shape.first() != Some(&3)
        || tensor.shape.get(1) != Some(&3)
        || tensor.shape.iter().skip(4).any(|axis| *axis != 1)
    {
        return Err(invalid());
    }
    let input = usize::try_from(
        9_u64
            .checked_mul(tensor.shape.get(2).copied().unwrap_or(1))
            .ok_or_else(invalid)?,
    )
    .map_err(|_| invalid())?;
    let output =
        usize::try_from(tensor.shape.get(3).copied().unwrap_or(1)).map_err(|_| invalid())?;
    Ok((input, output, tensor.kind))
}

fn decode_f16(bits: u16) -> io::Result<f32> {
    let value = bonsai_ternary::half_to_float(bits);
    if !value.is_finite() {
        return Err(invalid());
    }
    Ok(value)
}

#[cfg(all(windows, feature = "rust-service"))]
pub(super) struct MappedSliceLoader<'a> {
    index: &'a AsrGgufIndex,
    mapping: &'a std::sync::Arc<bonsai_windows_process::MappedFile>,
}

#[cfg(all(windows, feature = "rust-service"))]
impl<'a> MappedSliceLoader<'a> {
    pub(super) const fn new(
        index: &'a AsrGgufIndex,
        mapping: &'a std::sync::Arc<bonsai_windows_process::MappedFile>,
    ) -> Self {
        Self { index, mapping }
    }

    pub(super) fn reserve_tensor(&self, remaining: &mut u64, name: &str) -> io::Result<()> {
        let tensor = self.index.tensors.get(name).ok_or_else(invalid)?;
        *remaining = remaining.checked_sub(tensor.bytes).ok_or_else(invalid)?;
        Ok(())
    }

    pub(super) fn reserve_optional_tensor(
        &self,
        remaining: &mut u64,
        name: &str,
    ) -> io::Result<()> {
        let Some(tensor) = self.index.tensors.get(name) else {
            return Ok(());
        };
        *remaining = remaining.checked_sub(tensor.bytes).ok_or_else(invalid)?;
        Ok(())
    }

    fn tensor_slice_entry(
        &self,
        tensor: &super::TensorEntry,
        expected_kind: u32,
        elem_bytes: u64,
    ) -> io::Result<&'a [u8]> {
        if tensor.kind != expected_kind || !tensor.bytes.is_multiple_of(elem_bytes) {
            return Err(invalid());
        }
        let offset = usize::try_from(tensor.offset).map_err(|_| invalid())?;
        let len = usize::try_from(tensor.bytes).map_err(|_| invalid())?;
        let end = offset.checked_add(len).ok_or_else(invalid)?;
        self.mapping
            .as_slice()
            .get(offset..end)
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))
    }

    pub(super) fn vector(&self, name: &str) -> io::Result<Vec<f32>> {
        let tensor = self.index.tensors.get(name).ok_or_else(invalid)?;
        self.vector_entry(tensor)
    }

    fn vector_entry(&self, tensor: &super::TensorEntry) -> io::Result<Vec<f32>> {
        let slice = self.tensor_slice_entry(tensor, 0, 4)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(slice.len() / 4)
            .map_err(io::Error::other)?;
        for &raw in slice.as_chunks::<4>().0 {
            values.push(f32::from_le_bytes(raw));
        }
        Ok(values)
    }

    fn f16_vector_entry(&self, tensor: &super::TensorEntry) -> io::Result<Vec<f32>> {
        let slice = self.tensor_slice_entry(tensor, 1, 2)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(slice.len() / 2)
            .map_err(io::Error::other)?;
        decode_f16_bytes_into(slice, &mut values)?;
        Ok(values)
    }

    pub(super) fn optional_vector(&self, name: &str) -> io::Result<Option<Vec<f32>>> {
        let Some(tensor) = self.index.tensors.get(name) else {
            return Ok(None);
        };
        self.vector_entry(tensor).map(Some)
    }

    pub(super) fn convolution(&self, name: &str) -> io::Result<Projection> {
        let tensor = self.index.tensors.get(name).ok_or_else(invalid)?;
        let (input, output, kind) = convolution_dims_entry(tensor)?;
        match kind {
            0 => Projection::f32(input, output, self.vector_entry(tensor)?),
            1 => Projection::f16_decoded(input, output, self.f16_vector_entry(tensor)?),
            _ => Err(invalid()),
        }
    }

    pub(super) fn projection(&self, name: &str) -> io::Result<Projection> {
        self.projection_with_q8(name, Projection::q8_repacked_bytes)
    }

    fn projection_with_q8(
        &self,
        name: &str,
        admit_q8: impl FnOnce(usize, usize, WeightBytes) -> io::Result<Projection>,
    ) -> io::Result<Projection> {
        let tensor = self.index.tensors.get(name).ok_or_else(invalid)?;
        let (input, output, kind) = projection_dims_entry(tensor)?;
        let (offset, len) = mapped_tensor_range(tensor, self.mapping.len())?;
        let mapped_bytes = || WeightBytes::Mapped {
            _mapping: std::sync::Arc::clone(self.mapping),
            offset,
            len,
        };
        match kind {
            0 => Projection::f32(input, output, self.vector_entry(tensor)?),
            1 => Projection::f16_decoded(input, output, self.f16_vector_entry(tensor)?),
            8 => admit_q8(input, output, mapped_bytes()),
            12 => Projection::q4_k_bytes(input, output, mapped_bytes()),
            14 => Projection::q6_k_bytes(input, output, mapped_bytes()),
            _ => Err(invalid()),
        }
    }
}

#[cfg(all(windows, feature = "rust-service"))]
impl BlockLoader for &MappedSliceLoader<'_> {
    fn vector(&mut self, name: &str) -> io::Result<Vec<f32>> {
        MappedSliceLoader::vector(self, name)
    }

    fn projection(&mut self, name: &str) -> io::Result<Projection> {
        MappedSliceLoader::projection(self, name)
    }
}

fn load_decoder_block(loader: &mut (impl BlockLoader + ?Sized), layer: usize) -> io::Result<Block> {
    let prefix = format!("dec.blocks.{layer}.");
    let mut block = Block {
        attention_norm: loader.vector(&(prefix.clone() + "norm_attn.weight"))?,
        ffn_norm: loader.vector(&(prefix.clone() + "norm_ffn.weight"))?,
        query: loader.projection(&(prefix.clone() + "attn.q.weight"))?,
        key: loader.projection(&(prefix.clone() + "attn.k.weight"))?,
        value: loader.projection(&(prefix.clone() + "attn.v.weight"))?,
        attention_out: loader.projection(&(prefix.clone() + "attn.o.weight"))?,
        query_norm: loader.vector(&(prefix.clone() + "attn.q_norm.weight"))?,
        key_norm: loader.vector(&(prefix.clone() + "attn.k_norm.weight"))?,
        gate: loader.projection(&(prefix.clone() + "ffn.gate.weight"))?,
        up: loader.projection(&(prefix.clone() + "ffn.up.weight"))?,
        down: loader.projection(&(prefix + "ffn.down.weight"))?,
    };
    block.repack_q4_k_if_aligned();
    block.repack_q8_0_if_aligned();
    Ok(block)
}

pub(super) fn load<R: Read + Seek + ?Sized>(
    index: &AsrGgufIndex,
    source: &mut R,
    precision: CachePrecision,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<Model> {
    let mut loader = Loader::new(index, source);
    let (config, count) = validate_decoder_geometry(&loader, precision)?;
    let embedding = loader.projection("dec.token_embd.weight", cancel)?;
    let output_norm = loader.vector("dec.output_norm.weight", cancel)?;
    let mut blocks = Vec::new();
    blocks.try_reserve_exact(count).map_err(io::Error::other)?;
    let mut block_loader = CancellableLoader::new(&mut loader, cancel);
    for layer in 0..count {
        blocks.push(load_decoder_block(&mut block_loader, layer)?);
    }
    Model::new(config, embedding, blocks, output_norm)
}

#[cfg(all(windows, feature = "rust-service"))]
pub(super) fn load_mapped(
    index: &AsrGgufIndex,
    mapping: &std::sync::Arc<bonsai_windows_process::MappedFile>,
    precision: CachePrecision,
    cancel: &mut (impl FnMut() -> bool + ?Sized),
) -> io::Result<Model> {
    let mut cursor = io::Cursor::new(mapping.as_slice());
    let loader = Loader::new_mapped(index, &mut cursor, mapping);
    let (config, count) = validate_decoder_geometry(&loader, precision)?;
    if cancel() {
        return Err(io::Error::from(io::ErrorKind::Interrupted));
    }
    let slice_loader = MappedSliceLoader::new(index, mapping);
    let mut remaining = loader.remaining;
    slice_loader.reserve_tensor(&mut remaining, "dec.token_embd.weight")?;
    slice_loader.reserve_tensor(&mut remaining, "dec.output_norm.weight")?;
    for layer in 0..count {
        let prefix = format!("dec.blocks.{layer}.");
        for suffix in [
            "norm_attn.weight",
            "norm_ffn.weight",
            "attn.q.weight",
            "attn.k.weight",
            "attn.v.weight",
            "attn.o.weight",
            "attn.q_norm.weight",
            "attn.k_norm.weight",
            "ffn.gate.weight",
            "ffn.up.weight",
            "ffn.down.weight",
        ] {
            slice_loader.reserve_tensor(&mut remaining, &(prefix.clone() + suffix))?;
        }
    }
    let (output_norm_res, blocks_res) = std::thread::scope(|scope| {
        let output_norm_handle = scope.spawn(|| slice_loader.vector("dec.output_norm.weight"));
        let blocks_res = load_mapped_blocks(count, cancel, |layer| {
            let mut s = &slice_loader;
            load_decoder_block(&mut s, layer)
        });
        let output_norm_res = output_norm_handle.join().unwrap_or_else(|_| {
            Err(io::Error::other(
                "ASR decoder output norm intake thread panicked.",
            ))
        });
        (output_norm_res, blocks_res)
    });
    if cancel() {
        return Err(io::Error::from(io::ErrorKind::Interrupted));
    }
    let output_norm = output_norm_res?;
    let blocks = blocks_res?;
    // Pack and validate the tied table together. Use the caller's row-worker
    // team after the layer workers join to keep the two teams from competing.
    let embedding = slice_loader.projection_with_q8(
        "dec.token_embd.weight",
        Projection::q8_parallel_repacked_bytes,
    );
    if cancel() {
        return Err(io::Error::from(io::ErrorKind::Interrupted));
    }
    let embedding = embedding?;
    Model::new(config, embedding, blocks, output_norm)
}

fn validate_decoder_geometry<R: Read + Seek + ?Sized>(
    loader: &Loader<'_, R>,
    precision: CachePrecision,
) -> io::Result<(Config, usize)> {
    let config = Config {
        hidden: loader.count("hidden_size")?,
        heads: loader.count("n_heads")?,
        kv_heads: loader.count("n_kv_heads")?,
        head_dim: loader.count("head_dim")?,
        intermediate: loader.count("intermediate_size")?,
        context: loader.count("max_position_embeddings")?.min(8192),
        epsilon: loader.scalar("rms_norm_eps")?,
        rope_theta: loader.scalar("rope_theta")?,
        cache_precision: precision,
    };
    let count = loader.count("n_layers")?;
    // Validate geometry before any weight-sized allocation; Model::new checks
    // each admitted layer again after the complete tensor set is loaded.
    if !(1..=128).contains(&count)
        || !(1..=8192).contains(&config.hidden)
        || !(1..=128).contains(&config.heads)
        || config.kv_heads == 0
        || !config.heads.is_multiple_of(config.kv_heads)
        || config.head_dim == 0
        || config.head_dim > 256
        || !config.head_dim.is_multiple_of(2)
        || !(1..=65_536).contains(&config.intermediate)
        || config.context == 0
        || !config.epsilon.is_finite()
        || config.epsilon <= 0.0
        || !config.rope_theta.is_finite()
        || config.rope_theta <= 0.0
    {
        return Err(invalid());
    }
    Ok((config, count))
}

#[cfg(test)]
mod tests {
    use super::{AsrGgufIndex, Loader, Projection};
    use crate::intake::TensorEntry;
    use std::{
        collections::BTreeMap,
        io::{self, Cursor},
    };

    #[test]
    fn rust_asr_decoder_wire_weight_ranges_and_storage_types() -> io::Result<()> {
        let mut bytes = vec![0; 128];
        bytes[8..24].copy_from_slice(
            &[1.0_f32, -2.0, 3.0, 4.0]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bytes[32..40].copy_from_slice(
            &[0x3c00_u16, 0xc000, 0x4200, 0x4400]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bytes[64..66].copy_from_slice(&0x3800_u16.to_le_bytes());
        bytes[66..98].fill(2);
        let mut tensors = BTreeMap::new();
        for (name, kind, offset, count, shape) in [
            ("float", 0, 8, 16, vec![2, 2]),
            ("half", 1, 32, 8, vec![2, 2]),
            ("quant", 8, 64, 34, vec![32, 1]),
        ] {
            tensors.insert(
                name.into(),
                TensorEntry {
                    shape,
                    kind,
                    offset,
                    bytes: count,
                },
            );
        }
        let mut source = Cursor::new(bytes);
        let index = AsrGgufIndex {
            metadata: BTreeMap::new(),
            tensors,
        };
        let mut loader = Loader::with_limit(&index, &mut source, 128);
        for name in ["float", "half"] {
            let projection = loader.projection(name, &mut || false)?;
            assert_eq!(
                projection.multiply(&[5.0, 6.0], &mut || false)?,
                [-7.0, 39.0]
            );
        }
        assert_eq!(
            loader
                .projection("quant", &mut || false)?
                .multiply(&[1.0; 32], &mut || false)?,
            [32.0]
        );
        assert!(loader.projection("missing", &mut || false).is_err());
        assert!(loader.projection("quant", &mut || true).is_err());
        assert!(Projection::f16(1, 1, &[0]).is_err());
        Ok(())
    }

    #[test]
    fn rust_asr_decoder_wire_kquant_projections() -> io::Result<()> {
        let mut q4 = vec![0_u8; 144];
        q4[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1.0
        q4[4] = 1; // group 0 scale = 1
        q4[16..48].fill(0x01); // elements 0..32 low nibble = 1
        let mut q6 = vec![0_u8; 210];
        q6[0..16].fill(0x01);
        q6[128..144].fill(0x02);
        q6[192] = 1; // scale[0] = 1 (elements 0..16), remaining scales = 0
        q6[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1.0

        let mut source_bytes = Vec::new();
        source_bytes.extend_from_slice(&q4);
        source_bytes.extend_from_slice(&q6);
        let tensors = BTreeMap::from([
            (
                "q4k".into(),
                TensorEntry {
                    shape: vec![256, 1],
                    kind: 12,
                    offset: 0,
                    bytes: 144,
                },
            ),
            (
                "q6k".into(),
                TensorEntry {
                    shape: vec![256, 1],
                    kind: 14,
                    offset: 144,
                    bytes: 210,
                },
            ),
        ]);
        let index = AsrGgufIndex {
            metadata: BTreeMap::new(),
            tensors,
        };
        let mut cursor = Cursor::new(source_bytes);
        let mut loader = Loader::new(&index, &mut cursor);
        assert_eq!(
            loader
                .projection("q4k", &mut || false)?
                .multiply(&[1.0; 256], &mut || false)?,
            [32.0]
        );
        assert_eq!(
            loader
                .projection("q6k", &mut || false)?
                .multiply(&[1.0; 256], &mut || false)?,
            [16.0]
        );
        Ok(())
    }

    fn one_tensor(shape: &[u64], kind: u32, bytes: u64) -> AsrGgufIndex {
        AsrGgufIndex {
            metadata: BTreeMap::new(),
            tensors: BTreeMap::from([(
                "weight".into(),
                TensorEntry {
                    shape: shape.to_vec(),
                    kind,
                    offset: 0,
                    bytes,
                },
            )]),
        }
    }

    #[test]
    fn rust_asr_decoder_wire_projection_preserves_omitted_unit_axes() -> io::Result<()> {
        for shape in [&[2][..], &[2, 1], &[2, 1, 1], &[2, 1, 1, 1]] {
            for (kind, bytes) in [
                (
                    0,
                    [1.0_f32.to_le_bytes(), (-2.0_f32).to_le_bytes()].concat(),
                ),
                (
                    1,
                    [0x3c00_u16.to_le_bytes(), 0xc000_u16.to_le_bytes()].concat(),
                ),
            ] {
                let length = u64::try_from(bytes.len()).map_err(|_| super::invalid())?;
                let mut source = Cursor::new(bytes);
                let index = one_tensor(shape, kind, length);
                let mut loader = Loader::with_limit(&index, &mut source, length);
                let projection = loader.projection("weight", &mut || false)?;
                assert_eq!(projection.dimensions(), (2, 1));
                assert_eq!(projection.multiply(&[5.0, 6.0], &mut || false)?, [-7.0]);
            }
        }
        for shape in [&[32][..], &[32, 1], &[32, 1, 1, 1]] {
            // Half scale .5 and signed coefficients 1,-1,127,-128 sum to -1.
            let mut bytes = vec![0; 34];
            bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
            bytes[2..6].copy_from_slice(&[1, 255, 127, 128]);
            let mut source = Cursor::new(bytes);
            let index = one_tensor(shape, 8, 34);
            let mut loader = Loader::with_limit(&index, &mut source, 34);
            assert_eq!(
                loader
                    .projection("weight", &mut || false)?
                    .multiply(&[1.0; 32], &mut || false)?,
                [-0.5]
            );
        }
        // A genuinely nonunit third axis is not a matrix and must fail before I/O.
        let mut source = Cursor::new(Vec::<u8>::new());
        let index = one_tensor(&[2, 1, 2], 0, 16);
        let mut loader = Loader::with_limit(&index, &mut source, 16);
        assert!(loader.projection("weight", &mut || false).is_err());
        assert_eq!(source.position(), 0);
        Ok(())
    }

    #[test]
    fn rust_asr_decoder_wire_convolution_preserves_omitted_unit_axes() -> io::Result<()> {
        for shape in [&[3, 3][..], &[3, 3, 1], &[3, 3, 1, 1]] {
            for (kind, bytes) in [
                (
                    0,
                    [1.0_f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>(),
                ),
                (
                    1,
                    [
                        0x3c00_u16, 0xc000, 0x4200, 0xc400, 0x4500, 0xc600, 0x4700, 0xc800, 0x4880,
                    ]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
                ),
            ] {
                let length = u64::try_from(bytes.len()).map_err(|_| super::invalid())?;
                let mut source = Cursor::new(bytes);
                let index = one_tensor(shape, kind, length);
                let mut loader = Loader::with_limit(&index, &mut source, length);
                let projection = loader.convolution("weight", &mut || false)?;
                assert_eq!(projection.dimensions(), (9, 1));
                assert_eq!(projection.multiply(&[1.0; 9], &mut || false)?, [5.0]);
            }
        }
        let mut source = Cursor::new(Vec::<u8>::new());
        let index = one_tensor(&[3], 0, 12);
        let mut loader = Loader::with_limit(&index, &mut source, 12);
        assert!(loader.convolution("weight", &mut || false).is_err());
        assert_eq!(source.position(), 0);
        Ok(())
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn load_mapped_blocks_obeys_cooperative_cancellation() {
        use std::sync::{Mutex, mpsc};
        use std::time::Duration;

        let mut checks = 0_usize;
        let err = super::load_mapped_blocks_with_workers(
            8,
            1,
            &mut || {
                checks += 1;
                checks >= 2
            },
            |layer| Ok(layer),
        )
        .err();
        assert_eq!(err.map(|e| e.kind()), Some(io::ErrorKind::Interrupted));

        // A pre-cancelled intake must skip all layer reads.
        let layer_calls = std::sync::atomic::AtomicUsize::new(0);
        for n in [0, 1, 8] {
            let pre_err = super::load_mapped_blocks_with_workers(n, 2, &mut || true, |layer| {
                layer_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(layer)
            })
            .err();
            assert_eq!(pre_err.map(|e| e.kind()), Some(io::ErrorKind::Interrupted));
        }
        assert_eq!(layer_calls.load(std::sync::atomic::Ordering::Relaxed), 0);

        // Uncancelled count == 0 returns Ok(vec![]).
        assert_eq!(
            super::load_mapped_blocks_with_workers(0, 1, &mut || false, |layer| Ok(layer)).ok(),
            Some(Vec::new())
        );

        // Pause the peer during a layer read. The caller must observe
        // cancellation and join the peer without publishing a partial result.
        let (reading, read_started) = mpsc::channel();
        let (release, read_release) = mpsc::channel();
        let read_release = Mutex::new(read_release);
        let mut initial_poll = true;
        let mut observed_read = false;
        let read_finished = std::sync::atomic::AtomicBool::new(false);
        let broadcast_err = super::load_mapped_blocks_with_workers(
            2,
            2,
            &mut || {
                if std::mem::take(&mut initial_poll) {
                    return false;
                }
                observed_read = read_started.recv_timeout(Duration::from_secs(2)).is_ok();
                let _ = release.send(());
                true
            },
            |layer| {
                if layer == 0 {
                    reading.send(()).map_err(io::Error::other)?;
                    read_release
                        .lock()
                        .map_err(|_| io::Error::other("Layer read fixture lock poisoned."))?
                        .recv_timeout(Duration::from_secs(2))
                        .map_err(io::Error::other)?;
                    read_finished.store(true, std::sync::atomic::Ordering::Release);
                }
                Ok(layer)
            },
        )
        .err();
        assert!(observed_read && read_finished.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(
            broadcast_err.map(|e| e.kind()),
            Some(io::ErrorKind::Interrupted)
        );
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn mapped_block_workers_preserve_the_layer_error() {
        for kind in [io::ErrorKind::InvalidData, io::ErrorKind::OutOfMemory] {
            let error = super::load_mapped_blocks_with_workers(8, 2, &mut || false, |layer| {
                if layer == 7 {
                    Err(io::Error::from(kind))
                } else {
                    Ok(layer)
                }
            })
            .err();
            assert_eq!(error.map(|error| error.kind()), Some(kind));
        }
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn mapped_block_workers_contain_serial_caller_and_peer_panics() {
        use std::sync::{Mutex, mpsc};
        use std::time::Duration;

        let panic_worker = || std::panic::resume_unwind(Box::new("simulated decoder worker panic"));
        let serial =
            super::load_mapped_blocks_with_workers(1, 1, &mut || false, |_| -> io::Result<usize> {
                panic_worker()
            });
        assert_eq!(
            serial.err().map(|error| error.kind()),
            Some(io::ErrorKind::Other)
        );

        let caller = std::thread::current().id();
        for panic_on_caller in [true, false] {
            let (reading, read_started) = mpsc::channel();
            let (release, read_release) = mpsc::channel();
            let read_release = Mutex::new(read_release);
            let mut polls = 0;
            let mut observed_peer = false;
            let result = super::load_mapped_blocks_with_workers(
                2,
                2,
                &mut || {
                    polls += 1;
                    if polls == 2 {
                        observed_peer = read_started.recv_timeout(Duration::from_secs(2)).is_ok();
                    }
                    false
                },
                |layer| {
                    if std::thread::current().id() == caller {
                        if panic_on_caller {
                            release.send(()).map_err(io::Error::other)?;
                            return panic_worker();
                        }
                    } else {
                        reading.send(()).map_err(io::Error::other)?;
                        if !panic_on_caller {
                            return panic_worker();
                        }
                        read_release
                            .lock()
                            .map_err(|_| io::Error::other("Peer fixture lock poisoned."))?
                            .recv_timeout(Duration::from_secs(2))
                            .map_err(io::Error::other)?;
                    }
                    Ok(layer)
                },
            );
            assert!(observed_peer);
            assert_eq!(
                result.err().map(|error| error.to_string()).as_deref(),
                Some("ASR decoder block worker panicked.")
            );
        }
    }
}
