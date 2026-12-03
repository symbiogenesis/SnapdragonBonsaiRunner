//! Fixed one-token native-reference collection with a Rust-owned Windows boundary.
//!
//! ABI declarations derive from llama.cpp 73bfe6cc485554822f80c473a3c0c4f25e80f41b
//! (MIT; see the source/license identities in the adjacent ABI provenance).
//! The caller verifies and holds the runtime, model, adapter and executable.
#![deny(warnings, unsafe_code)]
#![forbid(unsafe_op_in_unsafe_fn)]

#[cfg(not(all(windows, target_arch = "aarch64", target_endian = "little")))]
compile_error!("The pinned native collector requires little-endian Windows ARM64.");

use std::{
    ffi::{OsStr, OsString},
    io::{self, Write as _},
    path::PathBuf,
    process::ExitCode,
};

const COMMIT: &str = "73bfe6cc485554822f80c473a3c0c4f25e80f41b";
const MAX_STATE: usize = 512 * 1024 * 1024;
const VOCABULARY: usize = 248_320;
const INPUT_TOKEN: i32 = 248_045;
const MODEL_NAME: &str = "Swift-Bonsai-2-current-repacked-PTQ1_0.gguf";
const ADAPTER_NAME: &str = "bonsai-abliterate-lora.gguf";

fn require(condition: bool, message: &'static str) -> io::Result<()> {
    if condition {
        Ok(())
    } else {
        Err(io::Error::other(message))
    }
}

fn absolute(path: &OsStr) -> bool {
    use std::os::windows::ffi::OsStrExt as _;
    let units: Vec<_> = path.encode_wide().collect();
    units.len() > 3
        && units.get(1) == Some(&u16::from(b':'))
        && matches!(units.get(2), Some(47 | 92))
        && !units.contains(&u16::from(b'%'))
        && !units.contains(&0)
        && !units.array_windows().any(|&pair| pair == [46, 46])
}

fn basename_is(path: &OsStr, expected: &str) -> bool {
    use std::os::windows::ffi::OsStrExt as _;
    let units: Vec<_> = path.encode_wide().collect();
    let last = units.rsplit(|&unit| matches!(unit, 47 | 92)).next();
    last.is_some_and(|last| last.iter().copied().eq(expected.encode_utf16()))
}

struct Request {
    runtime: PathBuf,
    mode: Mode,
}

enum Mode {
    Probe,
    Observations,
    Capture {
        model: PathBuf,
        evidence: PathBuf,
        adapter: Option<(PathBuf, f32)>,
    },
}

impl Request {
    fn parse(arguments: &[OsString]) -> io::Result<Self> {
        require(
            matches!(arguments.len(), 3 | 7),
            "usage: --abi-probe RUNTIME | capture RUNTIME PTQ1 EVIDENCE ADAPTER <1.3|0> | capture RUNTIME PTQ1 EVIDENCE none 0",
        )?;
        let mode = if arguments[1] == "--abi-probe" && arguments.len() == 3 {
            Mode::Probe
        } else if arguments[1] == "--abi-observations" && arguments.len() == 3 {
            Mode::Observations
        } else {
            require(
                arguments.len() == 7 && arguments[1] == "capture",
                "invalid capture mode",
            )?;
            let model = PathBuf::from(&arguments[3]);
            let evidence = PathBuf::from(&arguments[4]);
            require(
                absolute(model.as_os_str()) && basename_is(model.as_os_str(), MODEL_NAME),
                "exact current-weight PTQ1 filename and absolute path required",
            )?;
            require(
                absolute(evidence.as_os_str()) && evidence.exists(),
                "existing absolute evidence directory required",
            )?;
            let adapter = if arguments[5] == "none" {
                require(
                    arguments[6] == "0",
                    "no-adapter capture requires zero scale",
                )?;
                None
            } else {
                let path = PathBuf::from(&arguments[5]);
                require(
                    absolute(path.as_os_str()) && basename_is(path.as_os_str(), ADAPTER_NAME),
                    "approved absolute adapter path required",
                )?;
                require(
                    matches!(arguments[6].to_str(), Some("1.3" | "0")),
                    "only the fixed standard or loaded-zero adapter control is supported",
                )?;
                Some((path, if arguments[6] == "1.3" { 1.3 } else { 0.0 }))
            };
            Mode::Capture {
                model,
                evidence,
                adapter,
            }
        };
        let runtime = PathBuf::from(&arguments[2]);
        require(
            absolute(runtime.as_os_str()) && basename_is(runtime.as_os_str(), COMMIT),
            "exact absolute pinned runtime directory required",
        )?;
        Ok(Self { runtime, mode })
    }
}

fn token_record(
    position: usize,
    token: i32,
    state_bytes: usize,
    logits: &[f32],
) -> io::Result<String> {
    require(logits.len() == VOCABULARY, "native vocabulary mismatch")?;
    let mut greedy = 0;
    for (index, &value) in logits.iter().enumerate() {
        require(value.is_finite(), "nonfinite native logit")?;
        if value > logits[greedy] {
            greedy = index;
        }
    }
    Ok(format!(
        "{{\"position\":{position},\"inputToken\":{token},\"greedyToken\":{greedy},\"logitsCount\":248320,\"sequenceStateBytes\":{state_bytes}}}"
    ))
}

fn report(record: &str, adapter: Option<f32>) -> String {
    let loaded = adapter.is_some();
    let scale = adapter.unwrap_or(0.0);
    format!(
        "{{\"schemaVersion\":1,\"nativeCommit\":\"73bfe6cc485554822f80c473a3c0c4f25e80f41b\",\"modelSha256\":\"e658f0f0736a03a4549535a439f9b07254ebf8ab88ae27cbe6e52d098ca5d1f5\",\"adapterLoaded\":{loaded},\"adapterScale\":{scale},\"contextTokens\":8192,\"threads\":4,\"stateFormat\":\"pinned-llama_state_seq_get_data-sequence-zero\",\"writerBasisQualified\":false,\"numericalParityQualified\":false,\"steps\":[{record}]}}\n"
    )
}

#[allow(
    unsafe_code,
    ffi_unwind_calls,
    reason = "Confine the pinned DLL ABI and Windows handles; every native C++ call is contained by native_call."
)]
mod native {
    use std::{
        ffi::{CStr, CString, c_char, c_void},
        fmt::Write as _,
        io,
        marker::PhantomData,
        mem::offset_of,
        os::windows::ffi::OsStrExt as _,
        panic::{AssertUnwindSafe, catch_unwind},
        path::Path,
        ptr::NonNull,
    };

    use super::{INPUT_TOKEN, MAX_STATE, VOCABULARY, report, require, token_record};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ModelParams {
        dspark_head_source: *const c_void,
        devices: *mut *mut c_void,
        tensor_buft_overrides: *const c_void,
        n_gpu_layers: i32,
        split_mode: i32,
        load_mode: i32,
        main_gpu: i32,
        tensor_split: *const f32,
        progress_callback: Option<unsafe extern "C-unwind" fn(f32, *mut c_void) -> bool>,
        progress_callback_user_data: *mut c_void,
        kv_overrides: *const c_void,
        vocab_only: bool,
        check_tensors: bool,
        use_extra_bufts: bool,
        no_host: bool,
        no_alloc: bool,
        load_mtp: bool,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ContextParams {
        n_ctx: u32,
        n_batch: u32,
        n_ubatch: u32,
        n_seq_max: u32,
        n_rs_seq: u32,
        n_outputs_max: u32,
        n_outputs_max_per_seq: u32,
        n_threads: i32,
        n_threads_batch: i32,
        ctx_type: i32,
        rope_scaling_type: i32,
        pooling_type: i32,
        attention_type: i32,
        flash_attn_type: i32,
        rope_freq_base: f32,
        rope_freq_scale: f32,
        yarn_ext_factor: f32,
        yarn_attn_factor: f32,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
        yarn_orig_ctx: u32,
        defrag_thold: f32,
        cb_eval: Option<unsafe extern "C-unwind" fn(*mut c_void, bool, *mut c_void) -> bool>,
        cb_eval_user_data: *mut c_void,
        type_k: i32,
        type_v: i32,
        path_kv_mean_center: *const c_char,
        abort_callback: Option<unsafe extern "C-unwind" fn(*mut c_void) -> bool>,
        abort_callback_data: *mut c_void,
        embeddings: bool,
        offload_kqv: bool,
        no_perf: bool,
        op_offload: bool,
        swa_full: bool,
        kv_unified: bool,
        samplers: *mut c_void,
        n_samplers: usize,
        ctx_other: *mut c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Batch {
        n_tokens: i32,
        token: *mut i32,
        embd: *mut f32,
        pos: *mut i32,
        n_seq_id: *mut i32,
        seq_id: *mut *mut i32,
        logits: *mut i8,
    }

    // Independent native layout answers are retained in collector-abi-v1.txt.
    // Check every field before any returned-by-value native structure can be read.
    const _: () = {
        macro_rules! offsets {
            ($kind:ty, [$($field:ident => $expected:literal),* $(,)?]) => {
                $(assert!(offset_of!($kind, $field) == $expected);)*
            };
        }
        assert!(size_of::<ModelParams>() == 80);
        assert!(align_of::<ModelParams>() == 8);
        offsets!(ModelParams, [
            dspark_head_source => 0,
            devices => 8,
            tensor_buft_overrides => 16,
            n_gpu_layers => 24,
            split_mode => 28,
            load_mode => 32,
            main_gpu => 36,
            tensor_split => 40,
            progress_callback => 48,
            progress_callback_user_data => 56,
            kv_overrides => 64,
            vocab_only => 72,
            check_tensors => 73,
            use_extra_bufts => 74,
            no_host => 75,
            no_alloc => 76,
            load_mtp => 77,
        ]);
        assert!(size_of::<ContextParams>() == 168);
        assert!(align_of::<ContextParams>() == 8);
        offsets!(ContextParams, [
            n_ctx => 0,
            n_batch => 4,
            n_ubatch => 8,
            n_seq_max => 12,
            n_rs_seq => 16,
            n_outputs_max => 20,
            n_outputs_max_per_seq => 24,
            n_threads => 28,
            n_threads_batch => 32,
            ctx_type => 36,
            rope_scaling_type => 40,
            pooling_type => 44,
            attention_type => 48,
            flash_attn_type => 52,
            rope_freq_base => 56,
            rope_freq_scale => 60,
            yarn_ext_factor => 64,
            yarn_attn_factor => 68,
            yarn_beta_fast => 72,
            yarn_beta_slow => 76,
            yarn_orig_ctx => 80,
            defrag_thold => 84,
            cb_eval => 88,
            cb_eval_user_data => 96,
            type_k => 104,
            type_v => 108,
            path_kv_mean_center => 112,
            abort_callback => 120,
            abort_callback_data => 128,
            embeddings => 136,
            offload_kqv => 137,
            no_perf => 138,
            op_offload => 139,
            swa_full => 140,
            kv_unified => 141,
            samplers => 144,
            n_samplers => 152,
            ctx_other => 160,
        ]);
        assert!(size_of::<Batch>() == 56);
        assert!(align_of::<Batch>() == 8);
        offsets!(Batch, [
            n_tokens => 0,
            token => 8,
            embd => 16,
            pos => 24,
            n_seq_id => 32,
            seq_id => 40,
            logits => 48,
        ]);
    };

    type ModelDefaults = unsafe extern "C-unwind" fn() -> ModelParams;
    type ContextDefaults = unsafe extern "C-unwind" fn() -> ContextParams;
    type NoArgs = unsafe extern "C-unwind" fn();
    type Release = unsafe extern "C-unwind" fn(*mut c_void);
    type LoadModel = unsafe extern "C-unwind" fn(*const c_char, ModelParams) -> *mut c_void;
    type InitContext = unsafe extern "C-unwind" fn(*mut c_void, ContextParams) -> *mut c_void;
    type Vocab = unsafe extern "C-unwind" fn(*const c_void) -> *const c_void;
    type VocabCount = unsafe extern "C-unwind" fn(*const c_void) -> i32;
    type LoadAdapter = unsafe extern "C-unwind" fn(*mut c_void, *const c_char) -> *mut c_void;
    type SetAdapter =
        unsafe extern "C-unwind" fn(*mut c_void, *mut *mut c_void, usize, *mut f32) -> i32;
    type OneBatch = unsafe extern "C-unwind" fn(*mut i32, i32) -> Batch;
    type Decode = unsafe extern "C-unwind" fn(*mut c_void, Batch) -> i32;
    type Logits = unsafe extern "C-unwind" fn(*mut c_void, i32) -> *mut f32;
    type StateSize = unsafe extern "C-unwind" fn(*mut c_void, i32) -> usize;
    type StateData = unsafe extern "C-unwind" fn(*mut c_void, *mut u8, usize, i32) -> usize;
    type LoadBackend = unsafe extern "C-unwind" fn(*const c_char) -> *mut c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(path: *const u16, reserved: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    // Foreign exceptions may abort inside catch_unwind or return an opaque Err.
    // The latter also aborts without inspecting/dropping that foreign payload.
    fn native_call<T>(call: impl FnOnce() -> T) -> T {
        catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|_| std::process::abort())
    }

    fn wide(path: &Path) -> io::Result<Vec<u16>> {
        let units: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
        require(
            !units[..units.len() - 1].contains(&0),
            "invalid or oversized UTF-16 path",
        )?;
        Ok(units)
    }

    fn utf8(path: &Path) -> io::Result<CString> {
        let text = path
            .to_str()
            .ok_or_else(|| io::Error::other("invalid or oversized UTF-16 path"))?;
        require(text.len() < 32_768, "invalid or oversized UTF-16 path")?;
        CString::new(text).map_err(|_| io::Error::other("UTF-8 conversion failed"))
    }

    struct Library(NonNull<c_void>);

    impl Library {
        fn load(path: &Path) -> io::Result<Self> {
            let path = wide(path)?;
            // SAFETY: The absolute pinned path is NUL-terminated. Search is
            // limited to that DLL directory and System32 (0x100 | 0x800).
            let pointer = unsafe { LoadLibraryExW(path.as_ptr(), std::ptr::null_mut(), 0x900) };
            Ok(Self(NonNull::new(pointer).ok_or_else(|| {
                io::Error::other("pinned DLL initialization failed")
            })?))
        }

        fn address(&self, name: &CStr) -> io::Result<*mut c_void> {
            // SAFETY: This guard retains the module and the name is a static
            // NUL-terminated symbol from the exact pinned public C header.
            let pointer = unsafe { GetProcAddress(self.0.as_ptr(), name.as_ptr()) };
            if pointer.is_null() {
                return Err(io::Error::other(name.to_string_lossy().into_owned()));
            }
            Ok(pointer)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: This guard owns one module reference. Borrowed function
            // pointers and all native model resources have already been dropped.
            unsafe { FreeLibrary(self.0.as_ptr()) };
        }
    }

    macro_rules! symbol {
        ($library:expr, $name:expr, $kind:ty) => {{
            let address = $library.address($name)?;
            // SAFETY: The symbol's exact C header signature is represented by
            // this function-pointer type; the Api lifetime retains its DLL.
            unsafe { std::mem::transmute::<*mut c_void, $kind>(address) }
        }};
    }

    struct Defaults<'dll> {
        model: ModelParams,
        context: ContextParams,
        one_batch: OneBatch,
        _library: PhantomData<&'dll Library>,
    }

    impl<'dll> Defaults<'dll> {
        fn load(llama: &'dll Library) -> io::Result<Self> {
            let model = symbol!(llama, c"llama_model_default_params", ModelDefaults);
            let context = symbol!(llama, c"llama_context_default_params", ContextDefaults);
            let one_batch = symbol!(llama, c"llama_batch_get_one", OneBatch);
            // SAFETY: Both functions return the exact source-bound repr(C)
            // structures by value. They require no model/backend initialization.
            let model = native_call(|| unsafe { model() });
            // SAFETY: Same pinned by-value ABI, with no input/lifetime obligations.
            let context = native_call(|| unsafe { context() });
            require(
                model.dspark_head_source.is_null() && context.cb_eval.is_none(),
                "native default parameters differ from expected source ABI",
            )?;
            Ok(Self {
                model,
                context,
                one_batch,
                _library: PhantomData,
            })
        }
    }

    struct Api<'dll> {
        backend_init: NoArgs,
        backend_free: NoArgs,
        load_model: LoadModel,
        free_model: Release,
        init_context: InitContext,
        free_context: Release,
        vocab: Vocab,
        vocab_count: VocabCount,
        load_adapter: LoadAdapter,
        free_adapter: Release,
        set_adapter: SetAdapter,
        decode: Decode,
        logits: Logits,
        state_size: StateSize,
        state_data: StateData,
        load_backend: LoadBackend,
        _libraries: PhantomData<(&'dll Library, &'dll Library)>,
    }

    impl<'dll> Api<'dll> {
        fn load(llama: &'dll Library, ggml: &'dll Library) -> io::Result<Self> {
            Ok(Self {
                backend_init: symbol!(llama, c"llama_backend_init", NoArgs),
                backend_free: symbol!(llama, c"llama_backend_free", NoArgs),
                load_model: symbol!(llama, c"llama_model_load_from_file", LoadModel),
                free_model: symbol!(llama, c"llama_model_free", Release),
                init_context: symbol!(llama, c"llama_init_from_model", InitContext),
                free_context: symbol!(llama, c"llama_free", Release),
                vocab: symbol!(llama, c"llama_model_get_vocab", Vocab),
                vocab_count: symbol!(llama, c"llama_vocab_n_tokens", VocabCount),
                load_adapter: symbol!(llama, c"llama_adapter_lora_init", LoadAdapter),
                free_adapter: symbol!(llama, c"llama_adapter_lora_free", Release),
                set_adapter: symbol!(llama, c"llama_set_adapters_lora", SetAdapter),
                decode: symbol!(llama, c"llama_decode", Decode),
                logits: symbol!(llama, c"llama_get_logits_ith", Logits),
                state_size: symbol!(llama, c"llama_state_seq_get_size", StateSize),
                state_data: symbol!(llama, c"llama_state_seq_get_data", StateData),
                load_backend: symbol!(ggml, c"ggml_backend_load", LoadBackend),
                _libraries: PhantomData,
            })
        }
    }

    struct Backend<'api> {
        release: NoArgs,
        _api: PhantomData<&'api ()>,
    }

    impl Drop for Backend<'_> {
        fn drop(&mut self) {
            // SAFETY: The matching backend was initialized once. All context,
            // adapter and model guards have completed before this release.
            native_call(|| unsafe { (self.release)() });
        }
    }

    struct Owned<'api> {
        pointer: NonNull<c_void>,
        release: Release,
        _api: PhantomData<&'api ()>,
    }

    impl<'api> Owned<'api> {
        fn new(
            pointer: *mut c_void,
            release: Release,
            _api: &'api Api<'_>,
            error: &'static str,
        ) -> io::Result<Self> {
            Ok(Self {
                pointer: NonNull::new(pointer).ok_or_else(|| io::Error::other(error))?,
                release,
                _api: PhantomData,
            })
        }
    }

    impl Drop for Owned<'_> {
        fn drop(&mut self) {
            // SAFETY: This guard uniquely owns one live object from its paired
            // API allocator; declaration order releases dependent objects first.
            native_call(|| unsafe { (self.release)(self.pointer.as_ptr()) });
        }
    }

    fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
        use std::io::Write as _;
        use std::os::windows::fs::OpenOptionsExt as _;
        require(
            bytes.len() <= MAX_STATE,
            "snapshot exceeds fixed byte bound",
        )?;
        let _ = wide(path)?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .share_mode(1)
            .open(path)
            .map_err(|_| io::Error::other("snapshot already exists or cannot be created"))?;
        file.write_all(bytes)
            .and_then(|()| file.flush())
            .map_err(|_| io::Error::other("snapshot write failed; partial evidence retained"))
    }

    const fn model_settings(mut parameters: ModelParams) -> ModelParams {
        parameters.n_gpu_layers = 0;
        parameters.load_mode = 1; // LLAMA_LOAD_MODE_MMAP
        parameters.use_extra_bufts = false;
        parameters.load_mtp = false;
        parameters
    }

    const fn context_settings(mut parameters: ContextParams) -> ContextParams {
        parameters.n_ctx = 8192;
        parameters.n_batch = 128;
        parameters.n_ubatch = 64;
        parameters.n_seq_max = 1;
        parameters.n_rs_seq = 0;
        parameters.n_threads = 4;
        parameters.n_threads_batch = 4;
        parameters.type_k = 1; // GGML_TYPE_F16
        parameters.type_v = 1;
        parameters.flash_attn_type = 0; // LLAMA_FLASH_ATTN_TYPE_DISABLED
        parameters.offload_kqv = false;
        parameters.op_offload = false;
        parameters.no_perf = true;
        parameters
    }

    #[allow(
        clippy::too_many_lines,
        reason = "Keep the fixed native acquisition/decode/snapshot sequence and its safety obligations in one auditable path."
    )]
    fn capture(
        api: &Api<'_>,
        defaults: &Defaults<'_>,
        runtime: &Path,
        model_path: &Path,
        evidence: &Path,
        adapter_selection: Option<(&Path, f32)>,
        output: &mut (impl io::Write + ?Sized),
    ) -> io::Result<()> {
        // Retain all CStrings until native context/model destruction: the pinned
        // loader may retain path pointers rather than making independent copies.
        let cpu_path = utf8(&runtime.join("ggml-cpu.dll"))?;
        let model_path = utf8(model_path)?;
        let adapter_path = adapter_selection.map(|(path, _)| utf8(path)).transpose()?;
        // SAFETY: The complete verified absolute CPU DLL path is NUL-terminated
        // and retained throughout backend/model lifetime.
        let backend = native_call(|| unsafe { (api.load_backend)(cpu_path.as_ptr()) });
        require(!backend.is_null(), "exact CPU backend registration failed")?;
        // SAFETY: Initialize once before any model operation on this process.
        native_call(|| unsafe { (api.backend_init)() });
        let _backend = Backend {
            release: api.backend_free,
            _api: PhantomData,
        };
        // SAFETY: The live path and exact source-bound by-value parameters match
        // this pinned loader; the returned object is transferred to one guard.
        let model = native_call(|| unsafe {
            (api.load_model)(model_path.as_ptr(), model_settings(defaults.model))
        });
        let model = Owned::new(model, api.free_model, api, "native model loading failed")?;
        // SAFETY: The live model owns its immutable vocabulary until model drop.
        let vocabulary = native_call(|| unsafe { (api.vocab)(model.pointer.as_ptr()) });
        require(!vocabulary.is_null(), "native vocabulary mismatch")?;
        // SAFETY: The vocabulary pointer is nonnull, live and model-owned.
        let count = native_call(|| unsafe { (api.vocab_count)(vocabulary) });
        require(count == 248_320, "native vocabulary mismatch")?;
        let adapter = adapter_path
            .as_ref()
            .map(|path| {
                // SAFETY: This model and the retained adapter path remain live until
                // after the adapter's matching release.
                let pointer = native_call(|| unsafe {
                    (api.load_adapter)(model.pointer.as_ptr(), path.as_ptr())
                });
                Owned::new(
                    pointer,
                    api.free_adapter,
                    api,
                    "approved native adapter loading failed",
                )
            })
            .transpose()?;
        // Keep the pointer/scale storage live until after context destruction:
        // the pinned API is permitted to retain these borrowed spans.
        let mut application = adapter
            .as_ref()
            .zip(adapter_selection)
            .map(|(adapter, (_, scale))| (adapter.pointer.as_ptr(), scale));
        // SAFETY: The live model and exact by-value context parameters follow
        // the pinned header ABI; one guard owns the returned context.
        let context = native_call(|| unsafe {
            (api.init_context)(model.pointer.as_ptr(), context_settings(defaults.context))
        });
        let context = Owned::new(
            context,
            api.free_context,
            api,
            "native context allocation failed",
        )?;
        if let Some((pointer, scale)) = application.as_mut() {
            // SAFETY: One live adapter pointer and its selected matching scale
            // are borrowed synchronously; both outlive subsequent context work.
            let applied = native_call(|| unsafe {
                (api.set_adapter)(context.pointer.as_ptr(), pointer, 1, scale)
            });
            require(applied == 0, "native adapter application failed")?;
        }
        let mut token = INPUT_TOKEN;
        // SAFETY: The batch borrows this one live token. The following decode
        // consumes it synchronously without transferring/freeing its storage.
        let batch = native_call(|| unsafe { (defaults.one_batch)(&raw mut token, 1) });
        // SAFETY: The exclusive context and complete one-token batch remain live
        // for the synchronous call, with no concurrent native operation.
        let decoded = native_call(|| unsafe { (api.decode)(context.pointer.as_ptr(), batch) });
        require(decoded == 0, "native decode failed")?;
        // SAFETY: A successful one-token decode provides one model-vocabulary
        // logits row; it stays valid until the next decode/context destruction.
        let logits = native_call(|| unsafe { (api.logits)(context.pointer.as_ptr(), -1) });
        require(
            !logits.is_null() && logits.is_aligned(),
            "native logits missing",
        )?;
        // SAFETY: The model vocabulary was checked exactly. No decode or context
        // mutation occurs while the row is read and written to evidence.
        let logits = unsafe { std::slice::from_raw_parts(logits, VOCABULARY) };
        // SAFETY: Query complete committed sequence zero on the live context.
        let size = native_call(|| unsafe { (api.state_size)(context.pointer.as_ptr(), 0) });
        require(
            size > 0 && size <= MAX_STATE,
            "native sequence-state byte count exceeds bound",
        )?;
        let mut state = Vec::new();
        state.try_reserve_exact(size).map_err(io::Error::other)?;
        state.resize(size, 0);
        // SAFETY: The exclusive destination covers exactly the checked state
        // extent and remains live throughout synchronous serialization.
        let written = native_call(|| unsafe {
            (api.state_data)(context.pointer.as_ptr(), state.as_mut_ptr(), state.len(), 0)
        });
        require(
            written == size,
            "native sequence-state serialization truncated",
        )?;
        let record = token_record(0, token, size, logits)?;
        let bytes: Vec<u8> = logits.iter().copied().flat_map(f32::to_le_bytes).collect();
        write_new(&evidence.join("logits-0.f32le"), &bytes)?;
        write_new(&evidence.join("state-0.native-seq"), &state)?;
        writeln!(output, "{record}")?;
        output.flush()?;
        write_new(
            &evidence.join("native-capture.json"),
            report(&record, adapter_selection.map(|(_, scale)| scale)).as_bytes(),
        )
    }

    #[allow(
        clippy::redundant_pub_crate,
        reason = "Expose the audited boundary only to this standalone executable's safe entry point."
    )]
    pub(super) fn run(
        request: &super::Request,
        output: &mut (impl io::Write + ?Sized),
    ) -> io::Result<()> {
        // Declaration order deliberately unloads llama, CPU, ggml, then base,
        // after capture's context/adapter/model/backend guards have finished.
        let _base = Library::load(&request.runtime.join("ggml-base.dll"))?;
        let ggml = Library::load(&request.runtime.join("ggml.dll"))?;
        let _cpu = Library::load(&request.runtime.join("ggml-cpu.dll"))?;
        let llama = Library::load(&request.runtime.join("llama.dll"))?;
        let defaults = Defaults::load(&llama)?;
        match &request.mode {
            super::Mode::Probe => writeln!(
                output,
                "{{\"status\":\"native-default-parameter-abi-probe-passed\",\"modelParamsBytes\":{},\"contextParamsBytes\":{},\"batchBytes\":{},\"modelLoaded\":false}}",
                size_of::<ModelParams>(),
                size_of::<ContextParams>(),
                size_of::<Batch>(),
            ),
            super::Mode::Observations => output.write_all(observations(&defaults).as_bytes()),
            super::Mode::Capture {
                model,
                evidence,
                adapter,
            } => {
                let api = Api::load(&llama, &ggml)?;
                capture(
                    &api,
                    &defaults,
                    &request.runtime,
                    model,
                    evidence,
                    adapter
                        .as_ref()
                        .map(|(path, scale)| (path.as_path(), *scale)),
                    output,
                )
            }
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "Enumerate every ABI field in source order without omitting layout or value obligations."
    )]
    fn observations(defaults: &Defaults<'_>) -> String {
        let mut output = String::new();
        let mut value = |key: &str, number: u64| {
            // Formatting primitive values into String cannot return fmt::Error.
            let _ = writeln!(output, "{key}={number}");
        };
        for (name, size, alignment) in [
            ("model", size_of::<ModelParams>(), align_of::<ModelParams>()),
            (
                "context",
                size_of::<ContextParams>(),
                align_of::<ContextParams>(),
            ),
            ("batch", size_of::<Batch>(), align_of::<Batch>()),
        ] {
            value(&format!("{name}.size"), usize_bits(size));
            value(&format!("{name}.align"), usize_bits(alignment));
        }
        macro_rules! fields {
            ($name:literal, $kind:ty, $instance:expr, [$($field:ident),* $(,)?]) => {$(
                value(concat!($name, ".offset.", stringify!($field)), usize_bits(offset_of!($kind, $field)));
                value(concat!($name, ".width.", stringify!($field)), usize_bits(size_of_val(&$instance.$field)));
            )*};
        }
        fields!(
            "model",
            ModelParams,
            defaults.model,
            [
                dspark_head_source,
                devices,
                tensor_buft_overrides,
                n_gpu_layers,
                split_mode,
                load_mode,
                main_gpu,
                tensor_split,
                progress_callback,
                progress_callback_user_data,
                kv_overrides,
                vocab_only,
                check_tensors,
                use_extra_bufts,
                no_host,
                no_alloc,
                load_mtp,
            ]
        );
        fields!(
            "context",
            ContextParams,
            defaults.context,
            [
                n_ctx,
                n_batch,
                n_ubatch,
                n_seq_max,
                n_rs_seq,
                n_outputs_max,
                n_outputs_max_per_seq,
                n_threads,
                n_threads_batch,
                ctx_type,
                rope_scaling_type,
                pooling_type,
                attention_type,
                flash_attn_type,
                rope_freq_base,
                rope_freq_scale,
                yarn_ext_factor,
                yarn_attn_factor,
                yarn_beta_fast,
                yarn_beta_slow,
                yarn_orig_ctx,
                defrag_thold,
                cb_eval,
                cb_eval_user_data,
                type_k,
                type_v,
                path_kv_mean_center,
                abort_callback,
                abort_callback_data,
                embeddings,
                offload_kqv,
                no_perf,
                op_offload,
                swa_full,
                kv_unified,
                samplers,
                n_samplers,
                ctx_other,
            ]
        );
        let mut token = INPUT_TOKEN;
        // SAFETY: The returned batch borrows one live token until observations
        // are complete; no backend or model is loaded by this metadata probe.
        let batch = native_call(|| unsafe { (defaults.one_batch)(&raw mut token, 1) });
        fields!(
            "batch",
            Batch,
            batch,
            [n_tokens, token, embd, pos, n_seq_id, seq_id, logits]
        );
        append_parameters(&mut value, defaults, "default");
        value("batch.one.n_tokens", signed_bits(batch.n_tokens));
        value(
            "batch.one.token_is_input",
            u64::from(batch.token == &raw mut token),
        );
        // The fixed input's own value proves signed token handoff without
        // dereferencing a foreign pointer if a broken ABI returns the wrong one.
        value("batch.one.token0", signed_bits(token));
        for (name, null) in [
            ("embd", batch.embd.is_null()),
            ("pos", batch.pos.is_null()),
            ("n_seq_id", batch.n_seq_id.is_null()),
            ("seq_id", batch.seq_id.is_null()),
            ("logits", batch.logits.is_null()),
        ] {
            value(&format!("batch.one.{name}_null"), u64::from(null));
        }
        append_types(&mut value);
        append_parameters(
            &mut value,
            &Defaults {
                model: model_settings(defaults.model),
                context: context_settings(defaults.context),
                one_batch: defaults.one_batch,
                _library: PhantomData,
            },
            "configured",
        );
        value("config.input_token", signed_bits(INPUT_TOKEN));
        value("config.adapter_scale", u64::from(1.3_f32.to_bits()));
        value("config.vocabulary", usize_bits(VOCABULARY));
        value("config.max_state_bytes", usize_bits(MAX_STATE));
        let mut lines: Vec<_> = output.lines().collect();
        lines.sort_unstable();
        lines.join("\n") + "\n"
    }

    fn signed_bits(value: i32) -> u64 {
        u64::from_le_bytes(i64::from(value).to_le_bytes())
    }

    const fn usize_bits(value: usize) -> u64 {
        u64::from_le_bytes(value.to_le_bytes())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "The complete version-bound parameter inventory is intentionally visible as one list."
    )]
    fn append_parameters(
        value: &mut (impl FnMut(&str, u64) + ?Sized),
        defaults: &Defaults<'_>,
        kind: &str,
    ) {
        macro_rules! signed {
            ($prefix:literal, $instance:expr, [$($field:ident),* $(,)?]) => {$(
                value(&format!("{}.{kind}.{}", $prefix, stringify!($field)), signed_bits($instance.$field));
            )*};
        }
        macro_rules! unsigned {
            ($prefix:literal, $instance:expr, [$($field:ident),* $(,)?]) => {$(
                value(&format!("{}.{kind}.{}", $prefix, stringify!($field)), u64::from($instance.$field));
            )*};
        }
        macro_rules! pointer {
            ($prefix:literal, $instance:expr, [$($field:ident),* $(,)?]) => {$(
                value(&format!("{}.{kind}_null.{}", $prefix, stringify!($field)), u64::from($instance.$field.is_null()));
            )*};
        }
        signed!(
            "model",
            defaults.model,
            [n_gpu_layers, split_mode, load_mode, main_gpu]
        );
        unsigned!(
            "model",
            defaults.model,
            [
                vocab_only,
                check_tensors,
                use_extra_bufts,
                no_host,
                no_alloc,
                load_mtp
            ]
        );
        pointer!(
            "model",
            defaults.model,
            [
                dspark_head_source,
                devices,
                tensor_buft_overrides,
                tensor_split,
                progress_callback_user_data,
                kv_overrides
            ]
        );
        value(
            &format!("model.{kind}_null.progress_callback"),
            u64::from(defaults.model.progress_callback.is_none()),
        );
        unsigned!(
            "context",
            defaults.context,
            [
                n_ctx,
                n_batch,
                n_ubatch,
                n_seq_max,
                n_rs_seq,
                n_outputs_max,
                n_outputs_max_per_seq,
                yarn_orig_ctx,
                embeddings,
                offload_kqv,
                no_perf,
                op_offload,
                swa_full,
                kv_unified
            ]
        );
        signed!(
            "context",
            defaults.context,
            [
                n_threads,
                n_threads_batch,
                ctx_type,
                rope_scaling_type,
                pooling_type,
                attention_type,
                flash_attn_type,
                type_k,
                type_v
            ]
        );
        pointer!(
            "context",
            defaults.context,
            [
                cb_eval_user_data,
                path_kv_mean_center,
                abort_callback_data,
                samplers,
                ctx_other
            ]
        );
        value(
            &format!("context.{kind}_null.cb_eval"),
            u64::from(defaults.context.cb_eval.is_none()),
        );
        value(
            &format!("context.{kind}_null.abort_callback"),
            u64::from(defaults.context.abort_callback.is_none()),
        );
        value(
            &format!("context.{kind}.n_samplers"),
            usize_bits(defaults.context.n_samplers),
        );
        macro_rules! floats {
            ($($field:ident),* $(,)?) => {$(
                value(&format!("context.{kind}.{}", stringify!($field)), u64::from(defaults.context.$field.to_bits()));
            )*};
        }
        floats!(
            rope_freq_base,
            rope_freq_scale,
            yarn_ext_factor,
            yarn_attn_factor,
            yarn_beta_fast,
            yarn_beta_slow,
            defrag_thold
        );
    }

    #[allow(
        clippy::too_many_lines,
        reason = "Retain the complete pinned enum/type inventory alongside its immutable independent control."
    )]
    fn append_types(value: &mut (impl FnMut(&str, u64) + ?Sized)) {
        macro_rules! scalar {
            ($name:literal, $kind:ty, $signed:expr) => {
                value(
                    concat!("type.", $name, ".size"),
                    usize_bits(size_of::<$kind>()),
                );
                value(
                    concat!("type.", $name, ".align"),
                    usize_bits(align_of::<$kind>()),
                );
                value(concat!("type.", $name, ".signed"), $signed);
            };
        }
        scalar!("i8", i8, 1);
        scalar!("i32", i32, 1);
        scalar!("u32", u32, 0);
        scalar!("i64", i64, 1);
        scalar!("u64", u64, 0);
        scalar!("usize", usize, 0);
        scalar!("bool", bool, 0);
        scalar!("f32", f32, 0);
        scalar!("llama_token", i32, 1);
        scalar!("llama_pos", i32, 1);
        scalar!("llama_seq_id", i32, 1);

        // Exact integer constants from the source-bound public C enums.
        value("enum.llama_split_mode.size", usize_bits(size_of::<i32>()));
        value("enum.llama_split_mode.signed", 1);
        value("enum.LLAMA_SPLIT_MODE_NONE", signed_bits(0));
        value("enum.LLAMA_SPLIT_MODE_LAYER", signed_bits(1));
        value("enum.LLAMA_SPLIT_MODE_ROW", signed_bits(2));
        value("enum.LLAMA_SPLIT_MODE_TENSOR", signed_bits(3));
        value("enum.llama_load_mode.size", usize_bits(size_of::<i32>()));
        value("enum.llama_load_mode.signed", 1);
        value("enum.LLAMA_LOAD_MODE_AUTO", signed_bits(-1));
        value("enum.LLAMA_LOAD_MODE_NONE", signed_bits(0));
        value("enum.LLAMA_LOAD_MODE_MMAP", signed_bits(1));
        value("enum.LLAMA_LOAD_MODE_MLOCK", signed_bits(2));
        value("enum.LLAMA_LOAD_MODE_MMAP_MLOCK", signed_bits(3));
        value("enum.LLAMA_LOAD_MODE_DIRECT_IO", signed_bits(4));
        value("enum.llama_context_type.size", usize_bits(size_of::<i32>()));
        value("enum.llama_context_type.signed", 1);
        value("enum.LLAMA_CONTEXT_TYPE_DEFAULT", signed_bits(0));
        value("enum.LLAMA_CONTEXT_TYPE_MTP", signed_bits(1));
        value(
            "enum.llama_rope_scaling_type.size",
            usize_bits(size_of::<i32>()),
        );
        value("enum.llama_rope_scaling_type.signed", 1);
        value("enum.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED", signed_bits(-1));
        value("enum.LLAMA_ROPE_SCALING_TYPE_NONE", signed_bits(0));
        value("enum.LLAMA_ROPE_SCALING_TYPE_LINEAR", signed_bits(1));
        value("enum.LLAMA_ROPE_SCALING_TYPE_YARN", signed_bits(2));
        value("enum.LLAMA_ROPE_SCALING_TYPE_LONGROPE", signed_bits(3));
        value("enum.LLAMA_ROPE_SCALING_TYPE_MAX_VALUE", signed_bits(3));
        value("enum.llama_pooling_type.size", usize_bits(size_of::<i32>()));
        value("enum.llama_pooling_type.signed", 1);
        value("enum.LLAMA_POOLING_TYPE_UNSPECIFIED", signed_bits(-1));
        value("enum.LLAMA_POOLING_TYPE_NONE", signed_bits(0));
        value("enum.LLAMA_POOLING_TYPE_MEAN", signed_bits(1));
        value("enum.LLAMA_POOLING_TYPE_CLS", signed_bits(2));
        value("enum.LLAMA_POOLING_TYPE_LAST", signed_bits(3));
        value("enum.LLAMA_POOLING_TYPE_RANK", signed_bits(4));
        value(
            "enum.llama_attention_type.size",
            usize_bits(size_of::<i32>()),
        );
        value("enum.llama_attention_type.signed", 1);
        value("enum.LLAMA_ATTENTION_TYPE_UNSPECIFIED", signed_bits(-1));
        value("enum.LLAMA_ATTENTION_TYPE_CAUSAL", signed_bits(0));
        value("enum.LLAMA_ATTENTION_TYPE_NON_CAUSAL", signed_bits(1));
        value(
            "enum.llama_flash_attn_type.size",
            usize_bits(size_of::<i32>()),
        );
        value("enum.llama_flash_attn_type.signed", 1);
        value("enum.LLAMA_FLASH_ATTN_TYPE_AUTO", signed_bits(-1));
        value("enum.LLAMA_FLASH_ATTN_TYPE_DISABLED", signed_bits(0));
        value("enum.LLAMA_FLASH_ATTN_TYPE_ENABLED", signed_bits(1));
        value("enum.ggml_type.size", usize_bits(size_of::<i32>()));
        value("enum.ggml_type.signed", 1);
        value("enum.GGML_TYPE_F32", signed_bits(0));
        value("enum.GGML_TYPE_F16", signed_bits(1));
        value("enum.GGML_TYPE_Q4_0", signed_bits(2));
        value("enum.GGML_TYPE_Q4_1", signed_bits(3));
        value("enum.GGML_TYPE_Q5_0", signed_bits(6));
        value("enum.GGML_TYPE_Q5_1", signed_bits(7));
        value("enum.GGML_TYPE_Q8_0", signed_bits(8));
        value("enum.GGML_TYPE_Q8_1", signed_bits(9));
        value("enum.GGML_TYPE_Q2_K", signed_bits(10));
        value("enum.GGML_TYPE_Q3_K", signed_bits(11));
        value("enum.GGML_TYPE_Q4_K", signed_bits(12));
        value("enum.GGML_TYPE_Q5_K", signed_bits(13));
        value("enum.GGML_TYPE_Q6_K", signed_bits(14));
        value("enum.GGML_TYPE_Q8_K", signed_bits(15));
        value("enum.GGML_TYPE_IQ2_XXS", signed_bits(16));
        value("enum.GGML_TYPE_IQ2_XS", signed_bits(17));
        value("enum.GGML_TYPE_IQ3_XXS", signed_bits(18));
        value("enum.GGML_TYPE_IQ1_S", signed_bits(19));
        value("enum.GGML_TYPE_IQ4_NL", signed_bits(20));
        value("enum.GGML_TYPE_IQ3_S", signed_bits(21));
        value("enum.GGML_TYPE_IQ2_S", signed_bits(22));
        value("enum.GGML_TYPE_IQ4_XS", signed_bits(23));
        value("enum.GGML_TYPE_I8", signed_bits(24));
        value("enum.GGML_TYPE_I16", signed_bits(25));
        value("enum.GGML_TYPE_I32", signed_bits(26));
        value("enum.GGML_TYPE_I64", signed_bits(27));
        value("enum.GGML_TYPE_F64", signed_bits(28));
        value("enum.GGML_TYPE_IQ1_M", signed_bits(29));
        value("enum.GGML_TYPE_BF16", signed_bits(30));
        value("enum.GGML_TYPE_TQ1_0", signed_bits(34));
        value("enum.GGML_TYPE_TQ2_0", signed_bits(35));
        value("enum.GGML_TYPE_MXFP4", signed_bits(39));
        value("enum.GGML_TYPE_NVFP4", signed_bits(40));
        value("enum.GGML_TYPE_Q1_0", signed_bits(41));
        value("enum.GGML_TYPE_Q2_0", signed_bits(42));
        value("enum.GGML_TYPE_PQ2_0", signed_bits(142));
        value("enum.GGML_TYPE_PTQ1_0", signed_bits(143));
        value("enum.GGML_TYPE_COUNT", signed_bits(144));
    }

    #[cfg(test)]
    mod tests {
        use std::cell::{Cell, RefCell};

        use super::*;

        std::thread_local! {
            static FAIL: Cell<&'static str> = const { Cell::new("") };
            static CALLS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
            static VALID: Cell<bool> = const { Cell::new(true) };
            static SCALE: Cell<f32> = const { Cell::new(1.3) };
            static ROW: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }

        fn called(name: &'static str) -> bool {
            CALLS.with(|calls| calls.borrow_mut().push(name));
            FAIL.with(|fail| fail.get() == name)
        }

        fn observed(condition: bool) {
            VALID.with(|valid| valid.set(valid.get() && condition));
        }

        unsafe extern "C-unwind" fn load_backend(path: *const c_char) -> *mut c_void {
            // SAFETY: The capture path retains this NUL-terminated CString
            // during synchronous backend registration and all dependent work.
            let path = unsafe { CStr::from_ptr(path) };
            observed(path.to_bytes().ends_with(b"ggml-cpu.dll"));
            if called("load_backend") {
                std::ptr::null_mut()
            } else {
                std::ptr::without_provenance_mut(4)
            }
        }

        extern "C-unwind" fn backend_init() {
            called("backend_init");
        }

        extern "C-unwind" fn backend_free() {
            called("backend_free");
        }

        unsafe extern "C-unwind" fn load_model(
            path: *const c_char,
            parameters: ModelParams,
        ) -> *mut c_void {
            // SAFETY: The capture path retains this live C-string through all
            // model/context work and calls the mock synchronously.
            let path = unsafe { CStr::from_ptr(path) };
            observed(
                path.to_bytes()
                    .ends_with(super::super::MODEL_NAME.as_bytes()),
            );
            observed(parameters.n_gpu_layers == 0 && parameters.load_mode == 1);
            observed(!parameters.use_extra_bufts && !parameters.load_mtp);
            if called("load_model") {
                std::ptr::null_mut()
            } else {
                std::ptr::without_provenance_mut(1)
            }
        }

        extern "C-unwind" fn free_model(pointer: *mut c_void) {
            observed(pointer.addr() == 1);
            called("free_model");
        }

        extern "C-unwind" fn vocab(pointer: *const c_void) -> *const c_void {
            observed(pointer.addr() == 1);
            if called("vocab") {
                std::ptr::null()
            } else {
                std::ptr::without_provenance(5)
            }
        }

        extern "C-unwind" fn vocab_count(pointer: *const c_void) -> i32 {
            observed(pointer.addr() == 5);
            if called("vocab_count") { 0 } else { 248_320 }
        }

        unsafe extern "C-unwind" fn load_adapter(
            model: *mut c_void,
            path: *const c_char,
        ) -> *mut c_void {
            observed(model.addr() == 1);
            // SAFETY: The actual collector borrows its retained NUL-terminated
            // adapter path until all matching object guards have dropped.
            let path = unsafe { CStr::from_ptr(path) };
            observed(
                path.to_bytes()
                    .ends_with(super::super::ADAPTER_NAME.as_bytes()),
            );
            if called("load_adapter") {
                std::ptr::null_mut()
            } else {
                std::ptr::without_provenance_mut(2)
            }
        }

        extern "C-unwind" fn free_adapter(pointer: *mut c_void) {
            observed(pointer.addr() == 2);
            called("free_adapter");
        }

        extern "C-unwind" fn init_context(
            model: *mut c_void,
            parameters: ContextParams,
        ) -> *mut c_void {
            observed(model.addr() == 1);
            observed(parameters.n_ctx == 8192 && parameters.n_batch == 128);
            observed(parameters.n_ubatch == 64 && parameters.n_seq_max == 1);
            observed(parameters.n_rs_seq == 0 && parameters.n_threads == 4);
            observed(parameters.n_threads_batch == 4);
            observed(parameters.type_k == 1 && parameters.type_v == 1);
            observed(parameters.flash_attn_type == 0);
            observed(!parameters.offload_kqv && !parameters.op_offload && parameters.no_perf);
            if called("init_context") {
                std::ptr::null_mut()
            } else {
                std::ptr::without_provenance_mut(3)
            }
        }

        extern "C-unwind" fn free_context(pointer: *mut c_void) {
            observed(pointer.addr() == 3);
            called("free_context");
        }

        unsafe extern "C-unwind" fn set_adapter(
            context: *mut c_void,
            adapters: *mut *mut c_void,
            count: usize,
            scales: *mut f32,
        ) -> i32 {
            observed(context.addr() == 3 && count == 1);
            // SAFETY: The collector supplies one live initialized pointer and
            // scale; this synchronous mock does not retain either borrowed span.
            observed(unsafe { (*adapters).addr() == 2 });
            // SAFETY: Same complete single-element scale span.
            observed(unsafe { (*scales).to_bits() == SCALE.with(Cell::get).to_bits() });
            i32::from(called("set_adapter"))
        }

        unsafe extern "C-unwind" fn one_batch(token: *mut i32, count: i32) -> Batch {
            called("batch_one");
            observed(count == 1);
            // SAFETY: The caller borrows one initialized input token until the
            // batch's synchronous decode has returned.
            observed(unsafe { *token == INPUT_TOKEN });
            Batch {
                n_tokens: count,
                token,
                embd: std::ptr::null_mut(),
                pos: std::ptr::null_mut(),
                n_seq_id: std::ptr::null_mut(),
                seq_id: std::ptr::null_mut(),
                logits: std::ptr::null_mut(),
            }
        }

        unsafe extern "C-unwind" fn decode(context: *mut c_void, batch: Batch) -> i32 {
            observed(context.addr() == 3 && batch.n_tokens == 1);
            // SAFETY: This batch borrows the actual collector's one live token.
            observed(unsafe { *batch.token == INPUT_TOKEN });
            i32::from(called("decode"))
        }

        extern "C-unwind" fn logits(context: *mut c_void, index: i32) -> *mut f32 {
            observed(context.addr() == 3 && index == -1);
            if called("logits") {
                std::ptr::null_mut()
            } else {
                ROW.with(|row| row.borrow_mut().as_mut_ptr())
            }
        }

        extern "C-unwind" fn state_size(context: *mut c_void, sequence: i32) -> usize {
            observed(context.addr() == 3 && sequence == 0);
            called("state_size");
            FAIL.with(|fail| match fail.get() {
                "state_zero" => 0,
                "state_oversized" => MAX_STATE + 1,
                _ => 16,
            })
        }

        unsafe extern "C-unwind" fn state_data(
            context: *mut c_void,
            data: *mut u8,
            size: usize,
            sequence: i32,
        ) -> usize {
            observed(context.addr() == 3 && sequence == 0 && size == 16);
            // SAFETY: The actual collector allocates the complete initialized
            // extent returned by this test's state_size before this call.
            unsafe { std::slice::from_raw_parts_mut(data, size) }.fill(0x5a);
            if called("state_data") { size - 1 } else { size }
        }

        fn mock_api() -> Api<'static> {
            Api {
                backend_init,
                backend_free,
                load_model,
                free_model,
                init_context,
                free_context,
                vocab,
                vocab_count,
                load_adapter,
                free_adapter,
                set_adapter,
                decode,
                logits,
                state_size,
                state_data,
                load_backend,
                _libraries: PhantomData,
            }
        }

        const fn zero_model_params() -> ModelParams {
            ModelParams {
                dspark_head_source: std::ptr::null(),
                devices: std::ptr::null_mut(),
                tensor_buft_overrides: std::ptr::null(),
                n_gpu_layers: 0,
                split_mode: 0,
                load_mode: 0,
                main_gpu: 0,
                tensor_split: std::ptr::null(),
                progress_callback: None,
                progress_callback_user_data: std::ptr::null_mut(),
                kv_overrides: std::ptr::null(),
                vocab_only: false,
                check_tensors: false,
                use_extra_bufts: false,
                no_host: false,
                no_alloc: false,
                load_mtp: false,
            }
        }

        const fn zero_context_params() -> ContextParams {
            ContextParams {
                n_ctx: 0,
                n_batch: 0,
                n_ubatch: 0,
                n_seq_max: 0,
                n_rs_seq: 0,
                n_outputs_max: 0,
                n_outputs_max_per_seq: 0,
                n_threads: 0,
                n_threads_batch: 0,
                ctx_type: 0,
                rope_scaling_type: 0,
                pooling_type: 0,
                attention_type: 0,
                flash_attn_type: 0,
                rope_freq_base: 0.0,
                rope_freq_scale: 0.0,
                yarn_ext_factor: 0.0,
                yarn_attn_factor: 0.0,
                yarn_beta_fast: 0.0,
                yarn_beta_slow: 0.0,
                yarn_orig_ctx: 0,
                defrag_thold: 0.0,
                cb_eval: None,
                cb_eval_user_data: std::ptr::null_mut(),
                type_k: 0,
                type_v: 0,
                path_kv_mean_center: std::ptr::null(),
                abort_callback: None,
                abort_callback_data: std::ptr::null_mut(),
                embeddings: false,
                offload_kqv: false,
                no_perf: false,
                op_offload: false,
                swa_full: false,
                kv_unified: false,
                samplers: std::ptr::null_mut(),
                n_samplers: 0,
                ctx_other: std::ptr::null_mut(),
            }
        }

        fn mock_defaults() -> Defaults<'static> {
            Defaults {
                model: zero_model_params(),
                context: zero_context_params(),
                one_batch,
                _library: PhantomData,
            }
        }

        struct Directory(std::path::PathBuf);

        impl Directory {
            fn new(label: &str) -> io::Result<Self> {
                let stamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(io::Error::other)?
                    .as_nanos();
                let path = std::env::temp_dir().join(format!(
                    "Bonsai-RustCollector-{}-{stamp}-{label}",
                    std::process::id(),
                ));
                std::fs::create_dir(&path)?;
                Ok(Self(path))
            }
        }

        impl Drop for Directory {
            fn drop(&mut self) {
                // This one exact freshly created task directory contains only
                // files written by this test; no arbitrary input is traversed.
                for name in [
                    "logits-0.f32le",
                    "state-0.native-seq",
                    "native-capture.json",
                ] {
                    let _ = std::fs::remove_file(self.0.join(name));
                }
                let _ = std::fs::remove_dir(&self.0);
            }
        }

        fn reset(fail: &'static str) {
            FAIL.with(|value| value.set(fail));
            CALLS.with(|calls| calls.borrow_mut().clear());
            VALID.with(|value| value.set(true));
            SCALE.with(|value| value.set(1.3));
            ROW.with(|row| {
                let mut row = row.borrow_mut();
                *row = vec![-1.0; VOCABULARY];
                row[7] = 1.0;
                if fail == "nonfinite" {
                    row[17] = f32::NAN;
                }
            });
        }

        fn mock_capture(
            directory: &Directory,
            output: &mut (impl io::Write + ?Sized),
        ) -> io::Result<()> {
            capture(
                &mock_api(),
                &mock_defaults(),
                Path::new("C:/runtime"),
                &Path::new("C:/models").join(super::super::MODEL_NAME),
                &directory.0,
                Some((
                    &Path::new("C:/adapters").join(super::super::ADAPTER_NAME),
                    1.3,
                )),
                output,
            )
        }

        #[test]
        #[allow(
            clippy::too_many_lines,
            reason = "Retain the full native failure/release schedule as one comparable table."
        )]
        fn every_native_capture_failure_releases_only_acquired_dependencies_in_order()
        -> io::Result<()> {
            for (failure, releases) in [
                ("load_backend", &[][..]),
                ("load_model", &["backend_free"][..]),
                ("vocab", &["free_model", "backend_free"][..]),
                ("vocab_count", &["free_model", "backend_free"][..]),
                ("load_adapter", &["free_model", "backend_free"][..]),
                (
                    "init_context",
                    &["free_adapter", "free_model", "backend_free"][..],
                ),
                (
                    "set_adapter",
                    &["free_context", "free_adapter", "free_model", "backend_free"][..],
                ),
                (
                    "decode",
                    &["free_context", "free_adapter", "free_model", "backend_free"][..],
                ),
                (
                    "logits",
                    &["free_context", "free_adapter", "free_model", "backend_free"][..],
                ),
                (
                    "state_zero",
                    &["free_context", "free_adapter", "free_model", "backend_free"][..],
                ),
                (
                    "state_oversized",
                    &["free_context", "free_adapter", "free_model", "backend_free"][..],
                ),
                (
                    "state_data",
                    &["free_context", "free_adapter", "free_model", "backend_free"][..],
                ),
                (
                    "nonfinite",
                    &["free_context", "free_adapter", "free_model", "backend_free"][..],
                ),
            ] {
                reset(failure);
                let directory = Directory::new(failure)?;
                let mut output = Vec::new();
                assert!(mock_capture(&directory, &mut output).is_err(), "{failure}");
                assert_eq!(output, []);
                assert!(VALID.with(Cell::get), "{failure}");
                let actual: Vec<_> = CALLS.with(|calls| {
                    calls
                        .borrow()
                        .iter()
                        .copied()
                        .filter(|name| name.starts_with("free_") || *name == "backend_free")
                        .collect()
                });
                assert_eq!(actual, releases, "{failure}");
                assert_eq!(std::fs::read_dir(&directory.0)?.count(), 0);
            }
            Ok(())
        }

        #[test]
        fn successful_capture_keeps_exact_controls_outputs_and_release_order() -> io::Result<()> {
            reset("");
            let directory = Directory::new("success")?;
            let mut output = Vec::new();
            mock_capture(&directory, &mut output)?;
            assert!(VALID.with(Cell::get));
            assert_eq!(
                String::from_utf8(output).map_err(io::Error::other)?,
                "{\"position\":0,\"inputToken\":248045,\"greedyToken\":7,\"logitsCount\":248320,\"sequenceStateBytes\":16}\n"
            );
            assert_eq!(
                std::fs::read(directory.0.join("state-0.native-seq"))?,
                vec![0x5a; 16]
            );
            let logits = std::fs::read(directory.0.join("logits-0.f32le"))?;
            assert_eq!(logits.len(), VOCABULARY * 4);
            assert_eq!(&logits[7 * 4..8 * 4], 1.0_f32.to_le_bytes());
            assert_eq!(&logits[..4], (-1.0_f32).to_le_bytes());
            let record = ROW.with(|row| token_record(0, INPUT_TOKEN, 16, &row.borrow()))?;
            assert_eq!(
                std::fs::read_to_string(directory.0.join("native-capture.json"))?,
                report(&record, Some(1.3))
            );
            CALLS.with(|calls| {
                assert_eq!(
                    &calls.borrow()[calls.borrow().len() - 4..],
                    ["free_context", "free_adapter", "free_model", "backend_free"]
                );
            });
            Ok(())
        }

        #[test]
        fn baseline_omits_adapter_calls_and_loaded_zero_applies_exact_zero() -> io::Result<()> {
            for selected in [None, Some(0.0_f32)] {
                reset("");
                SCALE.with(|value| value.set(0.0));
                let directory = Directory::new("adapter-control")?;
                let path = Path::new("C:/adapters").join(super::super::ADAPTER_NAME);
                capture(
                    &mock_api(),
                    &mock_defaults(),
                    Path::new("C:/runtime"),
                    &Path::new("C:/models").join(super::super::MODEL_NAME),
                    &directory.0,
                    selected.map(|scale| (path.as_path(), scale)),
                    &mut Vec::new(),
                )?;
                assert!(VALID.with(Cell::get));
                CALLS.with(|calls| {
                    let calls = calls.borrow();
                    for name in ["load_adapter", "set_adapter", "free_adapter"] {
                        assert_eq!(
                            calls.iter().filter(|&&call| call == name).count(),
                            usize::from(selected.is_some())
                        );
                    }
                    let releases: Vec<_> = calls
                        .iter()
                        .copied()
                        .filter(|name| name.starts_with("free_") || *name == "backend_free")
                        .collect();
                    assert_eq!(
                        releases,
                        if selected.is_some() {
                            vec!["free_context", "free_adapter", "free_model", "backend_free"]
                        } else {
                            vec!["free_context", "free_model", "backend_free"]
                        }
                    );
                });
                let record = ROW.with(|row| token_record(0, INPUT_TOKEN, 16, &row.borrow()))?;
                assert_eq!(
                    std::fs::read_to_string(directory.0.join("native-capture.json"))?,
                    report(&record, selected)
                );
            }
            Ok(())
        }

        #[test]
        fn output_failure_preserves_written_evidence_and_releases_native_state() -> io::Result<()> {
            struct Refuse;
            impl io::Write for Refuse {
                fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                    Err(io::Error::other("injected output failure"))
                }
                fn flush(&mut self) -> io::Result<()> {
                    Ok(())
                }
            }
            reset("");
            let directory = Directory::new("stdout-failure")?;
            assert!(mock_capture(&directory, &mut Refuse).is_err());
            assert!(directory.0.join("logits-0.f32le").is_file());
            assert!(directory.0.join("state-0.native-seq").is_file());
            assert!(!directory.0.join("native-capture.json").exists());
            CALLS.with(|calls| {
                assert_eq!(
                    &calls.borrow()[calls.borrow().len() - 4..],
                    ["free_context", "free_adapter", "free_model", "backend_free"]
                );
            });
            Ok(())
        }

        #[test]
        fn snapshot_collisions_retain_existing_and_completed_evidence_with_native_cleanup()
        -> io::Result<()> {
            for (collision, stdout_written, completed) in [
                ("logits-0.f32le", false, &[][..]),
                ("state-0.native-seq", false, &["logits-0.f32le"][..]),
                (
                    "native-capture.json",
                    true,
                    &["logits-0.f32le", "state-0.native-seq"][..],
                ),
            ] {
                reset("");
                let directory = Directory::new("collision")?;
                std::fs::write(directory.0.join(collision), b"original evidence")?;
                let mut output = Vec::new();
                assert!(mock_capture(&directory, &mut output).is_err());
                assert_eq!(
                    std::fs::read(directory.0.join(collision))?,
                    b"original evidence"
                );
                assert_eq!(!output.is_empty(), stdout_written);
                for name in completed {
                    assert!(directory.0.join(name).is_file());
                }
                assert!(VALID.with(Cell::get));
                CALLS.with(|calls| {
                    let calls = calls.borrow();
                    assert_eq!(
                        &calls[calls.len() - 4..],
                        ["free_context", "free_adapter", "free_model", "backend_free"]
                    );
                });
            }
            Ok(())
        }

        #[test]
        fn snapshot_creation_preserves_original_bytes_and_refuses_overwrite() -> io::Result<()> {
            struct Cleanup(std::path::PathBuf);
            impl Drop for Cleanup {
                fn drop(&mut self) {
                    let _ = std::fs::remove_file(&self.0);
                }
            }
            let path = std::env::temp_dir().join(format!(
                "Bonsai-RustCollector-{}-{}.bin",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(io::Error::other)?
                    .as_nanos(),
            ));
            let _cleanup = Cleanup(path.clone());
            let data: Vec<_> = (0_u32..1_048_577).flat_map(u32::to_le_bytes).collect();
            write_new(&path, &data)?;
            assert_eq!(std::fs::read(&path)?, data);
            assert!(write_new(&path, b"overwrite").is_err());
            assert_eq!(std::fs::read(&path)?, data);
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let result = Request::parse(&std::env::args_os().collect::<Vec<_>>())
        .and_then(|request| native::run(&request, &mut io::stdout().lock()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(
                io::stderr().lock(),
                "Native correctness capture failed: {error}"
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collector_rejects_unsupported_and_ambiguous_paths_before_loading() {
        for path in [
            "",
            "relative",
            "C:/",
            "C:/../runtime",
            "C:/%LOCALAPPDATA%/runtime",
        ] {
            assert!(!absolute(OsStr::new(path)));
        }
        assert!(absolute(OsStr::new("C:/runtime with spaces")));
        assert!(absolute(OsStr::new("C:\\runtime with spaces")));
        for path in ["C:/runtime/", "C:/runtime/.", "C:/runtime\\", "C:/Runtime"] {
            assert!(!basename_is(OsStr::new(path), "runtime"));
        }
        assert!(basename_is(OsStr::new("C:/runtime"), "runtime"));
        assert!(Request::parse(&["collector".into(), "--abi-probe".into()]).is_err());
        assert!(
            Request::parse(&[
                "collector".into(),
                "--abi-probe".into(),
                "C:/wrong-runtime".into(),
            ])
            .is_err()
        );
    }

    #[test]
    fn selected_adapter_conditions_require_exact_unambiguous_arguments() -> io::Result<()> {
        let mut arguments = vec![
            "collector".into(),
            "capture".into(),
            format!("C:/runtime/{COMMIT}").into(),
            format!("C:/models/{MODEL_NAME}").into(),
            std::env::temp_dir().into_os_string(),
            format!("C:/adapters/{ADAPTER_NAME}").into(),
            "1.3".into(),
        ];
        for scale in ["1.3", "0"] {
            arguments[6] = scale.into();
            let parsed = Request::parse(&arguments)?;
            let Mode::Capture {
                adapter: Some((_, actual)),
                ..
            } = parsed.mode
            else {
                return Err(io::Error::other("adapter condition was lost"));
            };
            assert_eq!(
                actual.to_bits(),
                if scale == "1.3" { 1.3_f32 } else { 0.0_f32 }.to_bits()
            );
        }
        for scale in ["0.0", "-0", "nan", "NaN", "inf", "2", "1.30"] {
            arguments[6] = scale.into();
            assert!(Request::parse(&arguments).is_err());
        }
        arguments[5] = "none".into();
        arguments[6] = "0".into();
        assert!(matches!(
            Request::parse(&arguments)?.mode,
            Mode::Capture { adapter: None, .. }
        ));
        arguments[6] = "1.3".into();
        assert!(Request::parse(&arguments).is_err());
        Ok(())
    }

    #[test]
    fn token_control_preserves_first_finite_maximum_and_exact_json() -> io::Result<()> {
        let mut logits = vec![f32::NEG_INFINITY; VOCABULARY];
        assert!(token_record(0, INPUT_TOKEN, 1, &logits).is_err());
        logits.fill(-0.0);
        logits[11] = 2.0;
        logits[12] = 2.0;
        let record = token_record(0, INPUT_TOKEN, 42, &logits)?;
        assert_eq!(
            record,
            "{\"position\":0,\"inputToken\":248045,\"greedyToken\":11,\"logitsCount\":248320,\"sequenceStateBytes\":42}"
        );
        assert!(report(&record, Some(1.3)).ends_with(&format!("\"steps\":[{record}]}}\n")));
        for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            logits[17] = invalid;
            assert!(token_record(0, INPUT_TOKEN, 1, &logits).is_err());
        }
        assert!(token_record(0, INPUT_TOKEN, 1, &[]).is_err());
        Ok(())
    }
}
