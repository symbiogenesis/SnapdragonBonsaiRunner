//! M1 request policy, bounded HTTP I/O and explicit development orchestration.
//!
//! `reception` bounds one supplied stream while preserving header multiplicity.
//! `response` frames a bounded, already HTTP-decoded backend response.
//! `backend` sends canonical requests and decodes HTTP on supplied private streams.
//! `scheduler` bounds reservations and a single active request; `supervisor`
//! joins reception, exact counting, generation and disconnect cancellation.
//! `service` can explicitly bind a numeric loopback listener for development.
//! `runtime` supplies an explicit development runner with bounded concurrency.
//! `launcher` explicitly owns a pinned development backend on Windows, using
//! separate audited Win32 dependencies for process and credential operations.
//! Backend bypass prevention and daily OS isolation still require qualification.
//! This library alone is not a qualified HTTP or process-isolation boundary.
#![forbid(unsafe_code)]

pub mod artifacts;
pub mod backend;
mod configuration;
pub mod deadline;
#[cfg(windows)]
mod inference;
pub mod launch_policy;
#[cfg(windows)]
pub mod launcher;
#[cfg(windows)]
pub mod owner_shutdown;
#[cfg(windows)]
pub mod pipe_transport;
pub mod reception;
mod request_buffer;
pub mod response;
pub mod runtime;
pub mod scheduler;
pub mod service;
pub mod supervisor;
mod trace;
pub mod transport;
mod wire;

use serde::{Deserialize, Deserializer, Serialize, de};
use std::{
    borrow::Cow,
    cell::RefCell,
    collections::VecDeque,
    fmt,
    marker::PhantomData,
    sync::{Arc, Mutex},
};
use subtle::ConstantTimeEq;

mod chat_controls;

const IMAGE_VALIDATION_CACHE_CAPACITY: usize = 64;

#[derive(Default)]
struct ValidatedImageCache(Mutex<VecDeque<[u8; 32]>>);

impl ValidatedImageCache {
    fn new() -> Self {
        Self(Mutex::new(VecDeque::new()))
    }

    fn contains_and_touch(&self, digest: &[u8; 32]) -> bool {
        let Ok(mut order) = self.0.lock() else {
            return false;
        };
        let Some(pos) = order.iter().position(|entry| entry == digest) else {
            return false;
        };
        if pos + 1 != order.len()
            && let Some(found) = order.remove(pos)
        {
            order.push_back(found);
        }
        true
    }

    fn insert(&self, digest: [u8; 32]) {
        let Ok(mut order) = self.0.lock() else {
            return;
        };
        if let Some(pos) = order.iter().position(|entry| entry == &digest) {
            if pos + 1 != order.len()
                && let Some(found) = order.remove(pos)
            {
                order.push_back(found);
            }
            return;
        }
        if order.len() >= IMAGE_VALIDATION_CACHE_CAPACITY {
            order.pop_front();
        }
        order.push_back(digest);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.0.lock().map(|order| order.len()).unwrap_or(0)
    }
}

thread_local! {
    static ACTIVE_IMAGE_CACHE: RefCell<Option<Arc<ValidatedImageCache>>> =
        const { RefCell::new(None) };
}

struct ActiveImageCacheGuard {
    previous: Option<Arc<ValidatedImageCache>>,
}

impl ActiveImageCacheGuard {
    fn enter(cache: &Arc<ValidatedImageCache>) -> Self {
        let previous = ACTIVE_IMAGE_CACHE.with(|slot| {
            slot.try_borrow_mut()
                .ok()
                .and_then(|mut guard| guard.replace(Arc::clone(cache)))
        });
        Self { previous }
    }
}

impl Drop for ActiveImageCacheGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        ACTIVE_IMAGE_CACHE.with(|slot| {
            if let Ok(mut guard) = slot.try_borrow_mut() {
                *guard = previous;
            }
        });
    }
}

#[cfg(windows)]
fn image_url_sha256(url: &str) -> Option<[u8; 32]> {
    bonsai_windows_credentials::Sha256::digest_bytes(url.as_bytes()).ok()
}

#[cfg(not(windows))]
const fn image_url_sha256(_url: &str) -> Option<[u8; 32]> {
    None
}

/// Largest accepted client or canonical backend request body in bytes.
///
/// The native UI matches this bound. The pinned native runtime also limits
/// worker frames and tokenizer input independently; a larger selected token
/// capacity does not authorize larger serialized requests.
pub const MAX_BODY_BYTES: usize = 1024 * 1024;
/// Largest accepted multimodal client or canonical backend request body in bytes.
pub const MAX_MULTIMODAL_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Largest accepted number of image parts across all messages in one request.
pub const MAX_REQUEST_IMAGES: usize = 24;
/// Largest accepted decoded image payload size per `image_url` data URI.
pub const MAX_IMAGE_DATA_BYTES: usize = 12 * 1024 * 1024;
/// Largest accepted HTTP header block in bytes.
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
/// Largest accepted number of HTTP header fields, including duplicates.
pub const MAX_HEADERS: usize = 64;
/// Largest accepted number of messages in one chat history.
pub const MAX_MESSAGES: usize = 128;
/// Largest accepted number of text content parts in one message.
pub const MAX_CONTENT_PARTS: usize = 128;
/// Stable public alias for the broker's already selected and verified model.
pub const MODEL_ALIAS: &str = "bonsai";
/// Largest allowed completion token budget.
pub const MAX_COMPLETION_TOKENS: u32 = 4096;
/// Historical fixed context used by nonlaunching fixtures and legacy runtimes.
pub const CONTEXT_TOKENS: usize = 8192;
/// Context reserved for template accounting differences.
pub const TEMPLATE_MARGIN_TOKENS: usize = 64;

/// Declared inference capabilities of a verified broker profile.
///
/// Native speech recognition/synthesis belongs to the desktop client and does
/// not expand these model capabilities. Media parts remain rejected unless a
/// verified matching model/projector and vision context admission are active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ModelCapabilities {
    /// Stable public model alias; this never selects a caller-provided model.
    pub id: &'static str,
    /// Supported inference inputs, independent of native speech facilities.
    pub input_modalities: &'static [&'static str],
    /// Supported inference outputs, independent of native speech facilities.
    pub output_modalities: &'static [&'static str],
    /// Total prompt, completion and reserved context bound.
    pub context_tokens: usize,
    /// Maximum requested completion, including model reasoning.
    pub max_completion_tokens: u32,
}

/// Legacy default capabilities; use [`RequestPolicy::capabilities`] for a session.
pub const MODEL_CAPABILITIES: ModelCapabilities = ModelCapabilities {
    id: MODEL_ALIAS,
    input_modalities: &["text"],
    output_modalities: &["text"],
    context_tokens: CONTEXT_TOKENS,
    max_completion_tokens: MAX_COMPLETION_TOKENS,
};

/// Deliberately contains no input values, parser diagnostics, keys or prompts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejection {
    /// The private endpoint port or credential format is invalid.
    Configuration,
    /// Header count, size, multiplicity or forwarding metadata is invalid.
    Headers,
    /// The private authorization credential is missing or invalid.
    Unauthorized,
    /// The Host header does not identify the private endpoint.
    Host,
    /// The supplied Origin header does not match the private endpoint.
    Origin,
    /// The HTTP method, version or request target is unsupported.
    Route,
    /// The request has unsupported or ambiguous HTTP framing.
    Framing,
    /// The request does not declare the supported JSON content type.
    ContentType,
    /// The declared, actual or canonical body length is invalid or exceeds the cap.
    BodySize,
    /// The body does not match the strict chat schema or role sequence.
    ChatSchema,
    /// Supplied text contains a pinned model control or user-defined spelling.
    ChatControlTokens,
    /// The requested completion token budget is outside the allowed range.
    CompletionLimit,
    /// The trusted counter could not provide a positive prompt token count.
    TokenCountUnavailable,
    /// The prompt, completion and template margin exceed the context budget.
    ContextLimit,
}

#[derive(Clone, Copy)]
pub(crate) struct ResidualProjectionPolicy {
    pub(crate) default_enabled: bool,
    pub(crate) default_scale_tenths: u8,
    pub(crate) default_norm_preserving: bool,
    pub(crate) threshold_supported: bool,
    pub(crate) is_v2: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CognitiveControls {
    Fixed,
    // The native Windows launcher authenticates these capabilities; portable
    // builds retain the variants only for model-free request policy tests.
    #[cfg(any(windows, test))]
    CompactTopKOne,
    #[cfg(any(windows, test))]
    CompactSampledTopK,
    Full,
}

/// No Debug/Serialize implementation: credentials must not enter diagnostics.
pub struct RequestPolicy {
    authority: String,
    origin: String,
    authorization: [u8; 71], // "Bearer " + 64 lowercase hex characters
    daisyrose_lora: bool,
    daisyrose_default_scale_tenths: u8,
    extra_lora_slots: u8,
    pub(crate) residual_projection: Option<ResidualProjectionPolicy>,
    context_tokens: usize,
    pub(crate) vision: bool,
    pub(crate) cognitive_controls: CognitiveControls,
    pub(crate) suffix_speculation: bool,
    image_cache: Arc<ValidatedImageCache>,
}

impl Drop for RequestPolicy {
    fn drop(&mut self) {
        scrub_bytes(&mut self.authorization);
    }
}

pub(crate) fn scrub_bytes(bytes: &mut [u8]) {
    bytes.fill(0);
    std::hint::black_box(&*bytes);
}

pub(crate) fn bearer_header(key: &[u8]) -> Option<[u8; 71]> {
    if !configuration::is_valid_bearer_key(key) {
        return None;
    }
    let mut header = [0; 71];
    header[..7].copy_from_slice(b"Bearer ");
    header[7..].copy_from_slice(key);
    Some(header)
}

const fn max_body_bytes_for(vision: bool) -> usize {
    if vision {
        MAX_MULTIMODAL_BODY_BYTES
    } else {
        MAX_BODY_BYTES
    }
}

impl RequestPolicy {
    /// The launcher must supply 32 cryptographically random bytes encoded as
    /// lowercase hex. Format validation here cannot establish randomness or ACLs.
    ///
    /// # Errors
    /// Returns [`Rejection::Configuration`] for a privileged port or invalid key.
    pub fn new(port: u16, key: &str) -> Result<Self, Rejection> {
        let Some(authorization) = (port >= 1024)
            .then(|| bearer_header(key.as_bytes()))
            .flatten()
        else {
            return Err(Rejection::Configuration);
        };
        let authority = format!("127.0.0.1:{port}");
        Ok(Self {
            origin: format!("http://{authority}"),
            authority,
            authorization,
            daisyrose_lora: false,
            daisyrose_default_scale_tenths: 0,
            extra_lora_slots: 0,
            residual_projection: None,
            context_tokens: CONTEXT_TOKENS,
            vision: false,
            cognitive_controls: CognitiveControls::Fixed,
            suffix_speculation: false,
            image_cache: Arc::new(ValidatedImageCache::new()),
        })
    }

    #[cfg(all(test, windows))]
    pub(crate) fn validated_image_cache_len(&self) -> usize {
        self.image_cache.len()
    }

    /// Construct a policy for an already selected and verified model context.
    ///
    /// The trusted owner must pass the same bound to runtime construction and
    /// readiness verification. Client requests cannot change this selection.
    ///
    /// # Errors
    /// Rejects invalid credentials, ports or contexts outside model metadata.
    pub fn with_context_tokens(
        port: u16,
        key: &str,
        context_tokens: usize,
    ) -> Result<Self, Rejection> {
        if !(1..=bonsai_cpu_policy::context::MODEL_CONTEXT_TOKENS).contains(&context_tokens) {
            return Err(Rejection::Configuration);
        }
        let mut policy = Self::new(port, key)?;
        policy.context_tokens = context_tokens;
        Ok(policy)
    }

    /// Enable or disable bounded multimodal image inputs for this session policy.
    #[must_use]
    pub const fn with_vision(mut self, vision: bool) -> Self {
        self.vision = vision;
        self
    }

    /// Maximum serialized client or canonical backend body length admitted.
    #[must_use]
    pub const fn max_body_bytes(&self) -> usize {
        max_body_bytes_for(self.vision)
    }

    /// Capabilities for the owner's actual immutable context selection.
    #[must_use]
    pub const fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            input_modalities: if self.vision {
                &["text", "image"]
            } else {
                &["text"]
            },
            context_tokens: self.context_tokens,
            ..MODEL_CAPABILITIES
        }
    }

    /// Check the parsed head before the transport accepts a bounded body.
    /// Only HTTP/1.1 origin-form POST /v1/chat/completions is supported.
    /// OPTIONS, readiness, UI, tokenization and administrative routes are closed.
    ///
    /// # Errors
    /// Returns a value-free [`Rejection`] for invalid credentials, headers, route,
    /// content type, framing or body length.
    pub fn check_head(&self, head: &RequestHead) -> Result<AuthorizedHead, Rejection> {
        if head.headers.len() > MAX_HEADERS {
            return Err(Rejection::Headers);
        }
        let mut wire_headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
        for (slot, (name, value)) in wire_headers.iter_mut().zip(&head.headers) {
            slot.name = name.as_str();
            slot.value = value.as_slice();
        }
        self.check_wire_headers_with(&wire_headers[..head.headers.len()], || {
            if head.method != "POST"
                || head.version != HttpVersion::Http11
                || head.target != "/v1/chat/completions"
            {
                return Err(Rejection::Route);
            }
            Ok(())
        })
    }

    pub(crate) fn check_wire_headers(
        &self,
        headers: &[httparse::Header<'_>],
    ) -> Result<AuthorizedHead, Rejection> {
        self.check_wire_headers_with(headers, || Ok(()))
    }

    fn check_wire_headers_with(
        &self,
        headers: &[httparse::Header<'_>],
        check_request_line: impl FnOnce() -> Result<(), Rejection>,
    ) -> Result<AuthorizedHead, Rejection> {
        if headers.len() > MAX_HEADERS
            || encoded_header_bytes(headers).is_none_or(|n| n > MAX_HEADER_BYTES)
        {
            return Err(Rejection::Headers);
        }
        let auth =
            wire::singleton_slice(headers, "authorization")?.ok_or(Rejection::Unauthorized)?;
        if !bool::from(auth.ct_eq(self.authorization.as_slice())) {
            return Err(Rejection::Unauthorized);
        }
        if wire::singleton_slice(headers, "host")? != Some(self.authority.as_bytes()) {
            return Err(Rejection::Host);
        }
        if let Some(origin) = wire::singleton_slice(headers, "origin")?
            && origin != self.origin.as_bytes()
        {
            return Err(Rejection::Origin);
        }
        check_request_line()?;
        for name in [
            "transfer-encoding",
            "content-encoding",
            "trailer",
            "expect",
            "upgrade",
        ] {
            if wire::has_header(headers, name) {
                return Err(Rejection::Framing);
            }
        }
        if has_forwarded_header(headers) {
            return Err(Rejection::Headers);
        }
        if let Some(connection) = wire::singleton_slice(headers, "connection")?
            && !connection.eq_ignore_ascii_case(b"close")
            && !connection.eq_ignore_ascii_case(b"keep-alive")
        {
            return Err(Rejection::Framing);
        }
        let content_type =
            wire::singleton_slice(headers, "content-type")?.ok_or(Rejection::ContentType)?;
        if !content_type.eq_ignore_ascii_case(b"application/json")
            && !content_type.eq_ignore_ascii_case(b"application/json; charset=utf-8")
        {
            return Err(Rejection::ContentType);
        }
        let length = wire::singleton_slice(headers, "content-length")?.ok_or(Rejection::Framing)?;
        let length = wire::content_length(length).map_err(|error| match error {
            wire::LengthError::Syntax => Rejection::Framing,
            wire::LengthError::Overflow => Rejection::BodySize,
        })?;
        if length == 0 || length > self.max_body_bytes() {
            return Err(Rejection::BodySize);
        }
        Ok(AuthorizedHead {
            length,
            daisyrose_lora: self.daisyrose_lora,
            daisyrose_default_scale_tenths: self.daisyrose_default_scale_tenths,
            extra_lora_slots: self.extra_lora_slots,
            residual_projection: self.residual_projection,
            context_tokens: self.context_tokens,
            vision: self.vision,
            cognitive_controls: self.cognitive_controls,
            suffix_speculation: self.suffix_speculation,
            image_cache: Arc::clone(&self.image_cache),
        })
    }
}

/// HTTP protocol version carried by a [`RequestHead`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HttpVersion {
    /// HTTP/1.0.
    Http10,
    /// HTTP/1.1.
    Http11,
    /// HTTP/2.
    Http2,
}

/// Owned HTTP request head for direct [`RequestPolicy::check_head`] validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestHead {
    /// Raw HTTP request method (for example `"POST"`).
    pub method: String,
    /// Raw request target before any URI normalization.
    pub target: String,
    /// Protocol version.
    pub version: HttpVersion,
    /// Ordered header name/value pairs preserving duplicates.
    pub headers: Vec<(String, Vec<u8>)>,
}

impl RequestHead {
    /// Construct an HTTP/1.1 `POST` request head for `target` with no headers.
    #[must_use]
    pub fn post(target: impl Into<String>) -> Self {
        Self {
            method: "POST".to_owned(),
            target: target.into(),
            version: HttpVersion::Http11,
            headers: Vec::new(),
        }
    }

    /// Append a header entry and return `self` for builder-style setup.
    #[must_use]
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<Vec<u8>>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Replace all headers matching `name` ASCII-case-insensitively with one entry.
    pub fn set_header(&mut self, name: impl Into<String>, value: impl Into<Vec<u8>>) {
        let name = name.into();
        self.headers
            .retain(|(existing, _)| !existing.eq_ignore_ascii_case(&name));
        self.headers.push((name, value.into()));
    }

    /// Append a header entry without removing existing entries of the same name.
    pub fn append_header(&mut self, name: impl Into<String>, value: impl Into<Vec<u8>>) {
        self.headers.push((name.into(), value.into()));
    }

    /// Remove all headers matching `name` ASCII-case-insensitively.
    pub fn remove_header(&mut self, name: &str) {
        self.headers
            .retain(|(existing, _)| !existing.eq_ignore_ascii_case(name));
    }

    /// Return whether any header matches `name` ASCII-case-insensitively.
    #[must_use]
    pub fn has_header(&self, name: &str) -> bool {
        self.headers
            .iter()
            .any(|(existing, _)| existing.eq_ignore_ascii_case(name))
    }

    /// Return the first header value matching `name` ASCII-case-insensitively.
    #[must_use]
    pub fn header_value(&self, name: &str) -> Option<&[u8]> {
        self.headers
            .iter()
            .find(|(existing, _)| existing.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_slice())
    }
}

fn add_header_bytes(total: usize, name_len: usize, value_len: usize) -> Option<usize> {
    name_len
        .checked_add(value_len)
        .and_then(|pair| pair.checked_add(4))
        .and_then(|entry| total.checked_add(entry))
}

fn encoded_header_bytes(headers: &[httparse::Header<'_>]) -> Option<usize> {
    headers.iter().try_fold(0usize, |total, header| {
        add_header_bytes(total, header.name.len(), header.value.len())
    })
}

fn has_forwarded_header(headers: &[httparse::Header<'_>]) -> bool {
    headers.iter().any(|header| {
        header.name.eq_ignore_ascii_case("forwarded")
            || header
                .name
                .as_bytes()
                .split_first_chunk::<12>()
                .is_some_and(|(prefix, _)| prefix.eq_ignore_ascii_case(b"x-forwarded-"))
    })
}

/// Constructed only by successful head validation; does not retain the key.
pub struct AuthorizedHead {
    length: usize,
    daisyrose_lora: bool,
    daisyrose_default_scale_tenths: u8,
    extra_lora_slots: u8,
    residual_projection: Option<ResidualProjectionPolicy>,
    context_tokens: usize,
    vision: bool,
    cognitive_controls: CognitiveControls,
    suffix_speculation: bool,
    image_cache: Arc<ValidatedImageCache>,
}

impl AuthorizedHead {
    /// Validate a bounded JSON chat body and construct canonical backend bytes.
    ///
    /// # Errors
    /// Returns [`Rejection`] for a mismatched or oversized canonical body, invalid
    /// schema, unsupported message history, completion limit or serialization failure.
    pub fn prepare(self, body: &[u8]) -> Result<PendingChat, Rejection> {
        self.check_body_size(body)?;
        // Deserialize directly: maps/Value would silently erase duplicate keys.
        // Parser error strings can include private values; never propagate them.
        let Object(chat): Object<ClientChat<'_>> = {
            let _guard = ActiveImageCacheGuard::enter(&self.image_cache);
            serde_json::from_slice(body).map_err(|_| Rejection::ChatSchema)?
        };
        self.prepare_chat(&chat)
    }

    const fn max_body_bytes(&self) -> usize {
        max_body_bytes_for(self.vision)
    }

    const fn check_body_size(&self, body: &[u8]) -> Result<(), Rejection> {
        if body.len() != self.length || body.len() > self.max_body_bytes() {
            Err(Rejection::BodySize)
        } else {
            Ok(())
        }
    }

    fn prepare_chat(self, chat: &ClientChat<'_>) -> Result<PendingChat, Rejection> {
        if !valid_history(&chat.messages) || !valid_multimodal(&chat.messages, self.vision) {
            return Err(Rejection::ChatSchema);
        }
        if chat.messages.iter().any(|message| {
            message.content.contains_control_tokens()
                || message
                    .reasoning_content
                    .as_deref()
                    .is_some_and(chat_controls::contains)
        }) {
            return Err(Rejection::ChatControlTokens);
        }
        if !(1..=MAX_COMPLETION_TOKENS).contains(&chat.max_completion_tokens) {
            return Err(Rejection::CompletionLimit);
        }
        if chat.daisyrose_scale.is_some() && !self.daisyrose_lora {
            return Err(Rejection::ChatSchema);
        }
        if chat.lora.is_some()
            && (self.extra_lora_slots == 0 || chat.lora.as_ref().is_some_and(Vec::is_empty))
        {
            return Err(Rejection::ChatSchema);
        }
        let speculative = chat.speculative.as_ref().map(|Object(spec)| *spec);
        if speculative.is_some_and(|spec| !self.suffix_speculation || spec.n_max > 8) {
            return Err(Rejection::ChatSchema);
        }
        let default_daisyrose = f64::from(self.daisyrose_default_scale_tenths) / 10.0;
        let mut loras = Vec::with_capacity(
            usize::from(self.daisyrose_lora).saturating_add(usize::from(self.extra_lora_slots)),
        );
        let mut seen_slot_0 = false;
        let mut seen_extra = [false; bonsai_cpu_policy::chat_startup::MAX_EXTRA_LORAS];
        if let Some(entries) = chat.lora.as_ref() {
            for Object(entry) in entries {
                if entry.id == 0 {
                    if !self.daisyrose_lora || seen_slot_0 || chat.daisyrose_scale.is_some() {
                        return Err(Rejection::ChatSchema);
                    }
                    seen_slot_0 = true;
                    loras.push(PinnedLora {
                        id: 0,
                        scale: entry.scale,
                    });
                } else {
                    let extra_index = usize::from(entry.id - 1);
                    if extra_index >= usize::from(self.extra_lora_slots) || seen_extra[extra_index]
                    {
                        return Err(Rejection::ChatSchema);
                    }
                    seen_extra[extra_index] = true;
                    loras.push(PinnedLora {
                        id: entry.id,
                        scale: entry.scale,
                    });
                }
            }
        } else {
            loras.extend((1..=self.extra_lora_slots).map(|id| PinnedLora { id, scale: 1.0 }));
        }
        if self.daisyrose_lora && !seen_slot_0 {
            loras.push(PinnedLora {
                id: 0,
                scale: chat.daisyrose_scale.unwrap_or(default_daisyrose),
            });
        }
        loras.sort_by_key(|entry| entry.id);
        let controls = validate_cognitive_chat_controls(chat, self.cognitive_controls)?;
        let lora = (!loras.is_empty()).then_some(loras);
        let residual_projection = validate_client_residual_projection(
            chat.residual_projection.as_ref().map(|Object(spec)| spec),
            self.residual_projection,
        )?;
        let max_completion_tokens = chat.max_completion_tokens;
        let body = request_buffer::serialize_with_hint_and_limit(
            &BackendChat {
                messages: &chat.messages,
                max_completion_tokens,
                stream: chat.stream,
                lora,
                residual_projection,
                speculative,
                n: 1,
                cache_prompt: false,
                n_cache_reuse: 0,
                ignore_eos: false,
                temperature: controls.temperature,
                top_p: controls.top_p,
                top_k: controls.top_k,
                min_p: controls.min_p,
                presence_penalty: controls.presence_penalty,
                frequency_penalty: controls.frequency_penalty,
                repeat_penalty: controls.repeat_penalty,
                reasoning_budget: controls.reasoning_budget,
                dry_multiplier: controls.dry_multiplier,
                dry_base: controls.dry_base,
                dry_allowed_length: controls.dry_allowed_length,
                dry_penalty_last_n: controls.dry_penalty_last_n,
                logprobs: controls.logprobs,
                top_logprobs: controls.top_logprobs,
                chat_template_kwargs: ChatTemplateKwargs {
                    enable_thinking: chat.enable_thinking,
                    reasoning_effort: controls.reasoning_effort,
                    preserve_thinking: true,
                },
            },
            canonical_capacity_hint(&chat.messages, self.length),
            self.max_body_bytes(),
        )?;
        Ok(PendingChat {
            body,
            max_completion_tokens,
            stream: chat.stream,
            context_tokens: self.context_tokens,
        })
    }
}

fn canonical_capacity_hint(messages: &[Message<'_>], input_bytes: usize) -> usize {
    // Serde borrows unescaped wire strings. An owned string can expand to at
    // most six JSON bytes per decoded byte. Inspect lengths only.
    fn text_bound(text: &Cow<'_, str>) -> usize {
        match text {
            Cow::Borrowed(text) => text.len(),
            Cow::Owned(text) => 6 * text.len(),
        }
    }
    // A message or part contributes at most 64 bytes of keys and delimiters.
    // All decoded text and part counts already fit the bounded request.
    let history_bound = messages
        .iter()
        .map(|message| {
            let content = match &message.content {
                MessageContent::Text(text) => text_bound(text),
                MessageContent::Parts(parts) => parts
                    .iter()
                    .map(|part| {
                        64 + match part {
                            ContentPart::Text { text } => text_bound(text),
                            ContentPart::ImageUrl { image_url } => image_url.url.len(),
                        }
                    })
                    .sum(),
            };
            64 + content + message.reasoning_content.as_ref().map_or(0, text_bound)
        })
        .sum::<usize>();
    // Reserve space for the broker's sampler and template defaults before
    // writing the messages. The bounded writer still enforces the exact cap.
    history_bound.min(input_bytes) + 512
}

struct ValidatedChatControls {
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    repeat_penalty: f32,
    reasoning_effort: &'static str,
    reasoning_budget: Option<u32>,
    dry_multiplier: Option<f32>,
    dry_base: Option<f32>,
    dry_allowed_length: Option<u32>,
    dry_penalty_last_n: Option<u32>,
    logprobs: Option<bool>,
    top_logprobs: Option<u8>,
}

const fn is_non_neg_zero_finite(value: f32) -> bool {
    value.is_finite() && !(value == 0.0 && value.is_sign_negative())
}

fn validate_cognitive_chat_controls(
    chat: &ClientChat<'_>,
    controls: CognitiveControls,
) -> Result<ValidatedChatControls, Rejection> {
    let other_override = chat.reasoning_effort.is_some()
        || chat.reasoning_budget.is_some()
        || chat.temperature.is_some()
        || chat.top_p.is_some()
        || chat.min_p.is_some()
        || chat.presence_penalty.is_some()
        || chat.frequency_penalty.is_some()
        || chat.repeat_penalty.is_some()
        || chat.dry_multiplier.is_some()
        || chat.dry_base.is_some()
        || chat.dry_allowed_length.is_some()
        || chat.dry_penalty_last_n.is_some()
        || chat.logprobs.is_some()
        || chat.top_logprobs.is_some();
    let top_k_allowed = match controls {
        CognitiveControls::Fixed => chat.top_k.is_none(),
        #[cfg(any(windows, test))]
        CognitiveControls::CompactTopKOne => matches!(chat.top_k, None | Some(1)),
        #[cfg(any(windows, test))]
        CognitiveControls::CompactSampledTopK => matches!(chat.top_k, None | Some(1..=20)),
        CognitiveControls::Full => true,
    };
    if !top_k_allowed || (other_override && controls != CognitiveControls::Full) {
        return Err(Rejection::ChatSchema);
    }
    let reasoning_effort = match chat.reasoning_effort.as_deref() {
        None | Some("xhigh") => "xhigh",
        Some("medium") => "medium",
        Some("low") => "low",
        Some(_) => return Err(Rejection::ChatSchema),
    };
    let temperature = chat.temperature.unwrap_or(1.0);
    let top_p = chat.top_p.unwrap_or(0.95);
    let top_k = chat.top_k.unwrap_or(20);
    let min_p = chat.min_p.unwrap_or(0.0);
    let presence_penalty = chat.presence_penalty.unwrap_or(0.0);
    let frequency_penalty = chat.frequency_penalty.unwrap_or(0.0);
    let repeat_penalty = chat.repeat_penalty.unwrap_or(1.0);
    let dry_active = chat.dry_multiplier.is_some_and(|mult| mult > 0.0);
    if !is_non_neg_zero_finite(temperature)
        || !(0.0 < temperature && temperature <= 2.0)
        || !is_non_neg_zero_finite(top_p)
        || !(0.0 < top_p && top_p <= 1.0)
        || top_k > 248_320
        || !is_non_neg_zero_finite(min_p)
        || !(0.0..=1.0).contains(&min_p)
        || !is_non_neg_zero_finite(presence_penalty)
        || !(-2.0..=2.0).contains(&presence_penalty)
        || !is_non_neg_zero_finite(frequency_penalty)
        || !(-2.0..=2.0).contains(&frequency_penalty)
        || !is_non_neg_zero_finite(repeat_penalty)
        || !(0.0 < repeat_penalty && repeat_penalty <= 2.0)
        || chat
            .reasoning_budget
            .is_some_and(|budget| !(1..=262_144).contains(&budget))
        || chat
            .dry_multiplier
            .is_some_and(|mult| !is_non_neg_zero_finite(mult) || !(0.0..=4.0).contains(&mult))
        || chat
            .dry_base
            .is_some_and(|base| !is_non_neg_zero_finite(base) || !(1.0..=4.0).contains(&base))
        || chat.dry_allowed_length.is_some_and(|len| {
            if dry_active {
                !(1..=64).contains(&len)
            } else {
                len > 64
            }
        })
        || chat.dry_penalty_last_n.is_some_and(|n| n > 8192)
        || (chat.top_logprobs.is_some() && chat.logprobs != Some(true))
        || chat
            .top_logprobs
            .is_some_and(|count| !(1..=20).contains(&count))
    {
        return Err(Rejection::ChatSchema);
    }
    Ok(ValidatedChatControls {
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        frequency_penalty,
        repeat_penalty,
        reasoning_effort,
        reasoning_budget: chat.reasoning_budget,
        dry_multiplier: chat.dry_multiplier,
        dry_base: chat.dry_base,
        dry_allowed_length: chat.dry_allowed_length,
        dry_penalty_last_n: chat.dry_penalty_last_n,
        logprobs: chat.logprobs,
        top_logprobs: chat.top_logprobs,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientChat<'a> {
    #[serde(default, rename = "model", deserialize_with = "deserialize_model")]
    _model: (),
    #[serde(borrow, deserialize_with = "deserialize_messages")]
    messages: Vec<Message<'a>>,
    #[serde(default = "default_cap")]
    max_completion_tokens: u32,
    #[serde(default = "default_stream")]
    stream: bool,
    #[serde(default)]
    enable_thinking: bool,
    #[serde(default, deserialize_with = "deserialize_lora_scale")]
    daisyrose_scale: Option<f64>,
    #[serde(default, deserialize_with = "deserialize_present")]
    lora: Option<Vec<Object<ClientLora>>>,
    #[serde(default, deserialize_with = "deserialize_present")]
    residual_projection: Option<Object<ClientResidualProjection>>,
    #[serde(default, deserialize_with = "deserialize_present")]
    speculative: Option<Object<SpeculativeRequest>>,
    #[serde(default, borrow, deserialize_with = "deserialize_present_text")]
    reasoning_effort: Option<Cow<'a, str>>,
    #[serde(default, deserialize_with = "deserialize_present")]
    reasoning_budget: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    temperature: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    top_p: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    top_k: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    min_p: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    presence_penalty: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    frequency_penalty: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    repeat_penalty: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    dry_multiplier: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    dry_base: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    dry_allowed_length: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    dry_penalty_last_n: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_present")]
    logprobs: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_present")]
    top_logprobs: Option<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientLora {
    id: u8,
    #[serde(deserialize_with = "deserialize_lora_scale_required")]
    scale: f64,
}

fn deserialize_lora_scale_required<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<f64, D::Error> {
    // Deserialize the number directly so an explicit null cannot mean omission.
    // Validate before any narrower representation can round an excess to 2.0.
    let scale = f64::deserialize(deserializer)?;
    if !scale.is_finite() || !(0.0..=2.0).contains(&scale) {
        return Err(de::Error::custom("unsupported daisyrose scale"));
    }
    Ok(scale)
}

fn deserialize_lora_scale<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<f64>, D::Error> {
    deserialize_lora_scale_required(deserializer).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientResidualProjection {
    scale: f64,
    #[serde(default, deserialize_with = "deserialize_present")]
    norm_preserving: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_present")]
    layer_min: Option<u8>,
    #[serde(default, deserialize_with = "deserialize_present")]
    layer_max: Option<u8>,
    #[serde(default, deserialize_with = "deserialize_present")]
    threshold: Option<f32>,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SpeculativeRequest {
    n_max: u8,
}

fn validate_client_residual_projection(
    raw: Option<&ClientResidualProjection>,
    policy: Option<ResidualProjectionPolicy>,
) -> Result<Option<PinnedResidualProjection>, Rejection> {
    let Some(policy) = policy else {
        return match raw {
            Some(_) => Err(Rejection::ChatSchema),
            None => Ok(None),
        };
    };
    let Some(spec) = raw else {
        let default_scale = if policy.default_enabled {
            f64::from(policy.default_scale_tenths) / 10.0
        } else {
            0.0
        };
        return Ok(Some(PinnedResidualProjection {
            scale: default_scale,
            norm_preserving: Some(policy.default_norm_preserving),
            layer_min: None,
            layer_max: None,
            threshold: None,
        }));
    };
    if !spec.scale.is_finite() || !(0.0..=2.0).contains(&spec.scale) {
        return Err(Rejection::ChatSchema);
    }
    if !bonsai_cpu_policy::residual_projection::valid_residual_layer_band(
        spec.layer_min,
        spec.layer_max,
    ) {
        return Err(Rejection::ChatSchema);
    }
    if let Some(threshold) = spec.threshold
        && (!policy.threshold_supported
            || !bonsai_cpu_policy::residual_projection::valid_residual_threshold(threshold))
    {
        return Err(Rejection::ChatSchema);
    }
    Ok(Some(PinnedResidualProjection {
        scale: if spec.scale == 0.0 { 0.0 } else { spec.scale },
        norm_preserving: if policy.is_v2 {
            spec.norm_preserving
        } else {
            Some(spec.norm_preserving.unwrap_or(false))
        },
        layer_min: spec.layer_min,
        layer_max: spec.layer_max,
        threshold: spec.threshold,
    }))
}

const fn default_cap() -> u32 {
    MAX_COMPLETION_TOKENS
}
const fn default_stream() -> bool {
    true
}

#[derive(Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(test, derive(Debug))]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentPart<'a> {
    Text { text: Cow<'a, str> },
    ImageUrl { image_url: ImageUrl<'a> },
}

#[derive(Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(test, derive(Debug))]
struct ImageUrl<'a> {
    url: Cow<'a, str>,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(test, derive(Debug))]
#[serde(untagged)]
enum MessageContent<'a> {
    Text(Cow<'a, str>),
    Parts(Vec<ContentPart<'a>>),
}

impl MessageContent<'_> {
    fn contains_control_tokens(&self) -> bool {
        match self {
            Self::Text(text) => chat_controls::contains(text),
            Self::Parts(parts) => parts.iter().any(|part| match part {
                ContentPart::Text { text } => chat_controls::contains(text),
                ContentPart::ImageUrl { .. } => false,
            }),
        }
    }
}

/// Text plus optional bounded base64 image data URLs when vision is active.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Message<'a> {
    role: Role,
    // JSON text without escapes can be borrowed until canonical serialization;
    // escaped text still uses Serde's owned decoding without changing its bytes.
    #[serde(borrow, deserialize_with = "deserialize_content")]
    content: MessageContent<'a>,
    #[serde(
        default,
        borrow,
        deserialize_with = "deserialize_present_text",
        skip_serializing_if = "Option::is_none"
    )]
    reasoning_content: Option<Cow<'a, str>>,
}

fn deserialize_model<'de, D: Deserializer<'de>>(deserializer: D) -> Result<(), D::Error> {
    struct ModelVisitor;
    impl de::Visitor<'_> for ModelVisitor {
        type Value = ();

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("the fixed public model alias")
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<(), E> {
            if value == MODEL_ALIAS {
                Ok(())
            } else {
                Err(E::custom("unsupported model alias"))
            }
        }
    }
    deserializer.deserialize_str(ModelVisitor)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawImageUrl<'a> {
    #[serde(borrow)]
    url: Cow<'a, str>,
}

pub(crate) fn deserialize_present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

fn deserialize_present_text<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Cow<'de, str>>, D::Error> {
    // An absent field defaults to None; a present field must be text, even when
    // empty. Deserializing Option directly would also accept an unsupported null.
    // The derived wrapper enables Serde's borrowing support for Cow while
    // retaining owned decoding for escaped JSON strings.
    #[derive(Deserialize)]
    struct Text<'a>(#[serde(borrow)] Cow<'a, str>);
    Text::deserialize(deserializer).map(|Text(text)| Some(text))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawContentPart<'a> {
    #[serde(borrow, rename = "type")]
    kind: Cow<'a, str>,
    #[serde(default, borrow, deserialize_with = "deserialize_present_text")]
    text: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_present")]
    image_url: Option<Object<RawImageUrl<'a>>>,
}

const BASE64_INVALID: u8 = 0xff;
const BASE64_LUT: [u8; 256] = {
    let mut table = [BASE64_INVALID; 256];
    let mut index = 0_usize;
    while index < 26 {
        table[65 + index] = index.to_le_bytes()[0];
        table[97 + index] = (26 + index).to_le_bytes()[0];
        index += 1;
    }
    let mut digit = 0_usize;
    while digit < 10 {
        table[48 + digit] = (52 + digit).to_le_bytes()[0];
        digit += 1;
    }
    table[43] = 62;
    table[47] = 63;
    table
};

fn base64_sextet(byte: u8) -> Option<u8> {
    let sextet = BASE64_LUT[usize::from(byte)];
    (sextet != BASE64_INVALID).then_some(sextet)
}

fn validate_image_data_url_parts(url: &str) -> Option<(&[u8], usize)> {
    let encoded = url
        .strip_prefix("data:image/png;base64,")
        .or_else(|| url.strip_prefix("data:image/jpeg;base64,"))?;
    let bytes = encoded.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let pad = if bytes.ends_with(b"==") {
        2
    } else if bytes.ends_with(b"=") {
        1
    } else {
        0
    };
    let decoded = (bytes.len() / 4) * 3 - pad;
    (1..=MAX_IMAGE_DATA_BYTES)
        .contains(&decoded)
        .then_some((bytes, pad))
}

fn validate_image_data_url_body(bytes: &[u8], pad: usize) -> bool {
    let core = &bytes[..bytes.len() - pad];
    if core.iter().any(|&byte| base64_sextet(byte).is_none()) {
        return false;
    }
    if pad > 0 {
        let Some(last_sextet) = core.last().copied().and_then(base64_sextet) else {
            return false;
        };
        let mask = if pad == 2 { 0x0f } else { 0x03 };
        if last_sextet & mask != 0 {
            return false;
        }
    }
    true
}

#[cfg(test)]
fn validate_image_data_url(url: &str) -> bool {
    validate_image_data_url_parts(url)
        .is_some_and(|(bytes, pad)| validate_image_data_url_body(bytes, pad))
}

fn validate_image_data_url_cached(url: &str, cache: Option<&ValidatedImageCache>) -> bool {
    let Some((bytes, pad)) = validate_image_data_url_parts(url) else {
        return false;
    };
    if let Some(cache) = cache
        && let Some(digest) = image_url_sha256(url)
    {
        if cache.contains_and_touch(&digest) {
            return true;
        }
        if !validate_image_data_url_body(bytes, pad) {
            return false;
        }
        cache.insert(digest);
        return true;
    }
    validate_image_data_url_body(bytes, pad)
}

fn validate_image_data_url_in_active_scope(url: &str) -> bool {
    let cache = ACTIVE_IMAGE_CACHE.with(|slot| {
        slot.try_borrow()
            .ok()
            .and_then(|guard| guard.as_ref().map(Arc::clone))
    });
    validate_image_data_url_cached(url, cache.as_deref())
}

fn deserialize_content<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<MessageContent<'de>, D::Error> {
    struct ContentVisitor;
    impl<'de> de::Visitor<'de> for ContentVisitor {
        type Value = MessageContent<'de>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a string or bounded nonempty array of content objects")
        }

        fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
            Ok(MessageContent::Text(Cow::Borrowed(value)))
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
            Ok(MessageContent::Text(Cow::Owned(value.to_owned())))
        }

        fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
            Ok(MessageContent::Text(Cow::Owned(value)))
        }

        fn visit_seq<A: de::SeqAccess<'de>>(
            self,
            mut sequence: A,
        ) -> Result<Self::Value, A::Error> {
            let mut parts = Vec::new();
            let mut has_image = false;
            let mut text_bytes = 0;
            while let Some(Object(part)) =
                sequence.next_element_seed(BoundedElement::<Object<RawContentPart<'de>>> {
                    within_limit: parts.len() < MAX_CONTENT_PARTS,
                    marker: PhantomData,
                })?
            {
                match part.kind.as_ref() {
                    "text" => {
                        let Some(text) = part.text else {
                            return Err(de::Error::custom("missing text field"));
                        };
                        if part.image_url.is_some() {
                            return Err(de::Error::custom("unexpected image_url on text part"));
                        }
                        text_bytes += text.len();
                        parts.push(ContentPart::Text { text });
                    }
                    "image_url" => {
                        if part.text.is_some() {
                            return Err(de::Error::custom("unexpected text on image_url part"));
                        }
                        let Some(Object(RawImageUrl { url })) = part.image_url else {
                            return Err(de::Error::custom("missing image_url field"));
                        };
                        if !validate_image_data_url_in_active_scope(&url) {
                            return Err(de::Error::custom("unsupported image data URL"));
                        }
                        has_image = true;
                        parts.push(ContentPart::ImageUrl {
                            image_url: ImageUrl { url },
                        });
                    }
                    _ => return Err(de::Error::custom("unsupported content part")),
                }
            }
            if parts.is_empty() {
                return Err(de::Error::custom("empty content parts"));
            }
            if has_image {
                return Ok(MessageContent::Parts(parts));
            }
            // Keep the borrowed wire slice or already decoded string intact.
            // A real join needs just one allocation, even for uneven parts.
            if parts.len() == 1
                && let Some(ContentPart::Text { text }) = parts.pop()
            {
                return Ok(MessageContent::Text(text));
            }
            let mut combined = String::with_capacity(text_bytes);
            for part in parts {
                if let ContentPart::Text { text } = part {
                    combined.push_str(&text);
                }
            }
            Ok(MessageContent::Text(Cow::Owned(combined)))
        }
    }

    deserializer.deserialize_any(ContentVisitor)
}

#[derive(Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Role {
    System,
    User,
    Assistant,
}

impl<'de> Deserialize<'de> for Role {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // A derived unit enum also accepts externally tagged objects in JSON.
        struct RoleVisitor;
        impl de::Visitor<'_> for RoleVisitor {
            type Value = Role;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a role string")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Role, E> {
                match value {
                    "system" => Ok(Role::System),
                    "user" => Ok(Role::User),
                    "assistant" => Ok(Role::Assistant),
                    _ => Err(E::custom("unsupported role")),
                }
            }
        }
        deserializer.deserialize_str(RoleVisitor)
    }
}

// Serde's derived structs accept positional arrays. Demand an object, then
// delegate its streaming map directly to the derive without losing duplicate keys.
#[derive(Clone)]
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> de::Visitor<'de> for ObjectVisitor<T> {
            type Value = Object<T>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }
            fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(de::value::MapAccessDeserializer::new(map)).map(Object)
            }
        }
        deserializer.deserialize_map(ObjectVisitor(PhantomData))
    }
}

// SeqAccess probes the sequence end before invoking this seed. Exact-limit
// arrays therefore finish normally, while an excess element is rejected before
// its fields, escaped strings or nested containers can be deserialized.
struct BoundedElement<T> {
    within_limit: bool,
    marker: PhantomData<T>,
}

impl<'de, T: Deserialize<'de>> de::DeserializeSeed<'de> for BoundedElement<T> {
    type Value = T;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<T, D::Error> {
        if !self.within_limit {
            return Err(de::Error::custom("array element limit exceeded"));
        }
        T::deserialize(deserializer)
    }
}

fn deserialize_messages<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<Message<'de>>, D::Error> {
    struct MessagesVisitor;

    impl<'de> de::Visitor<'de> for MessagesVisitor {
        type Value = Vec<Message<'de>>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a bounded array of message objects")
        }

        fn visit_seq<A: de::SeqAccess<'de>>(
            self,
            mut sequence: A,
        ) -> Result<Self::Value, A::Error> {
            let mut messages = Vec::new();
            while let Some(Object(message)) =
                sequence.next_element_seed(BoundedElement::<Object<Message<'de>>> {
                    within_limit: messages.len() < MAX_MESSAGES,
                    marker: PhantomData,
                })?
            {
                messages.push(message);
            }
            Ok(messages)
        }
    }

    deserializer.deserialize_seq(MessagesVisitor)
}

fn valid_history(messages: &[Message<'_>]) -> bool {
    if messages.is_empty()
        || messages.len() > MAX_MESSAGES
        || messages
            .iter()
            .any(|message| message.reasoning_content.is_some() && message.role != Role::Assistant)
    {
        return false;
    }
    let turns = match messages {
        [first, rest @ ..] if first.role == Role::System => rest,
        _ => messages,
    };
    !turns.len().is_multiple_of(2)
        && turns.iter().enumerate().all(|(i, m)| {
            m.role
                == if i.is_multiple_of(2) {
                    Role::User
                } else {
                    Role::Assistant
                }
        })
}

fn valid_multimodal(messages: &[Message<'_>], vision: bool) -> bool {
    let mut total_images = 0usize;
    for message in messages {
        if let MessageContent::Parts(parts) = &message.content {
            if !vision || message.role != Role::User {
                return false;
            }
            for part in parts {
                if matches!(part, ContentPart::ImageUrl { .. }) {
                    total_images = total_images.saturating_add(1);
                    if total_images > MAX_REQUEST_IMAGES {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Exposes canonical bytes only to a trusted counter before context admission.
pub struct PendingChat {
    body: Vec<u8>,
    max_completion_tokens: u32,
    stream: bool,
    context_tokens: usize,
}

impl PendingChat {
    /// The trusted counter must send these exact canonical bytes to the pinned
    /// runtime's internal `/v1/chat/completions/input_tokens` endpoint. Generation
    /// must use the same immutable model/runtime/template and explicit thinking
    /// settings. [`backend::count_and_admit`] implements the supplied-stream exchange;
    /// bytes/characters are never tokens. The supervisor must prevent identity drift.
    ///
    /// # Errors
    /// Propagates the trusted counter's rejection, or returns
    /// [`Rejection::TokenCountUnavailable`] for zero tokens and
    /// [`Rejection::ContextLimit`] when the checked context budget is exceeded.
    pub fn admit(
        self,
        count_rendered_prompt: impl FnOnce(&[u8]) -> Result<usize, Rejection>,
    ) -> Result<AdmittedChat, Rejection> {
        let prompt = count_rendered_prompt(&self.body)?;
        if prompt == 0 {
            return Err(Rejection::TokenCountUnavailable);
        }
        let completion =
            usize::try_from(self.max_completion_tokens).map_err(|_| Rejection::ContextLimit)?;
        let total = prompt
            .checked_add(completion)
            .and_then(|n| n.checked_add(TEMPLATE_MARGIN_TOKENS));
        if total.is_none_or(|n| n > self.context_tokens) {
            return Err(Rejection::ContextLimit);
        }
        Ok(AdmittedChat {
            body: self.body,
            stream: self.stream,
        })
    }
}

/// Canonical body only: caller headers, credentials and JSON are never forwarded.
/// The backend adapter supplies its own fixed route/Host/key/Content-Length.
pub struct AdmittedChat {
    body: Vec<u8>,
    stream: bool,
}

impl AdmittedChat {
    /// Borrow the canonical request body admitted by the trusted token counter.
    #[must_use]
    pub fn backend_body(&self) -> &[u8] {
        &self.body
    }

    /// Retained from the canonical request, never inferred from backend headers.
    #[must_use]
    pub const fn streams_response(&self) -> bool {
        self.stream
    }
}

#[derive(Serialize)]
struct BackendChat<'a, 'b> {
    messages: &'a [Message<'b>],
    max_completion_tokens: u32,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    lora: Option<Vec<PinnedLora>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    residual_projection: Option<PinnedResidualProjection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speculative: Option<SpeculativeRequest>,
    n: u8,
    cache_prompt: bool,
    n_cache_reuse: u8,
    ignore_eos: bool,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    repeat_penalty: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_budget: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dry_multiplier: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dry_base: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dry_allowed_length: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dry_penalty_last_n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_logprobs: Option<u8>,
    chat_template_kwargs: ChatTemplateKwargs,
}

#[derive(Serialize)]
struct PinnedLora {
    id: u8,
    scale: f64,
}

#[derive(Serialize)]
struct PinnedResidualProjection {
    scale: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    norm_preserving: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    layer_min: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    layer_max: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    threshold: Option<f32>,
}

#[derive(Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
    reasoning_effort: &'static str,
    preserve_thinking: bool,
}

#[cfg(test)]
mod abliteration_tests;

#[cfg(all(test, windows))]
pub(crate) mod test_util {
    static TEMP_DIR_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    pub(crate) struct TempDir(std::path::PathBuf);

    impl TempDir {
        pub(crate) fn new(prefix: &str) -> std::io::Result<Self> {
            let seq = TEMP_DIR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
            std::fs::create_dir_all(&path)?;
            Ok(Self(path))
        }

        pub(crate) fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub(crate) fn http_json_response(body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    pub(crate) fn http_models_response(
        model: &serde_json::Value,
    ) -> Result<Vec<u8>, serde_json::Error> {
        let body = serde_json::to_string(&serde_json::json!({ "data": [model] }))?;
        Ok(http_json_response(&body))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ClientChat, ContentPart, Cow, MAX_CONTENT_PARTS, MAX_MESSAGES, Message, MessageContent,
        Object, Rejection, RequestPolicy, Role, valid_history, validate_image_data_url,
    };
    use std::assert_matches;

    #[test]
    fn canonical_capacity_tracks_chat_content() -> Result<(), Rejection> {
        let key = "a".repeat(64);
        let policy = RequestPolicy::new(8080, &key)?;
        let prepare = |body: &str| {
            let head = super::RequestHead::post("/v1/chat/completions")
                .with_header("host", "127.0.0.1:8080")
                .with_header("authorization", format!("Bearer {key}"))
                .with_header("content-type", "application/json")
                .with_header("content-length", body.len().to_string());
            policy.check_head(&head)?.prepare(body.as_bytes())
        };
        for content in ["x".repeat(64 * 1024), r"\n".repeat(32 * 1024)] {
            let prompt = format!(r#"{{"messages":[{{"role":"user","content":"{content}"}}]}}"#);
            let chat = prepare(&prompt)?;
            assert!(chat.body.capacity() <= prompt.len() + 1024);
        }
        let prompt = r#""messages":[{"role":"user","content":"rain"}]}"#;
        let compact = prepare(&format!("{{{prompt}"))?;
        let padded = prepare(&format!("{{{}{prompt}", " ".repeat(256 * 1024)))?;
        assert_eq!(padded.body, compact.body);
        assert!(padded.body.capacity() <= compact.body.len() + 1024);
        Ok(())
    }

    #[test]
    fn every_short_role_history_matches_the_accepted_language() {
        // The complete accepted corpus through six messages, including the
        // optional system preamble. Enumerating other words catches misplaced
        // system messages, repeated speakers and assistant-prefill acceptance.
        let accepted = ["u", "su", "uau", "suau", "uauau", "suauau"];
        for length in 0..=6 {
            for mut word in 0..3_usize.pow(length) {
                let mut spelling = String::new();
                let mut messages = Vec::new();
                for _ in 0..length {
                    let (letter, role) = match word % 3 {
                        0 => ('s', Role::System),
                        1 => ('u', Role::User),
                        _ => ('a', Role::Assistant),
                    };
                    word /= 3;
                    spelling.push(letter);
                    messages.push(Message {
                        role,
                        content: MessageContent::Text(Cow::Borrowed("")),
                        reasoning_content: None,
                    });
                }
                assert_eq!(
                    valid_history(&messages),
                    accepted.contains(&spelling.as_str()),
                    "history {spelling:?}"
                );
            }
        }
    }

    #[test]
    fn message_limit_rejects_excess_before_deserializing_fields() -> Result<(), serde_json::Error> {
        let message = r#"{"role":"user","content":"kept"}"#;
        let messages = vec![message; MAX_MESSAGES].join(",");
        let prefix = format!("{{\"messages\":[{messages}");
        let body = format!("{prefix}]}}");
        let Object(chat): Object<ClientChat<'_>> = serde_json::from_str(&body)?;
        assert_eq!(chat.messages.len(), MAX_MESSAGES);
        assert!(
            chat.messages
                .iter()
                .all(|message| message.content == MessageContent::Text(Cow::Borrowed("kept")))
        );
        let large = format!(
            r#"{{"role":"user","content":"{}"}}"#,
            r"\u0061".repeat(8192)
        );
        for excess in [
            "null",
            "[]",
            r#"{"content":"\u"#,
            r#"{"unknown":[[["#,
            &large,
        ] {
            let body = format!("{prefix},{excess}]}}");
            let result = serde_json::from_str::<Object<ClientChat<'_>>>(&body);
            assert!(
                matches!(result, Err(error) if error.to_string().contains("array element limit exceeded"))
            );
        }
        let within_limit = format!("{{\"messages\":[{message},null]}}");
        let result = serde_json::from_str::<Object<ClientChat<'_>>>(&within_limit);
        assert!(
            matches!(result, Err(error) if !error.to_string().contains("array element limit exceeded"))
        );
        Ok(())
    }

    #[test]
    fn content_part_limit_rejects_excess_before_deserializing_fields()
    -> Result<(), serde_json::Error> {
        let part = r#"{"type":"text","text":"x"}"#;
        let parts = vec![part; MAX_CONTENT_PARTS].join(",");
        let prefix = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":[{parts}");
        let body = format!("{prefix}]}}]}}");
        let Object(chat): Object<ClientChat<'_>> = serde_json::from_str(&body)?;
        assert_eq!(
            chat.messages[0].content,
            MessageContent::Text(Cow::Owned("x".repeat(MAX_CONTENT_PARTS)))
        );
        let large = format!(r#"{{"type":"text","text":"{}"}}"#, r"\u0078".repeat(8192));
        for excess in ["null", "[]", r#"{"text":"\u"#, r#"{"unknown":[[["#, &large] {
            let body = format!("{prefix},{excess}]}}]}}");
            let result = serde_json::from_str::<Object<ClientChat<'_>>>(&body);
            assert!(
                matches!(result, Err(error) if error.to_string().contains("array element limit exceeded"))
            );
        }
        let within_limit =
            format!("{{\"messages\":[{{\"role\":\"user\",\"content\":[{part},null]}}]}}");
        let result = serde_json::from_str::<Object<ClientChat<'_>>>(&within_limit);
        assert!(
            matches!(result, Err(error) if !error.to_string().contains("array element limit exceeded"))
        );
        Ok(())
    }

    #[test]
    fn message_content_borrows_plain_text_and_decodes_escapes() -> Result<(), serde_json::Error> {
        let Object(chat): Object<ClientChat<'_>> = serde_json::from_slice(
            br#"{"messages":[{"role":"user","content":"plain text"},{"role":"assistant","content":"line\n\u96ea"}]}"#,
        )?;
        assert_matches!(
            chat.messages[0].content,
            MessageContent::Text(Cow::Borrowed("plain text"))
        );
        assert_matches!(
            chat.messages[1].content,
            MessageContent::Text(Cow::Owned(_))
        );
        assert_eq!(
            chat.messages[1].content,
            MessageContent::Text(Cow::Borrowed("line\n雪"))
        );
        Ok(())
    }

    #[test]
    fn text_parts_reuse_single_strings_and_reserve_only_the_joined_length()
    -> Result<(), serde_json::Error> {
        let large = "x".repeat(64 * 1024);
        let body = format!(
            r#"{{"messages":[
                {{"role":"user","content":[{{"type":"text","text":"{large}"}}]}},
                {{"role":"assistant","content":[{{"type":"text","text":"a\nb"}}]}},
                {{"role":"user","content":[{{"type":"text","text":"{large}"}},{{"type":"text","text":"\u96ea"}}]}}
            ]}}"#
        );
        let Object(chat): Object<ClientChat<'_>> = serde_json::from_slice(body.as_bytes())?;
        assert_matches!(
            &chat.messages[0].content,
            MessageContent::Text(Cow::Borrowed(text)) if *text == large
        );
        assert_matches!(
            &chat.messages[1].content,
            MessageContent::Text(Cow::Owned(text)) if text == "a\nb"
        );
        assert_matches!(
            &chat.messages[2].content,
            MessageContent::Text(Cow::Owned(text))
                if text == &format!("{large}雪") && text.capacity() == text.len()
        );
        Ok(())
    }

    #[test]
    fn image_data_url_validator_enforces_mime_prefix_and_canonical_base64()
    -> Result<(), serde_json::Error> {
        assert!(validate_image_data_url("data:image/png;base64,eA=="));
        assert!(validate_image_data_url("data:image/jpeg;base64,AAAA"));
        for bad in [
            "",
            "http://127.0.0.1/a.png",
            "data:image/gif;base64,AAAA",
            "data:image/png;base64,",
            "data:image/png;base64,AAA",
            "data:image/png;base64,AAA!",
            "data:image/png;base64,eB==",
            "data:image/png;base64,AA=A",
        ] {
            assert!(!validate_image_data_url(bad), "unexpectedly accepted {bad}");
        }
        let Object(chat): Object<ClientChat<'_>> = serde_json::from_slice(
            br#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"data:image/png;base64,eA=="}}]}]}"#,
        )?;
        assert!(matches!(
            chat.messages[0].content,
            MessageContent::Parts(ref parts)
                if matches!(parts.as_slice(), [ContentPart::Text { .. }, ContentPart::ImageUrl { .. }])
        ));
        Ok(())
    }

    #[test]
    fn message_reasoning_borrows_plain_text_and_decodes_escapes() -> Result<(), serde_json::Error> {
        let Object(chat): Object<ClientChat<'_>> = serde_json::from_slice(
            br#"{"messages":[{"role":"assistant","content":"","reasoning_content":"plain text"},{"role":"assistant","content":"","reasoning_content":"line\n\u96ea"}]}"#,
        )?;
        assert_matches!(
            chat.messages[0].reasoning_content,
            Some(Cow::Borrowed("plain text"))
        );
        assert_matches!(chat.messages[1].reasoning_content, Some(Cow::Owned(_)));
        assert_eq!(
            chat.messages[1].reasoning_content.as_deref(),
            Some("line\n雪")
        );
        Ok(())
    }

    #[test]
    fn unified_header_checks_reject_mismatched_auth_lengths_and_scrub_bytes()
    -> Result<(), super::Rejection> {
        use super::{Rejection, RequestPolicy};

        let key = "a".repeat(64);
        let policy = RequestPolicy::new(8080, &key)?;
        for bad_auth in [
            "",
            "Bearer short",
            &format!("Bearer {key}0"),
            &format!("Bearer {}b", "a".repeat(63)),
        ] {
            let head = super::RequestHead::post("/v1/chat/completions")
                .with_header("host", "127.0.0.1:8080")
                .with_header("authorization", bad_auth.as_bytes())
                .with_header("content-type", "application/json")
                .with_header("content-length", "2");
            assert_eq!(
                policy.check_head(&head).err(),
                Some(Rejection::Unauthorized)
            );

            let headers = [
                httparse::Header {
                    name: "Host",
                    value: b"127.0.0.1:8080",
                },
                httparse::Header {
                    name: "Authorization",
                    value: bad_auth.as_bytes(),
                },
                httparse::Header {
                    name: "Content-Type",
                    value: b"application/json",
                },
                httparse::Header {
                    name: "Content-Length",
                    value: b"2",
                },
            ];
            assert_eq!(
                policy.check_wire_headers(&headers).err(),
                Some(Rejection::Unauthorized)
            );
        }

        let mut buf = [0x5Au8; 71];
        super::scrub_bytes(&mut buf);
        assert_eq!(buf, [0u8; 71]);
        Ok(())
    }

    #[test]
    fn cognitive_controls_are_gated_and_preserve_canonical_default_wire_bytes()
    -> Result<(), super::Rejection> {
        use super::{Rejection, RequestPolicy};

        let key = "a".repeat(64);
        let default_policy = RequestPolicy::new(8080, &key)?;
        let mut enabled_policy = RequestPolicy::new(8080, &key)?;
        enabled_policy.cognitive_controls = super::CognitiveControls::Full;
        let plain = br#"{"messages":[{"role":"user","content":"rain"}]}"#;
        let default_head = |len: usize| {
            Ok::<_, Rejection>(
                super::RequestHead::post("/v1/chat/completions")
                    .with_header("host", "127.0.0.1:8080")
                    .with_header("authorization", format!("Bearer {key}"))
                    .with_header("content-type", "application/json")
                    .with_header("content-length", len.to_string()),
            )
        };
        let legacy_bytes = default_policy
            .check_head(&default_head(plain.len())?)?
            .prepare(plain)?
            .body;
        let enabled_bytes = enabled_policy
            .check_head(&default_head(plain.len())?)?
            .prepare(plain)?
            .body;
        assert_eq!(legacy_bytes, enabled_bytes);
        let legacy_json: serde_json::Value =
            serde_json::from_slice(&legacy_bytes).map_err(|_| Rejection::ChatSchema)?;
        assert_eq!(
            legacy_json["chat_template_kwargs"]["reasoning_effort"],
            "xhigh"
        );
        assert!(legacy_json.get("reasoning_budget").is_none());
        assert!(legacy_json.get("dry_multiplier").is_none());
        assert!(legacy_json.get("logprobs").is_none());

        let rich = br#"{"messages":[{"role":"user","content":"rain"}],"reasoning_effort":"medium","reasoning_budget":256,"temperature":0.85,"top_p":0.95,"top_k":40,"min_p":0.05,"presence_penalty":0.15,"frequency_penalty":0.1,"repeat_penalty":1.05,"dry_multiplier":0.8,"dry_base":1.75,"dry_allowed_length":2,"dry_penalty_last_n":1024,"logprobs":true,"top_logprobs":5}"#;
        assert_eq!(
            default_policy
                .check_head(&default_head(rich.len())?)?
                .prepare(rich)
                .err(),
            Some(Rejection::ChatSchema)
        );
        let prepared = enabled_policy
            .check_head(&default_head(rich.len())?)?
            .prepare(rich)?;
        let out: serde_json::Value =
            serde_json::from_slice(&prepared.body).map_err(|_| Rejection::ChatSchema)?;
        assert_eq!(out["chat_template_kwargs"]["reasoning_effort"], "medium");
        assert_eq!(out["reasoning_budget"], 256);
        assert_eq!(out["top_k"], 40);
        assert_eq!(out["dry_allowed_length"], 2);
        assert_eq!(out["logprobs"], true);
        assert_eq!(out["top_logprobs"], 5);

        for bad in [
            br#"{"messages":[{"role":"user","content":"rain"}],"reasoning_effort":null}"#.as_slice(),
            br#"{"messages":[{"role":"user","content":"rain"}],"reasoning_effort":"extreme"}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"reasoning_budget":0}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"temperature":0.0}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"min_p":-0.0}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":248321}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"dry_multiplier":0.8,"dry_allowed_length":0}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"top_logprobs":5}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"logprobs":false,"top_logprobs":1}"#,
        ] {
            assert_eq!(
                enabled_policy
                    .check_head(&default_head(bad.len())?)?
                    .prepare(bad)
                    .err(),
                Some(Rejection::ChatSchema)
            );
        }
        Ok(())
    }

    #[test]
    fn compact_top_k_one_only_changes_the_canonical_candidate_limit() -> Result<(), super::Rejection>
    {
        use super::{CognitiveControls, Rejection, RequestPolicy};

        let key = "a".repeat(64);
        let mut policy = RequestPolicy::new(8080, &key)?;
        let head = |len: usize| {
            super::RequestHead::post("/v1/chat/completions")
                .with_header("host", "127.0.0.1:8080")
                .with_header("authorization", format!("Bearer {key}"))
                .with_header("content-type", "application/json")
                .with_header("content-length", len.to_string())
        };
        let top_one = br#"{"messages":[{"role":"user","content":"rain"}],"top_k":1}"#;
        assert_eq!(
            policy
                .check_head(&head(top_one.len()))?
                .prepare(top_one)
                .err(),
            Some(Rejection::ChatSchema)
        );
        policy.cognitive_controls = CognitiveControls::CompactTopKOne;
        let canonical = |body: &[u8]| -> Result<serde_json::Value, Rejection> {
            let prepared = policy.check_head(&head(body.len()))?.prepare(body)?;
            serde_json::from_slice(&prepared.body).map_err(|_| Rejection::ChatSchema)
        };
        let plain = br#"{"messages":[{"role":"user","content":"rain"}]}"#;
        let mut expected = canonical(plain)?;
        assert_eq!(expected["top_k"], 20);
        expected["top_k"] = serde_json::json!(1);
        assert_eq!(canonical(top_one)?, expected);
        for unsupported in [
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":2}"#.as_slice(),
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":null}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":1,"temperature":0.5}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":1,"logprobs":true}"#,
        ] {
            assert_eq!(canonical(unsupported).err(), Some(Rejection::ChatSchema));
        }
        Ok(())
    }

    #[test]
    fn compact_sampled_top_k_preserves_other_fixed_controls() -> Result<(), super::Rejection> {
        use super::{CognitiveControls, Rejection, RequestPolicy};
        let key = "a".repeat(64);
        let mut policy = RequestPolicy::new(8080, &key)?;
        policy.cognitive_controls = CognitiveControls::CompactSampledTopK;
        let prepare = |body: &[u8]| {
            let head = super::RequestHead::post("/v1/chat/completions")
                .with_header("host", "127.0.0.1:8080")
                .with_header("authorization", format!("Bearer {key}"))
                .with_header("content-type", "application/json")
                .with_header("content-length", body.len().to_string());
            policy.check_head(&head)?.prepare(body)
        };
        let default = prepare(br#"{"messages":[{"role":"user","content":"rain"}]}"#)?;
        let mut expected: serde_json::Value =
            serde_json::from_slice(&default.body).map_err(|_| Rejection::ChatSchema)?;
        for top_k in 1..=20 {
            let body =
                format!(r#"{{"messages":[{{"role":"user","content":"rain"}}],"top_k":{top_k}}}"#);
            let prepared = prepare(body.as_bytes())?;
            let canonical: serde_json::Value =
                serde_json::from_slice(&prepared.body).map_err(|_| Rejection::ChatSchema)?;
            expected["top_k"] = serde_json::json!(top_k);
            assert_eq!(canonical, expected);
        }
        for unsupported in [
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":0}"#.as_slice(),
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":21}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":null}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":4,"temperature":0.5}"#,
            br#"{"messages":[{"role":"user","content":"rain"}],"top_k":4,"logprobs":true}"#,
        ] {
            assert_eq!(prepare(unsupported).err(), Some(Rejection::ChatSchema));
        }
        Ok(())
    }

    #[test]
    fn suffix_request_width_is_gated_and_retained_in_counted_bytes() -> Result<(), super::Rejection>
    {
        use super::{Rejection, RequestPolicy};

        let key = "a".repeat(64);
        let disabled = RequestPolicy::new(8080, &key)?;
        let mut enabled = RequestPolicy::new(8080, &key)?;
        enabled.suffix_speculation = true;
        let prepare = |policy: &RequestPolicy, body: &[u8]| {
            let head = super::RequestHead::post("/v1/chat/completions")
                .with_header("host", "127.0.0.1:8080")
                .with_header("authorization", format!("Bearer {key}"))
                .with_header("content-type", "application/json")
                .with_header("content-length", body.len().to_string());
            policy.check_head(&head)?.prepare(body)
        };
        let plain = br#"{"messages":[{"role":"user","content":"Copy this."}]}"#;
        assert_eq!(
            prepare(&disabled, plain)?.body,
            prepare(&enabled, plain)?.body
        );

        for n_max in 0_u8..=8 {
            let request = format!(
                r#"{{"messages":[{{"role":"user","content":"Copy this."}}],"speculative":{{"n_max":{n_max}}}}}"#
            );
            let body = request.as_bytes();
            assert_eq!(prepare(&disabled, body).err(), Some(Rejection::ChatSchema));
            let pending = prepare(&enabled, body)?;
            let mut counted = Vec::new();
            let admitted = pending.admit(|canonical| {
                let value: serde_json::Value =
                    serde_json::from_slice(canonical).map_err(|_| Rejection::ChatSchema)?;
                assert_eq!(value["speculative"], serde_json::json!({"n_max":n_max}));
                counted.extend_from_slice(canonical);
                Ok(1)
            })?;
            assert_eq!(counted, admitted.backend_body());
        }
        for raw in [
            "null",
            "[]",
            "[2]",
            "{}",
            r#"{"n_max":null}"#,
            r#"{"n_max":-1}"#,
            r#"{"n_max":9}"#,
            r#"{"n_max":2.0}"#,
            r#"{"n_max":"2"}"#,
            r#"{"n_max":2,"extra":1}"#,
            r#"{"n_max":2,"n_max":3}"#,
            r#"{"n_max":2},"speculative":{"n_max":3}"#,
        ] {
            let request = format!(
                r#"{{"messages":[{{"role":"user","content":"Copy this."}}],"speculative":{raw}}}"#
            );
            assert_eq!(
                prepare(&enabled, request.as_bytes()).err(),
                Some(Rejection::ChatSchema),
                "{raw}"
            );
        }
        Ok(())
    }

    #[test]
    fn multimodal_image_digest_cache_accelerates_repeats_rejects_invalid_and_bounds_lru()
    -> Result<(), super::Rejection> {
        use super::{
            IMAGE_VALIDATION_CACHE_CAPACITY, Rejection, RequestPolicy, ValidatedImageCache,
        };

        let cache = ValidatedImageCache::new();
        for i in 0..IMAGE_VALIDATION_CACHE_CAPACITY {
            let mut digest = [0_u8; 32];
            let index = u64::try_from(i).map_err(|_| Rejection::Configuration)?;
            digest[0..8].copy_from_slice(&index.to_le_bytes());
            cache.insert(digest);
        }
        assert_eq!(cache.len(), IMAGE_VALIDATION_CACHE_CAPACITY);

        let mut oldest = [0_u8; 32];
        oldest[0..8].copy_from_slice(&0_u64.to_le_bytes());
        assert!(cache.contains_and_touch(&oldest));

        let mut newest = [0_u8; 32];
        let newest_index =
            u64::try_from(IMAGE_VALIDATION_CACHE_CAPACITY).map_err(|_| Rejection::Configuration)?;
        newest[0..8].copy_from_slice(&newest_index.to_le_bytes());
        cache.insert(newest);
        assert_eq!(cache.len(), IMAGE_VALIDATION_CACHE_CAPACITY);
        assert!(cache.contains_and_touch(&oldest));

        let mut evicted = [0_u8; 32];
        evicted[0..8].copy_from_slice(&1_u64.to_le_bytes());
        assert!(!cache.contains_and_touch(&evicted));

        let key = "b".repeat(64);
        let policy = RequestPolicy::new(8080, &key)?.with_vision(true);
        let valid_turn1 = br#"{"messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,eA=="}}]}]}"#;
        let valid_turn2 = br#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,eA=="}}]},{"role":"assistant","content":"ok"},{"role":"user","content":"next"}]}"#;
        let invalid_turn = br#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA!"}}]}]}"#;
        let head = |len: usize| {
            Ok::<_, Rejection>(
                super::RequestHead::post("/v1/chat/completions")
                    .with_header("host", "127.0.0.1:8080")
                    .with_header("authorization", format!("Bearer {key}"))
                    .with_header("content-type", "application/json")
                    .with_header("content-length", len.to_string()),
            )
        };
        policy
            .check_head(&head(valid_turn1.len())?)?
            .prepare(valid_turn1)?;
        policy
            .check_head(&head(valid_turn2.len())?)?
            .prepare(valid_turn2)?;
        assert_eq!(
            policy
                .check_head(&head(invalid_turn.len())?)?
                .prepare(invalid_turn)
                .err(),
            Some(Rejection::ChatSchema)
        );
        #[cfg(windows)]
        assert_eq!(policy.validated_image_cache_len(), 1);
        Ok(())
    }

    #[test]
    fn multi_slot_lora_canonicalizes_and_rejects_unconfigured_or_duplicate_slots()
    -> Result<(), Rejection> {
        let key = "c".repeat(64);
        let mut policy = RequestPolicy::new(8080, &key)?;
        policy.daisyrose_lora = true;
        policy.daisyrose_default_scale_tenths = 8;
        policy.extra_lora_slots = 2;

        let head = |len: usize| {
            Ok::<_, Rejection>(
                super::RequestHead::post("/v1/chat/completions")
                    .with_header("host", "127.0.0.1:8080")
                    .with_header("authorization", format!("Bearer {key}"))
                    .with_header("content-type", "application/json")
                    .with_header("content-length", len.to_string()),
            )
        };

        let ordinary = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
        for (primary, expected) in [
            (
                true,
                serde_json::json!([{"id":0,"scale":0.8},{"id":1,"scale":1.0},{"id":2,"scale":1.0}]),
            ),
            (
                false,
                serde_json::json!([{"id":1,"scale":1.0},{"id":2,"scale":1.0}]),
            ),
        ] {
            policy.daisyrose_lora = primary;
            let prepared = policy
                .check_head(&head(ordinary.len())?)?
                .prepare(ordinary)?;
            let counted = prepared.body.clone();
            let admitted = prepared.admit(|body| {
                assert_eq!(body, counted);
                Ok(1)
            })?;
            let value: serde_json::Value = serde_json::from_slice(admitted.backend_body())
                .map_err(|_| Rejection::Configuration)?;
            assert_eq!(value["lora"], expected);
        }
        policy.daisyrose_lora = true;

        let stacked = br#"{"messages":[{"role":"user","content":"hi"}],"lora":[{"id":2,"scale":1.25},{"id":0,"scale":0.5}]}"#;
        let prepared = policy.check_head(&head(stacked.len())?)?.prepare(stacked)?;
        let value: serde_json::Value =
            serde_json::from_slice(&prepared.body).map_err(|_| Rejection::Configuration)?;
        assert_eq!(
            value["lora"],
            serde_json::json!([{"id": 0, "scale": 0.5}, {"id": 2, "scale": 1.25}])
        );

        let fallback_slot0 =
            br#"{"messages":[{"role":"user","content":"hi"}],"lora":[{"id":1,"scale":1.5}]}"#;
        let prepared = policy
            .check_head(&head(fallback_slot0.len())?)?
            .prepare(fallback_slot0)?;
        let value: serde_json::Value =
            serde_json::from_slice(&prepared.body).map_err(|_| Rejection::Configuration)?;
        assert_eq!(
            value["lora"],
            serde_json::json!([{"id": 0, "scale": 0.8}, {"id": 1, "scale": 1.5}])
        );

        for invalid in [
            br#"{"messages":[{"role":"user","content":"hi"}],"lora":[{"id":3,"scale":1.0}]}"#.as_slice(),
            br#"{"messages":[{"role":"user","content":"hi"}],"lora":[{"id":1,"scale":1.0},{"id":1,"scale":0.5}]}"#.as_slice(),
            br#"{"messages":[{"role":"user","content":"hi"}],"daisyrose_scale":0.5,"lora":[{"id":0,"scale":0.5}]}"#.as_slice(),
            br#"{"messages":[{"role":"user","content":"hi"}],"lora":[{"id":1,"scale":2.5}]}"#.as_slice(),
        ] {
            assert_eq!(
                policy
                    .check_head(&head(invalid.len())?)?
                    .prepare(invalid)
                    .err(),
                Some(Rejection::ChatSchema)
            );
        }
        Ok(())
    }
}
