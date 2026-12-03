//! The only caller-controlled adapter value is a bounded scale for pinned DaisyRose slot 0.

use super::{PendingChat, Rejection, RequestPolicy};
use http::Request;
use serde_json::{Value, json};

const CHAT: &[u8] = br#"{"messages":[{"role":"user","content":"Write a scene."}]}"#;

fn prepare_with(body: &[u8], daisyrose_enabled: bool) -> Result<PendingChat, Rejection> {
    prepare_with_default(body, daisyrose_enabled, 0)
}

fn prepare_with_default(
    body: &[u8],
    daisyrose_enabled: bool,
    daisyrose_default_scale_tenths: u8,
) -> Result<PendingChat, Rejection> {
    let key = "a".repeat(64);
    let mut policy = RequestPolicy::new(8080, &key)?;
    // Production can set this only inside the owned launcher's verified service.
    policy.daisyrose_lora = daisyrose_enabled;
    policy.daisyrose_default_scale_tenths = daisyrose_default_scale_tenths;
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("host", "127.0.0.1:8080")
        .header("authorization", format!("Bearer {key}"))
        .header("content-type", "application/json")
        .header("content-length", body.len())
        .body(())
        .map_err(|_| Rejection::Configuration)?;
    policy.check_head(&request.into_parts().0)?.prepare(body)
}

fn body_with(scale: &str) -> String {
    format!(
        r#"{{"messages":[{{"role":"user","content":"Write a scene."}}],"daisyrose_scale":{scale}}}"#
    )
}

fn canonical_with_default(
    body: &[u8],
    daisyrose_enabled: bool,
    default_tenths: u8,
) -> Result<Value, Rejection> {
    let admitted =
        prepare_with_default(body, daisyrose_enabled, default_tenths)?.admit(|_| Ok(1))?;
    serde_json::from_slice(admitted.backend_body()).map_err(|_| Rejection::ChatSchema)
}

#[test]
fn pinned_daisyrose_defaults_without_changing_other_policy() -> Result<(), Rejection> {
    let baseline = canonical_with_default(CHAT, false, 0)?;
    assert!(baseline.get("lora").is_none());
    let mut enabled = canonical_with_default(CHAT, true, 10)?;
    let lora = enabled.as_object_mut().and_then(|body| body.remove("lora"));
    assert_eq!(lora, Some(json!([{ "id": 0, "scale": 1.0 }])));
    assert_eq!(enabled, baseline);
    Ok(())
}

#[test]
fn pinned_daisyrose_scale_is_identical_for_counting_and_generation() -> Result<(), Rejection> {
    for (scale, expected) in [("0", json!(0.0)), ("1.0", json!(1.0)), ("2", json!(2.0))] {
        let pending = prepare_with(body_with(scale).as_bytes(), true)?;
        let counted = pending.body.clone();
        let decoded: Value = serde_json::from_slice(&counted).map_err(|_| Rejection::ChatSchema)?;
        assert_eq!(decoded["lora"], json!([{ "id": 0, "scale": expected }]));
        assert!(decoded.get("daisyrose_scale").is_none());
        let admitted = pending.admit(|body| {
            assert_eq!(body, counted);
            Ok(1)
        })?;
        assert_eq!(admitted.backend_body(), counted);
    }
    Ok(())
}

#[test]
fn pinned_daisyrose_rejects_invalid_scales_and_arbitrary_adapters() {
    for scale in [
        "null",
        "true",
        "false",
        r#""1.0""#,
        "[]",
        "{}",
        "-0.1",
        "2.00000001",
        "3",
        "1e309",
        "NaN",
        "Infinity",
    ] {
        assert!(matches!(
            prepare_with(body_with(scale).as_bytes(), true),
            Err(Rejection::ChatSchema)
        ));
    }
    for extra in [
        r#""daisyrose_scale":1.0,"daisyrose_scale":1.0"#,
        r#""lora":[{"id":0,"scale":1.0}]"#,
        r#""daisyrose_scale":1.0,"lora":[]"#,
        r#""abliteration_scale":1.3"#,
    ] {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"text"}}],{extra}}}"#);
        assert!(matches!(
            prepare_with(body.as_bytes(), true),
            Err(Rejection::ChatSchema)
        ));
    }
}

#[test]
fn daisyrose_lora_defaults_to_zero_maps_slot_zero_and_rejects_when_unconfigured()
-> Result<(), Rejection> {
    // Unconfigured DaisyRose rejects explicit daisyrose_scale.
    let explicit_daisy =
        br#"{"messages":[{"role":"user","content":"Write a scene."}],"daisyrose_scale":0.5}"#;
    assert_eq!(
        canonical_with_default(explicit_daisy, false, 0).err(),
        Some(Rejection::ChatSchema)
    );

    // DaisyRose maps directly to slot id 0, defaulting to 0.0 when tenths == 0.
    let daisy_only = canonical_with_default(explicit_daisy, true, 0)?;
    assert_eq!(daisy_only["lora"], json!([{"id": 0, "scale": 0.5}]));
    let daisy_only_default = canonical_with_default(CHAT, true, 0)?;
    assert_eq!(daisy_only_default["lora"], json!([{"id": 0, "scale": 0.0}]));
    Ok(())
}

#[test]
fn daisyrose_lora_uses_configured_default_scale_and_preserves_explicit_override()
-> Result<(), Rejection> {
    // Omitted daisyrose_scale picks up the promoted lock default (1.0).
    assert_eq!(
        canonical_with_default(CHAT, true, 10)?["lora"],
        json!([{"id": 0, "scale": 1.0}])
    );

    // Explicit 0.0 and 0.5 overrides still beat the default scale.
    let explicit_zero =
        br#"{"messages":[{"role":"user","content":"Write a scene."}],"daisyrose_scale":0.0}"#;
    let explicit_half =
        br#"{"messages":[{"role":"user","content":"Write a scene."}],"daisyrose_scale":0.5}"#;
    assert_eq!(
        canonical_with_default(explicit_zero, true, 10)?["lora"],
        json!([{"id": 0, "scale": 0.0}])
    );
    assert_eq!(
        canonical_with_default(explicit_half, true, 10)?["lora"],
        json!([{"id": 0, "scale": 0.5}])
    );
    Ok(())
}

#[test]
fn legacy_abliteration_scale_is_rejected_even_with_daisyrose_enabled() -> Result<(), Rejection> {
    let legacy = br#"{"messages":[{"role":"user","content":"Write a scene."}],"abliteration_scale":1.3,"daisyrose_scale":0.5}"#;
    assert_eq!(
        canonical_with_default(legacy, true, 10).err(),
        Some(Rejection::ChatSchema)
    );
    let legacy_only =
        br#"{"messages":[{"role":"user","content":"Write a scene."}],"abliteration_scale":1.3}"#;
    assert_eq!(
        canonical_with_default(legacy_only, true, 10).err(),
        Some(Rejection::ChatSchema)
    );
    Ok(())
}

#[test]
fn residual_projection_policy_validates_defaults_overrides_bands_and_coexists_with_daisyrose()
-> Result<(), Rejection> {
    fn prepare_rp(
        body: &[u8],
        daisyrose_enabled: bool,
        rp: Option<crate::ResidualProjectionPolicy>,
    ) -> Result<Value, Rejection> {
        let key = "a".repeat(64);
        let mut policy = RequestPolicy::new(8080, &key)?;
        policy.daisyrose_lora = daisyrose_enabled;
        policy.daisyrose_default_scale_tenths = 10;
        policy.residual_projection = rp;
        let request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("host", "127.0.0.1:8080")
            .header("authorization", format!("Bearer {key}"))
            .header("content-type", "application/json")
            .header("content-length", body.len())
            .body(())
            .map_err(|_| Rejection::Configuration)?;
        let pending = policy.check_head(&request.into_parts().0)?.prepare(body)?;
        let admitted = pending.admit(|_| Ok(1))?;
        serde_json::from_slice(admitted.backend_body()).map_err(|_| Rejection::ChatSchema)
    }

    // Unconfigured rejects explicit residual_projection and emits nothing when omitted.
    let explicit_rp = br#"{"messages":[{"role":"user","content":"Write a scene."}],"residual_projection":{"scale":1.0,"norm_preserving":true,"layer_min":46,"layer_max":63}}"#;
    assert_eq!(
        prepare_rp(explicit_rp, true, None).err(),
        Some(Rejection::ChatSchema)
    );
    assert!(
        prepare_rp(CHAT, false, None)?
            .get("residual_projection")
            .is_none()
    );

    // Configured with default_enabled = false emits 0.0 when omitted and forwards norm_preserving/band when specified.
    let rp_off_default = Some(crate::ResidualProjectionPolicy {
        default_enabled: false,
        default_scale_tenths: 10,
        default_norm_preserving: true,
        threshold_supported: false,
        is_v2: false,
    });
    let defaulted_off = prepare_rp(CHAT, true, rp_off_default)?;
    assert_eq!(
        defaulted_off["residual_projection"],
        json!({ "scale": 0.0, "norm_preserving": true })
    );
    assert!(
        defaulted_off["residual_projection"]
            .get("threshold")
            .is_none()
    );
    assert_eq!(defaulted_off["lora"], json!([{ "id": 0, "scale": 1.0 }]));

    let overridden = prepare_rp(explicit_rp, true, rp_off_default)?;
    assert_eq!(
        overridden["residual_projection"],
        json!({ "scale": 1.0, "norm_preserving": true, "layer_min": 46, "layer_max": 63 })
    );
    assert!(overridden["residual_projection"].get("threshold").is_none());
    assert_eq!(overridden["lora"], json!([{ "id": 0, "scale": 1.0 }]));

    // Configured with default_enabled = true emits 1.0 when omitted, while explicit -0.0 normalizes to 0.0.
    let rp_on_default = Some(crate::ResidualProjectionPolicy {
        default_enabled: true,
        default_scale_tenths: 10,
        default_norm_preserving: true,
        threshold_supported: false,
        is_v2: false,
    });
    assert_eq!(
        prepare_rp(CHAT, false, rp_on_default)?["residual_projection"],
        json!({ "scale": 1.0, "norm_preserving": true })
    );
    let neg_zero = br#"{"messages":[{"role":"user","content":"Write a scene."}],"residual_projection":{"scale":-0.0}}"#;
    assert_eq!(
        prepare_rp(neg_zero, false, rp_on_default)?["residual_projection"],
        json!({ "scale": 0.0, "norm_preserving": false })
    );

    // Valid single-sided and named layer bands are forwarded without threshold.
    for (request, expected) in [
        (
            br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"norm_preserving":true,"layer_min":24,"layer_max":47}}"#.as_slice(),
            json!({ "scale": 1.0, "norm_preserving": true, "layer_min": 24, "layer_max": 47 }),
        ),
        (
            br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_min":40,"layer_max":63}}"#,
            json!({ "scale": 1.0, "norm_preserving": false, "layer_min": 40, "layer_max": 63 }),
        ),
        (
            br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_min":0,"layer_max":0}}"#,
            json!({ "scale": 1.0, "norm_preserving": false, "layer_min": 0, "layer_max": 0 }),
        ),
        (
            br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_min":10}}"#,
            json!({ "scale": 1.0, "norm_preserving": false, "layer_min": 10 }),
        ),
        (
            br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_max":50}}"#,
            json!({ "scale": 1.0, "norm_preserving": false, "layer_max": 50 }),
        ),
    ] {
        let out = prepare_rp(request, false, rp_off_default)?;
        assert_eq!(out["residual_projection"], expected);
        assert!(out["residual_projection"].get("threshold").is_none());
    }

    // Invalid scales, unknown keys, nulls, out-of-range layer bounds, inverted bands, and gated threshold reject.
    for bad in [
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":null}"#.as_slice(),
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":[]}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":2.01}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":-0.1}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_min":64}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_max":64}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_min":30,"layer_max":20}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_min":null}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"layer_max":-1}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"threshold":0.0}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"threshold":0.25}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"threshold":null}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0,"unknown":1}}"#,
        br#"{"messages":[{"role":"user","content":"hi"}],"abliteration_scale":1.0}"#,
    ] {
        assert_eq!(prepare_rp(bad, false, rp_on_default).err(), Some(Rejection::ChatSchema));
    }

    // When v2 threshold gating is supported, valid thresholds forward while omitted threshold stays absent.
    let rp_v2 = Some(crate::ResidualProjectionPolicy {
        default_enabled: false,
        default_scale_tenths: 10,
        default_norm_preserving: true,
        threshold_supported: true,
        is_v2: false,
    });
    let omitted_threshold = prepare_rp(explicit_rp, false, rp_v2)?;
    assert!(
        omitted_threshold["residual_projection"]
            .get("threshold")
            .is_none()
    );
    let default_v2 = prepare_rp(CHAT, false, rp_v2)?;
    assert!(default_v2["residual_projection"].get("threshold").is_none());

    for (raw_threshold, expected) in [("0.0", 0.0_f64), ("0.25", 0.25_f64), ("1000.0", 1000.0_f64)]
    {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"hi"}}],"residual_projection":{{"scale":1.0,"norm_preserving":true,"layer_min":24,"layer_max":47,"threshold":{raw_threshold}}}}}"#
        );
        let out = prepare_rp(body.as_bytes(), false, rp_v2)?;
        assert_eq!(
            out["residual_projection"],
            json!({
                "scale": 1.0,
                "norm_preserving": true,
                "layer_min": 24,
                "layer_max": 47,
                "threshold": expected,
            })
        );
    }

    for bad_threshold in [
        "-0.0",
        "-0.1",
        "1000.01",
        "null",
        r#""0.25""#,
        "NaN",
        "Infinity",
    ] {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"hi"}}],"residual_projection":{{"scale":1.0,"threshold":{bad_threshold}}}}}"#
        );
        assert_eq!(
            prepare_rp(body.as_bytes(), false, rp_v2).err(),
            Some(Rejection::ChatSchema),
            "expected ChatSchema rejection for threshold {bad_threshold}"
        );
    }

    // For v2 bundles (`is_v2: true`), omitted `norm_preserving` remains absent (`None`)
    // instead of defaulting to `Some(false)`, while v1 (`is_v2: false`) still emits `Some(false)`.
    let rp_bundle_v2 = Some(crate::ResidualProjectionPolicy {
        default_enabled: true,
        default_scale_tenths: 10,
        default_norm_preserving: true,
        threshold_supported: false,
        is_v2: true,
    });
    let omitted_np_body =
        br#"{"messages":[{"role":"user","content":"hi"}],"residual_projection":{"scale":1.0}}"#;
    let v2_omitted_np = prepare_rp(omitted_np_body, false, rp_bundle_v2)?;
    assert_eq!(
        v2_omitted_np["residual_projection"],
        json!({ "scale": 1.0 })
    );
    assert!(
        v2_omitted_np["residual_projection"]
            .get("norm_preserving")
            .is_none()
    );
    let v1_omitted_np = prepare_rp(omitted_np_body, false, rp_on_default)?;
    assert_eq!(
        v1_omitted_np["residual_projection"],
        json!({ "scale": 1.0, "norm_preserving": false })
    );
    Ok(())
}

#[cfg(windows)]
mod transport {
    #![expect(clippy::unwrap_used, reason = "Transport fixtures must fail loudly.")]

    use crate::{
        Rejection,
        reception::ReceiveError,
        service::{LocalChatService, ServiceError},
        supervisor::ServeError,
    };
    use serde_json::{Value, json};
    use std::{sync::Arc, time::Duration};
    use tokio::{
        io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
        net::{TcpListener, TcpStream},
        task::{LocalSet, spawn_local},
        time::timeout,
    };

    const FRONT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const BACK: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const SCHEMA_REJECTION: &[u8] = concat!(
        "HTTP/1.1 400 Bad Request\r\n",
        "Connection: close\r\nCache-Control: no-store\r\n",
        "X-Content-Type-Options: nosniff\r\n",
        "Content-Type: application/json\r\nContent-Length: 41\r\n\r\n",
        r#"{"error":{"code":"invalid_chat_request"}}"#
    )
    .as_bytes();

    async fn request(port: u16, scale: f64) -> TcpStream {
        let body = serde_json::to_vec(&json!({
            "messages":[{"role":"user","content":"Name a tree."}],
            "stream":false, "max_completion_tokens":2, "daisyrose_scale":scale,
        }))
        .unwrap();
        let mut client = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {FRONT}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        client.write_all(head.as_bytes()).await.unwrap();
        client.write_all(&body).await.unwrap();
        client
    }

    async fn read_request(stream: &mut TcpStream) -> (String, Vec<u8>) {
        let mut reader = BufReader::new(stream);
        let mut head = String::new();
        loop {
            let mut line = String::new();
            assert!(reader.read_line(&mut line).await.unwrap() > 0);
            head.push_str(&line);
            assert!(head.len() <= crate::MAX_HEADER_BYTES);
            if line == "\r\n" {
                break;
            }
        }
        let length = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().unwrap())
            })
            .unwrap();
        assert!(length <= crate::MAX_BODY_BYTES);
        let mut body = vec![0; length];
        reader.read_exact(&mut body).await.unwrap();
        (head, body)
    }

    async fn respond(stream: &mut TcpStream, body: &[u8]) {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).await.unwrap();
        stream.write_all(body).await.unwrap();
        stream.shutdown().await.unwrap();
    }

    #[test]
    fn invalid_scale_returns_schema_error_before_backend_and_preserves_service() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            timeout(Duration::from_secs(2), async {
                let backend = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let mut service =
                    LocalChatService::bind(0, FRONT, backend.local_addr().unwrap().port(), BACK, 0)
                        .await
                        .unwrap();
                service.enable_daisyrose_lora(0).unwrap();
                let service = Arc::new(service);
                let worker = Arc::clone(&service);
                let rejected =
                    spawn_local(async move { worker.accept().await.unwrap().serve().await });
                // Keep the sending side open: this complete authenticated
                // schema rejection must send its fixed reply and close itself.
                let mut client = request(service.port(), 2.000_000_01).await;
                let mut bytes = Vec::new();
                client.read_to_end(&mut bytes).await.unwrap();
                assert_eq!(bytes, SCHEMA_REJECTION);
                assert_eq!(
                    rejected.await.unwrap(),
                    Err(ServiceError::Request(ServeError::Receive(
                        ReceiveError::Policy(Rejection::ChatSchema)
                    )))
                );
                tokio::task::yield_now().await;
                assert!(
                    std::future::poll_fn(|cx| {
                        std::task::Poll::Ready(backend.poll_accept(cx).is_pending())
                    })
                    .await
                );
                let worker = Arc::clone(&service);
                let serving =
                    spawn_local(async move { worker.accept().await.unwrap().serve().await });
                let backend_work = spawn_local(async move {
                    let (mut count, _) = backend.accept().await.unwrap();
                    let counted = read_request(&mut count).await;
                    respond(
                        &mut count,
                        br#"{"input_tokens":1,"object":"response.input_tokens"}"#,
                    )
                    .await;
                    drop(count);
                    let (mut generation, _) = backend.accept().await.unwrap();
                    let generated = read_request(&mut generation).await;
                    respond(&mut generation, br#"{"choices":[]}"#).await;
                    (counted, generated)
                });
                let mut client = request(service.port(), 1.3).await;
                let mut bytes = Vec::new();
                client.read_to_end(&mut bytes).await.unwrap();
                assert_eq!(serving.await.unwrap(), Ok(()));
                let ((count_head, counted), (generation_head, generated)) =
                    backend_work.await.unwrap();
                assert!(
                    count_head.starts_with("POST /v1/chat/completions/input_tokens HTTP/1.1\r\n")
                );
                assert!(generation_head.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
                assert_eq!(counted, generated);
                let canonical: Value = serde_json::from_slice(&counted).unwrap();
                assert_eq!(canonical["lora"], json!([{"id":0,"scale":1.3}]));
                assert!(bytes.starts_with(b"HTTP/1.1 200 OK\r\n"));
                assert!(bytes.ends_with(br#"{"choices":[]}"#));
            })
            .await
            .unwrap();
        }));
    }
}
