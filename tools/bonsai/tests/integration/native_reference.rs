//! Model-free native reference, row-parallel, public-pack, and replay fixture tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use bonsai_tools::{Result, native_reference};
use serde_json::{Map, Value, json};

const NATIVE_MODEL: &str = "e658f0f0736a03a4549535a439f9b07254ebf8ab88ae27cbe6e52d098ca5d1f5";
const NATIVE_ADAPTER: &str = "f1669534803d340a496015f5c45125f3437b4d13ec764f40e34488ce83967f42";
const ARITHMETIC_ID: &str = "public-mlx-f16-inverse1024-f16-rust-scalar-f32-dot-v2";
const REPLAY_SOURCE_FILES: &[&str] = &[
    "config/swift-lora.lock.json",
    "config/swift-lora.direction.json",
    "tools/native-reference/public-authoring-pins.json",
    "tools/native-reference/public_pack_reference.ps1",
    "tools/native-reference/public_pack_formats.ps1",
    "tools/native-reference/audit_public_reference.ps1",
    "tools/native-reference/reference_numerics.rs",
];

static NEXT_FIXTURE_ID: AtomicU64 = AtomicU64::new(1);

struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(prefix: &str) -> Result<Self> {
        let id = NEXT_FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).map_err(|error| error.to_string())?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn ref_run(request: &Value) -> Result<Value> {
    native_reference::run(request)
}

fn numerics(arguments: &[&str]) -> Result<Value> {
    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-reference-numerics"))
        .args(arguments)
        .output()
        .map_err(|error| format!("Failed to launch bonsai-reference-numerics: {error}"))?;
    if !output.status.success() {
        return Err("Bounded numerical helper rejected inputs.".into());
    }
    let text = std::str::from_utf8(&output.stdout).map_err(|error| error.to_string())?;
    serde_json::from_str(text.trim()).map_err(|error| error.to_string())
}

fn sha256_bytes(bytes: &[u8]) -> Result<String> {
    Ok(ref_run(&json!({
        "operation": "hash-bytes",
        "rawHex": const_hex::encode(bytes),
    }))?["sha256"]
        .as_str()
        .ok_or("Missing sha256 field.")?
        .to_owned())
}

fn sha256_file(path: &Path) -> Result<String> {
    Ok(ref_run(&json!({
        "operation": "hash-file",
        "path": path,
    }))?["sha256"]
        .as_str()
        .ok_or("Missing sha256 field.")?
        .to_owned())
}

fn write_f32_le(path: &Path, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|error| error.to_string())
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = u16::try_from((bits >> 16) & 0x8000).unwrap_or(0);
    let exponent = i32::try_from((bits >> 23) & 255).unwrap_or(0) - 127;
    let mantissa = bits & 0x7f_ffff;
    if exponent > 15 {
        return sign | 0x7c00 | u16::from(mantissa != 0 && !value.is_finite());
    }
    if exponent < -25 {
        return sign;
    }
    if exponent < -14 {
        let shift = u32::try_from(-exponent - 1).unwrap_or(0);
        let full = mantissa | 0x80_0000;
        let base = full >> shift;
        let rem = full & ((1_u32 << shift) - 1);
        let half = 1_u32 << (shift - 1);
        let rounded = base + u32::from(rem > half || (rem == half && (base & 1) == 1));
        return sign | u16::try_from(rounded).unwrap_or(0);
    }
    let base = mantissa >> 13;
    let rem = mantissa & 0x1fff;
    let rounded = base + u32::from(rem > 0x1000 || (rem == 0x1000 && (base & 1) == 1));
    let exp_bits = u16::try_from(exponent + 15).unwrap_or(0) << 10;
    sign | (exp_bits + u16::try_from(rounded).unwrap_or(0))
}

fn reference_blocks() -> Vec<u64> {
    (0..64_u64).filter(|b| (b + 1) % 4 != 0).collect()
}

fn write_native_seq_fixture(path: &Path, transposed: bool) -> Result<()> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0xaf14_3cd8_u32.to_le_bytes());
    bytes.extend_from_slice(&0_i32.to_le_bytes());
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&2_u32.to_le_bytes());
    for token in [0_i32, 1] {
        bytes.extend_from_slice(&token.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&token.to_le_bytes());
        bytes.extend_from_slice(&token.to_le_bytes());
        bytes.extend_from_slice(&0_i32.to_le_bytes());
    }
    bytes.extend_from_slice(&u32::from(transposed).to_le_bytes());
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&1_i32.to_le_bytes());
    bytes.extend_from_slice(&4_u64.to_le_bytes());
    for value in [1.0_f32, 2.0, 3.0, 4.0] {
        bytes.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
    }
    bytes.extend_from_slice(&1_i32.to_le_bytes());
    let v_values = if transposed {
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        [5.0_f32, 7.0, 6.0, 8.0]
    } else {
        bytes.extend_from_slice(&4_u64.to_le_bytes());
        [5.0_f32, 6.0, 7.0, 8.0]
    };
    for value in v_values {
        bytes.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
    }
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&1_i32.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    bytes.extend_from_slice(&4_u32.to_le_bytes());
    for values in [&[9.0_f32, 10.0, 11.0][..], &[12.0_f32, 13.0, 14.0, 15.0]] {
        bytes.extend_from_slice(&0_i32.to_le_bytes());
        bytes.extend_from_slice(
            &u64::try_from(values.len() * 4)
                .map_err(|e| e.to_string())?
                .to_le_bytes(),
        );
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    fs::write(path, bytes).map_err(|error| error.to_string())
}

fn read_small_components(path: &Path) -> Result<Vec<Value>> {
    let result = ref_run(&json!({
        "operation": "native-components",
        "path": path,
        "position": 1,
        "attention": [3],
        "recurrent": [0],
        "layers": 4,
        "width": 2,
        "convolution": 3,
        "matrix": 4,
    }))?;
    Ok(result
        .as_array()
        .ok_or("Missing components array.")?
        .clone())
}

fn write_native_control_records(dir: &Path, records: &[Value]) -> Result<()> {
    let mut lines = Vec::new();
    for record in records {
        lines.push(serde_json::to_string(record).map_err(|e| e.to_string())?);
    }
    fs::write(dir.join("stdout.txt"), lines.join("\n") + "\n").map_err(|e| e.to_string())
}

fn default_native_control_records(backend: &str, workers: u64, operations: u64) -> Vec<Value> {
    vec![
        json!({ "event": "weights-loaded", "model_sha256": NATIVE_MODEL, "weight_representation": "current-repacked-PTQ1_0" }),
        json!({ "event": "rank-one-adapter-loaded", "model_sha256": NATIVE_MODEL, "adapter_sha256": NATIVE_ADAPTER, "target_pairs": 129, "scale_bits": "3fa66666" }),
        json!({ "event": "forward-step", "position": 0, "input_token": 248_045, "backend_requested": backend, "row_workers": workers, "parallel_row_operations": operations }),
    ]
}

// =========================================================================
// Native-reference compare tests (ported from tools/native-reference/test_compare.ps1)
// =========================================================================

#[test]
fn native_compare_transposed_v_and_complete_recurrent_inventory_match_logical_rows() -> Result<()> {
    let scratch = Scratch::new("native-compare-rows")?;
    let expected: BTreeMap<&str, &[f32]> = BTreeMap::from([
        ("block-3-key-0.f32le", &[1.0_f32, 2.0][..]),
        ("block-3-key-1.f32le", &[3.0, 4.0]),
        ("block-3-value-0.f32le", &[5.0, 6.0]),
        ("block-3-value-1.f32le", &[7.0, 8.0]),
        ("block-0-convolution.f32le", &[9.0, 10.0, 11.0]),
        ("block-0-recurrent.f32le", &[12.0, 13.0, 14.0, 15.0]),
    ]);
    for transposed in [false, true] {
        let state = scratch.path().join(format!("state-{transposed}"));
        write_native_seq_fixture(&state, transposed)?;
        let components = read_small_components(&state)?;
        assert_eq!(components.len(), 6);
        for component in components {
            let name = component["path"].as_str().ok_or("Missing path.")?;
            let actual = scratch.path().join("actual");
            write_f32_le(&actual, expected[name])?;
            let result = numerics(&[
                "compare",
                state.to_str().ok_or("non-UTF-8 path")?,
                actual.to_str().ok_or("non-UTF-8 path")?,
                component["code"].as_str().ok_or("Missing code.")?,
                &component["offset"]
                    .as_u64()
                    .ok_or("Missing offset.")?
                    .to_string(),
                &component["elements"]
                    .as_u64()
                    .ok_or("Missing elements.")?
                    .to_string(),
                &component["stride"]
                    .as_u64()
                    .ok_or("Missing stride.")?
                    .to_string(),
                "0.001",
                "0.001",
                "plain",
            ])?;
            assert_eq!(result["byteExact"], true);
        }
    }
    Ok(())
}

#[test]
fn native_compare_state_decoder_rejects_truncation_trailing_bytes_and_changed_schema() -> Result<()>
{
    let scratch = Scratch::new("native-compare-decode")?;
    let path = scratch.path().join("state");
    write_native_seq_fixture(&path, true)?;
    let raw = fs::read(&path).map_err(|e| e.to_string())?;

    fs::write(&path, &raw[..raw.len() - 1]).map_err(|e| e.to_string())?;
    assert!(read_small_components(&path).is_err());

    let mut extended = raw.clone();
    extended.push(1);
    fs::write(&path, &extended).map_err(|e| e.to_string())?;
    assert!(read_small_components(&path).is_err());

    for offset in [0_usize, 4, 8] {
        let mut mutated = raw.clone();
        mutated[offset] = 2;
        fs::write(&path, &mutated).map_err(|e| e.to_string())?;
        assert!(read_small_components(&path).is_err());
    }
    Ok(())
}

#[test]
fn native_compare_capture_pre_read_bounds_reject_oversized_json_and_logits() -> Result<()> {
    let scratch = Scratch::new("native-compare-bounds")?;
    let path = scratch.path().join("bounded");
    fs::write(&path, [0_u8; 17]).map_err(|e| e.to_string())?;
    assert!(ref_run(&json!({ "operation": "read-bytes", "path": path, "maximum": 16 })).is_err());
    Ok(())
}

#[test]
fn native_compare_comparator_enforces_finite_values_exact_extents_and_original_tolerance()
-> Result<()> {
    let scratch = Scratch::new("native-compare-tol")?;
    let reference = scratch.path().join("reference");
    let actual = scratch.path().join("actual");
    fs::write(&reference, [0_u8, 60, 0, 128]).map_err(|e| e.to_string())?;

    for (val, expected_failed) in [(1.001_f32, 0_u64), (1.003, 1)] {
        write_f32_le(&actual, &[val, -0.0])?;
        let result = numerics(&[
            "compare",
            reference.to_str().ok_or("non-UTF-8")?,
            actual.to_str().ok_or("non-UTF-8")?,
            "f16",
            "0",
            "2",
            "2",
            "0.001",
            "0.001",
            "plain",
        ])?;
        assert_eq!(result["failedElements"], expected_failed);
    }

    write_f32_le(&actual, &[f32::NAN, 0.0])?;
    assert!(
        numerics(&[
            "compare",
            reference.to_str().ok_or("non-UTF-8")?,
            actual.to_str().ok_or("non-UTF-8")?,
            "f16",
            "0",
            "2",
            "2",
            "0.001",
            "0.001",
            "plain",
        ])
        .is_err()
    );
    write_f32_le(&actual, &[1.0])?;
    assert!(
        numerics(&[
            "compare",
            reference.to_str().ok_or("non-UTF-8")?,
            actual.to_str().ok_or("non-UTF-8")?,
            "f16",
            "0",
            "2",
            "2",
            "0.001",
            "0.001",
            "plain",
        ])
        .is_err()
    );
    Ok(())
}

#[test]
fn native_compare_exact_chunks_reject_nonfinite_values_and_preserve_signed_zero() -> Result<()> {
    let scratch = Scratch::new("native-compare-chunks")?;
    let reference = scratch.path().join("reference");
    let actual = scratch.path().join("actual");
    let mut values = Vec::with_capacity(4097);
    let palette = [0.0_f32, -0.0, 2.0_f32.powi(-24), -65504.0];
    for i in 0..4097 {
        values.push(palette[i % 4]);
    }
    for (format, stride) in [("f16", "2"), ("f32", "4")] {
        let mut raw = Vec::new();
        for &v in &values {
            if format == "f16" {
                raw.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            } else {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(&reference, &raw).map_err(|e| e.to_string())?;
        write_f32_le(&actual, &values)?;
        let result = numerics(&[
            "compare",
            reference.to_str().ok_or("non-UTF-8")?,
            actual.to_str().ok_or("non-UTF-8")?,
            format,
            "0",
            "4097",
            stride,
            "0.001",
            "0.001",
            "plain",
        ])?;
        assert_eq!(result["byteExact"], true);
        assert_eq!(result["failedElements"], 0);

        let mut flipped = fs::read(&actual).map_err(|e| e.to_string())?;
        flipped[7] ^= 0x80;
        fs::write(&actual, &flipped).map_err(|e| e.to_string())?;
        let result = numerics(&[
            "compare",
            reference.to_str().ok_or("non-UTF-8")?,
            actual.to_str().ok_or("non-UTF-8")?,
            format,
            "0",
            "4097",
            stride,
            "0.001",
            "0.001",
            "plain",
        ])?;
        assert_eq!(result["byteExact"], false);
        assert_eq!(result["failedElements"], 0);

        for index in [0_usize, 4095, 4096] {
            for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut mutated = values.clone();
                mutated[index] = special;
                write_f32_le(&actual, &mutated)?;
                assert!(
                    numerics(&[
                        "compare",
                        reference.to_str().ok_or("non-UTF-8")?,
                        actual.to_str().ok_or("non-UTF-8")?,
                        format,
                        "0",
                        "4097",
                        stride,
                        "0.001",
                        "0.001",
                        "plain",
                    ])
                    .is_err()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn native_compare_selected_adapter_condition_binds_loading_scale_and_rust_identity() -> Result<()> {
    for condition in ["standard", "loaded-zero", "no-adapter"] {
        let capture = json!({
            "adapterLoaded": condition != "no-adapter",
            "adapterScale": if condition == "standard" { 1.3 } else { 0.0 },
        });
        ref_run(&json!({
            "operation": "adapter-condition",
            "capture": capture,
            "condition": condition,
        }))?;
        for other in ["standard", "loaded-zero", "no-adapter", "unknown"] {
            if other != condition {
                assert!(
                    ref_run(&json!({
                        "operation": "adapter-condition",
                        "capture": capture,
                        "condition": other,
                    }))
                    .is_err()
                );
            }
        }
    }
    for scale in [json!(true), json!(null), json!("0"), json!(-0.0)] {
        assert!(
            ref_run(&json!({
                "operation": "adapter-condition",
                "capture": { "adapterLoaded": true, "adapterScale": scale },
                "condition": "loaded-zero",
            }))
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn native_compare_explicit_backend_and_control_binding_reject_substitutions() -> Result<()> {
    let scratch = Scratch::new("native-compare-controls")?;
    let capture = json!({ "adapterLoaded": true, "adapterScale": 1.3 });
    for backend in ["auto", "scalar", "neon"] {
        write_native_control_records(
            scratch.path(),
            &default_native_control_records(backend, 1, 0),
        )?;
        ref_run(&json!({
            "operation": "native-controls",
            "rust": scratch.path(),
            "capture": capture,
            "backend": backend,
            "rowWorkers": 1,
        }))?;
        for other in ["auto", "scalar", "neon", "unknown"] {
            if other != backend {
                assert!(
                    ref_run(&json!({
                        "operation": "native-controls",
                        "rust": scratch.path(),
                        "capture": capture,
                        "backend": other,
                        "rowWorkers": 1,
                    }))
                    .is_err()
                );
            }
        }
    }

    write_native_control_records(
        scratch.path(),
        &default_native_control_records("auto", 1, 0),
    )?;
    for bad_capture in [
        json!({ "adapterLoaded": true, "adapterScale": 0 }),
        json!({ "adapterLoaded": false, "adapterScale": 0 }),
    ] {
        assert!(
            ref_run(&json!({
                "operation": "native-controls",
                "rust": scratch.path(),
                "capture": bad_capture,
                "backend": "auto",
                "rowWorkers": 1,
            }))
            .is_err()
        );
    }

    for field in [
        "model_sha256",
        "adapter_sha256",
        "target_pairs",
        "scale_bits",
        "input_token",
    ] {
        let mut records = default_native_control_records("auto", 1, 0);
        let index = usize::from(field == "input_token") + 1;
        records[index][field] = match field {
            "target_pairs" => json!(128),
            "input_token" => json!(198),
            _ => json!("substituted"),
        };
        write_native_control_records(scratch.path(), &records)?;
        assert!(
            ref_run(&json!({
                "operation": "native-controls",
                "rust": scratch.path(),
                "capture": capture,
                "backend": "auto",
                "rowWorkers": 1,
            }))
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn native_compare_row_worker_controls_reject_cross_worker_and_missing_parallel_execution()
-> Result<()> {
    let scratch = Scratch::new("native-compare-workers")?;
    let capture = json!({ "adapterLoaded": true, "adapterScale": 1.3 });
    for workers in [1_u64, 4] {
        for backend in ["auto", "scalar", "neon"] {
            let operations = if workers == 4 { 123 } else { 0 };
            write_native_control_records(
                scratch.path(),
                &default_native_control_records(backend, workers, operations),
            )?;
            ref_run(&json!({
                "operation": "native-controls",
                "rust": scratch.path(),
                "capture": capture,
                "backend": backend,
                "rowWorkers": workers,
            }))?;
            let other = if workers == 4 { 1 } else { 4 };
            assert!(
                ref_run(&json!({
                    "operation": "native-controls",
                    "rust": scratch.path(),
                    "capture": capture,
                    "backend": backend,
                    "rowWorkers": other,
                }))
                .is_err()
            );
        }
    }

    for field in ["row_workers", "parallel_row_operations"] {
        for value in [Value::Null, json!(true), json!("4"), json!(-1), json!(1.0)] {
            let mut records = default_native_control_records("auto", 4, 123);
            if value.is_null() {
                records[2]
                    .as_object_mut()
                    .ok_or("Expected object.")?
                    .remove(field);
            } else {
                records[2][field] = value;
            }
            write_native_control_records(scratch.path(), &records)?;
            assert!(
                ref_run(&json!({
                    "operation": "native-controls",
                    "rust": scratch.path(),
                    "capture": capture,
                    "backend": "auto",
                    "rowWorkers": 4,
                }))
                .is_err()
            );
        }
    }

    for (workers, operations) in [(4_u64, 0_u64), (1, 1)] {
        write_native_control_records(
            scratch.path(),
            &default_native_control_records("auto", workers, operations),
        )?;
        assert!(
            ref_run(&json!({
                "operation": "native-controls",
                "rust": scratch.path(),
                "capture": capture,
                "backend": "auto",
                "rowWorkers": workers,
            }))
            .is_err()
        );
    }
    Ok(())
}

// =========================================================================
// Row-parallel tests (ported from tools/row-parallel/test_compare.ps1)
// =========================================================================

struct RowParallelFixture {
    _scratch: Scratch,
    serial: PathBuf,
    parallel: PathBuf,
    geometry: Value,
    original_parallel_stdout: String,
    original_serial_stdout: String,
}

impl RowParallelFixture {
    fn new(name: &str) -> Result<Self> {
        let scratch = Scratch::new(&format!("row-compare-{name}"))?;
        let serial = scratch.path().join("serial");
        let parallel = scratch.path().join("parallel");
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .ok_or("Missing repo root.")?;
        let lock_text = fs::read_to_string(root.join("config/swift-assessment.lock.json"))
            .map_err(|e| e.to_string())?;
        let lock_json: Value = serde_json::from_str(&lock_text).map_err(|e| e.to_string())?;
        let row_model = lock_json["model"]["sha256"]
            .as_str()
            .ok_or("Missing swift-assessment sha256.")?
            .to_owned();
        let row_graph = format!(
            "{row_model}:qwen35-text-v1:nonflash-f16:kv-f16:gdn-f32:prism-arm64-fused-v1:rank-one-lora-v1:{NATIVE_ADAPTER}:3fa66666"
        );
        let geometry = json!({
            "layers": 4, "width": 2, "convolution": 2, "recurrent": 3, "vocabulary": 8
        });
        let files = [
            ("logits-0.f32le", 8_usize),
            ("state-0/block-0-convolution.f32le", 2),
            ("state-0/block-0-recurrent.f32le", 3),
            ("state-0/block-1-convolution.f32le", 2),
            ("state-0/block-1-recurrent.f32le", 3),
            ("state-0/block-2-convolution.f32le", 2),
            ("state-0/block-2-recurrent.f32le", 3),
            ("state-0/block-3-key-0.f32le", 2),
            ("state-0/block-3-value-0.f32le", 2),
        ];
        let palette = [1.0_f32, f32::from_bits(0x8000_0000), 2.0];
        for (directory, workers, operations, ms) in
            [(&serial, 1_u64, 0_u64, 200_u64), (&parallel, 4, 6, 100)]
        {
            fs::create_dir_all(directory.join("state-0")).map_err(|e| e.to_string())?;
            write_native_control_records(
                directory,
                &[
                    json!({ "event": "weights-loaded", "model_sha256": row_model, "weight_representation": "PQ2_0" }),
                    json!({ "event": "rank-one-adapter-loaded", "adapter_sha256": NATIVE_ADAPTER, "model_sha256": row_model, "target_pairs": 129, "scale_bits": "3fa66666" }),
                    json!({
                        "event": "forward-step", "position": 0, "input_token": 248_045,
                        "backend_requested": "auto", "logit_count": 8, "row_workers": workers,
                        "parallel_row_operations": operations, "evaluation_milliseconds": ms,
                        "identity": row_graph, "greedy_token": 2, "checkpoint_bytes": 76,
                        "logits": directory.join("logits-0.f32le"),
                    }),
                ],
            )?;
            for (relative, count) in files {
                let values: Vec<f32> = (0..count).map(|i| palette[i % 3]).collect();
                write_f32_le(&directory.join(relative), &values)?;
            }
        }
        let original_parallel_stdout =
            fs::read_to_string(parallel.join("stdout.txt")).map_err(|e| e.to_string())?;
        let original_serial_stdout =
            fs::read_to_string(serial.join("stdout.txt")).map_err(|e| e.to_string())?;
        Ok(Self {
            _scratch: scratch,
            serial,
            parallel,
            geometry,
            original_parallel_stdout,
            original_serial_stdout,
        })
    }

    fn compare(&self) -> Result<Value> {
        ref_run(&json!({
            "operation": "row-compare",
            "serial": self.serial,
            "parallel": self.parallel,
            "geometry": self.geometry,
        }))
    }

    fn controls(&self, dir: &Path, workers: u64) -> Result<Value> {
        ref_run(&json!({
            "operation": "row-controls",
            "directory": dir,
            "workers": workers,
            "geometry": self.geometry,
        }))
    }

    fn read_records(&self, dir: &Path) -> Result<Vec<Value>> {
        let text = fs::read_to_string(dir.join("stdout.txt")).map_err(|e| e.to_string())?;
        text.lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).map_err(|e| e.to_string()))
            .collect()
    }
}

#[test]
fn row_parallel_complete_and_extent_and_nonfinite_and_signed_zero() -> Result<()> {
    let fixture = RowParallelFixture::new("core")?;
    let report = fixture.compare()?;
    assert_eq!(report["files"], 9);
    assert_eq!(report["elements"], 27);
    assert_eq!(report["observedEvaluationSpeedup"], 2.0);
    assert_eq!(report["performanceGatePassed"], false);
    assert_eq!(report["defaultMayChange"], false);

    // signed_zero
    let key_path = fixture.parallel.join("state-0/block-3-key-0.f32le");
    let orig_key = fs::read(&key_path).map_err(|e| e.to_string())?;
    write_f32_le(&key_path, &[1.0, 0.0])?;
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("bits differ")
    );
    fs::write(&key_path, orig_key).map_err(|e| e.to_string())?;

    let extra = fixture.parallel.join("extra.f32le");
    write_f32_le(&extra, &[1.0])?;
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("inventory")
    );
    fs::remove_file(&extra).map_err(|e| e.to_string())?;

    // nonfinite
    for dir in [&fixture.serial, &fixture.parallel] {
        write_f32_le(&dir.join("state-0/block-3-key-0.f32le"), &[f32::NAN, 1.0])?;
    }
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("nonfinite")
    );

    // extent & missing inventory
    for dir in [&fixture.serial, &fixture.parallel] {
        write_f32_le(&dir.join("state-0/block-1-recurrent.f32le"), &[1.0])?;
    }
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("extent")
    );
    for dir in [&fixture.serial, &fixture.parallel] {
        fs::remove_file(dir.join("state-0/block-1-recurrent.f32le")).map_err(|e| e.to_string())?;
    }
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("inventory")
    );
    Ok(())
}

#[test]
fn row_parallel_dispatch_controls_records_duration_binding_and_inventory() -> Result<()> {
    let fixture = RowParallelFixture::new("controls")?;

    // dispatch
    let mut recs = fixture.read_records(&fixture.parallel)?;
    recs[2]["parallel_row_operations"] = json!(0);
    write_native_control_records(&fixture.parallel, &recs)?;
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("dispatch")
    );
    fs::write(
        fixture.parallel.join("stdout.txt"),
        &fixture.original_parallel_stdout,
    )
    .map_err(|e| e.to_string())?;

    // controls
    for (idx, field, val) in [
        (0_usize, "model_sha256", json!("0".repeat(64))),
        (1, "scale_bits", json!("00000000")),
        (1, "target_pairs", json!("129")),
        (2, "input_token", json!(7)),
        (2, "row_workers", json!(2)),
        (2, "position", json!(0.0)),
    ] {
        let mut recs = fixture.read_records(&fixture.parallel)?;
        recs[idx][field] = val;
        write_native_control_records(&fixture.parallel, &recs)?;
        assert!(fixture.controls(&fixture.parallel, 4).is_err(), "{field}");
        fs::write(
            fixture.parallel.join("stdout.txt"),
            &fixture.original_parallel_stdout,
        )
        .map_err(|e| e.to_string())?;
    }

    // records
    let lines: Vec<String> = fixture
        .original_parallel_stdout
        .lines()
        .map(str::to_owned)
        .collect();
    for changed in [
        vec![lines[0].clone(), lines[1].clone()],
        vec![
            lines[0].clone(),
            lines[1].clone(),
            lines[2].clone(),
            lines[2].clone(),
        ],
        vec![
            lines[0].clone(),
            lines[1].clone(),
            lines[2].clone(),
            "{\"event\":\"error\"}".into(),
        ],
    ] {
        fs::write(
            fixture.parallel.join("stdout.txt"),
            changed.join("\n") + "\n",
        )
        .map_err(|e| e.to_string())?;
        assert!(fixture.compare().is_err());
    }
    fs::write(fixture.parallel.join("stdout.txt"), " ".repeat(65_537))
        .map_err(|e| e.to_string())?;
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("byte bound")
    );
    fs::write(
        fixture.parallel.join("stdout.txt"),
        &fixture.original_parallel_stdout,
    )
    .map_err(|e| e.to_string())?;

    // duration
    for val in [json!(0), json!(-1), json!(true), json!(240_001)] {
        let mut recs = fixture.read_records(&fixture.parallel)?;
        recs[2]["evaluation_milliseconds"] = val;
        write_native_control_records(&fixture.parallel, &recs)?;
        assert!(
            fixture
                .compare()
                .err()
                .unwrap_or_default()
                .contains("duration")
        );
        fs::write(
            fixture.parallel.join("stdout.txt"),
            &fixture.original_parallel_stdout,
        )
        .map_err(|e| e.to_string())?;
    }
    for nonfinite in ["NaN", "Infinity"] {
        let mutated = fixture.original_parallel_stdout.replace(
            "\"evaluation_milliseconds\":100",
            &format!("\"evaluation_milliseconds\":{nonfinite}"),
        );
        fs::write(fixture.parallel.join("stdout.txt"), mutated).map_err(|e| e.to_string())?;
        assert!(fixture.compare().is_err());
        fs::write(
            fixture.parallel.join("stdout.txt"),
            &fixture.original_parallel_stdout,
        )
        .map_err(|e| e.to_string())?;
    }

    // binding
    for (field, val) in [
        ("identity", json!("wrong-unbound-graph")),
        ("logits", json!("unrelated.f32le")),
        ("greedy_token", json!(999_999)),
        ("checkpoint_bytes", json!(0)),
        ("greedy_token", json!(7)),
    ] {
        for dir in [&fixture.serial, &fixture.parallel] {
            let mut recs = fixture.read_records(dir)?;
            recs[2][field] = val.clone();
            write_native_control_records(dir, &recs)?;
        }
        assert!(fixture.compare().is_err(), "{field}");
        fs::write(
            fixture.parallel.join("stdout.txt"),
            &fixture.original_parallel_stdout,
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            fixture.serial.join("stdout.txt"),
            &fixture.original_serial_stdout,
        )
        .map_err(|e| e.to_string())?;
    }

    // inventory
    let nested = fixture.parallel.join("state-0/nested");
    fs::create_dir(&nested).map_err(|e| e.to_string())?;
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("nested")
    );
    fs::remove_dir(&nested).map_err(|e| e.to_string())?;
    for i in 0..33 {
        fs::write(
            fixture.parallel.join(format!("extra-{i}.txt")),
            "bounded fixture",
        )
        .map_err(|e| e.to_string())?;
    }
    assert!(
        fixture
            .compare()
            .err()
            .unwrap_or_default()
            .contains("entry bound")
    );
    Ok(())
}

// =========================================================================
// Public-pack reference tests (ported from test_public_pack_reference.ps1)
// =========================================================================

fn make_reconstruction_fixture(
    dir: &Path,
    rows: usize,
    width: usize,
) -> Result<(PathBuf, u64, u64, u64, PathBuf, PathBuf, PathBuf)> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let affine_path = dir.join("affine");
    let mut data = Vec::new();
    let mut weight = vec![0x55_u8; rows * width / 4];
    weight[0] = (weight[0] & 0x3f) | 0x80;
    if rows == 2 {
        let pos = width + 1024 + 5;
        let byte_idx = pos / 4;
        let shift = (pos % 4) * 2;
        weight[byte_idx] = (weight[byte_idx] & !(3_u8 << shift)) | (2_u8 << shift);
    }
    data.extend_from_slice(&weight);
    let scales = u64::try_from(data.len()).map_err(|e| e.to_string())?;
    for _ in 0..(rows * width / 128) {
        data.extend_from_slice(&0x3c00_u16.to_le_bytes());
    }
    let biases = u64::try_from(data.len()).map_err(|e| e.to_string())?;
    for _ in 0..(rows * width / 128) {
        data.extend_from_slice(&0xbc00_u16.to_le_bytes());
    }
    let signs = u64::try_from(data.len()).map_err(|e| e.to_string())?;
    for i in 0..width {
        let sign = if (i & 8) == 0 { 1.0_f32 } else { -1.0_f32 };
        data.extend_from_slice(&sign.to_le_bytes());
    }
    fs::write(&affine_path, data).map_err(|e| e.to_string())?;

    let direction = dir.join("direction");
    if rows == 2 {
        write_f32_le(&direction, &[0.25, -0.75])?;
    } else {
        write_f32_le(&direction, &[1.0])?;
    }
    let output = dir.join("vector");
    let matrix = dir.join("matrix");
    Ok((
        affine_path,
        scales,
        biases,
        signs,
        direction,
        output,
        matrix,
    ))
}

fn invoke_reconstruction(
    affine: &Path,
    scales: u64,
    biases: u64,
    signs: u64,
    rows: usize,
    width: usize,
    direction: &Path,
    output: &Path,
    matrix: &Path,
) -> Result<Value> {
    numerics(&[
        "reconstruct",
        affine.to_str().ok_or("non-UTF-8")?,
        "0",
        &scales.to_string(),
        &biases.to_string(),
        &signs.to_string(),
        &rows.to_string(),
        &width.to_string(),
        direction.to_str().ok_or("non-UTF-8")?,
        output.to_str().ok_or("non-UTF-8")?,
        matrix.to_str().ok_or("non-UTF-8")?,
        "F32",
    ])
}

#[test]
fn public_pack_safetensors_and_gguf_adapter_header_validation() -> Result<()> {
    let scratch = Scratch::new("public-pack-headers")?;
    for bad in ["{\"x\":1,\"x\":2}", "{\"x\":NaN}", "{\"x\":1e999}", "{}{}"] {
        assert!(
            ref_run(
                &json!({ "operation": "decode-json", "rawHex": const_hex::encode(bad.as_bytes()) })
            )
            .is_err()
        );
    }
    assert!(ref_run(&json!({ "operation": "decode-json", "rawHex": "ff" })).is_err());

    for raw in [
        Vec::new(),
        4_194_305_u64.to_le_bytes().to_vec(),
        [&8_u64.to_le_bytes()[..], b"{}"].concat(),
    ] {
        let p = scratch.path().join("bad.safetensors");
        fs::write(&p, raw).map_err(|e| e.to_string())?;
        assert!(ref_run(&json!({ "operation": "safetensors-header", "path": p })).is_err());
    }

    let valid = json!({ "tensor": { "dtype": "F32", "shape": [1], "data_offsets": [0, 4] } });
    let raw = serde_json::to_string(&valid).map_err(|e| e.to_string())?;
    let file_bytes = raw.len() + 12;
    let desc = ref_run(&json!({
        "operation": "tensor-header",
        "header": raw,
        "fileBytes": file_bytes,
    }))?;
    let begin = desc["tensor"]["absoluteByteBegin"]
        .as_u64()
        .ok_or("begin")?;
    let end = desc["tensor"]["absoluteByteEnd"].as_u64().ok_or("end")?;
    assert_eq!(end - begin, 4);

    for (field, val) in [
        ("dtype", json!("UNKNOWN")),
        ("shape", json!([-1])),
        ("shape", json!([true])),
        ("shape", json!([1_000_000_001])),
        ("data_offsets", json!([0, 5])),
    ] {
        let mut mutated = valid.clone();
        mutated["tensor"][field] = val;
        let encoded = serde_json::to_string(&mutated).map_err(|e| e.to_string())?;
        assert!(
            ref_run(&json!({
                "operation": "tensor-header",
                "header": encoded,
                "fileBytes": encoded.len() + 12,
            }))
            .is_err()
        );
    }

    let duplicate_offset = json!({ "a": valid["tensor"], "b": valid["tensor"] });
    let gap_offset = json!({ "tensor": { "dtype": "F32", "shape": [1], "data_offsets": [4, 8] } });
    let bad_meta = json!({ "__metadata__": { "bad": 1 }, "tensor": valid["tensor"] });
    for bad_obj in [duplicate_offset, gap_offset, bad_meta] {
        let encoded = serde_json::to_string(&bad_obj).map_err(|e| e.to_string())?;
        assert!(
            ref_run(&json!({
                "operation": "tensor-header",
                "header": encoded,
                "fileBytes": encoded.len() + 16,
            }))
            .is_err()
        );
    }

    // Adapter reader checks
    let gguf_v2 = [b"GGUF".as_slice(), &2_u32.to_le_bytes()].concat();
    let gguf_257 = [
        b"GGUF".as_slice(),
        &3_u32.to_le_bytes(),
        &257_u64.to_le_bytes(),
        &0_u64.to_le_bytes(),
    ]
    .concat();
    for (idx, raw) in [Vec::new(), gguf_v2, gguf_257].into_iter().enumerate() {
        let p = scratch.path().join(format!("bad-{idx}.gguf"));
        fs::write(&p, raw).map_err(|e| e.to_string())?;
        assert!(ref_run(&json!({ "operation": "adapter", "path": p })).is_err());
    }
    for mode in ["metadata-count", "duplicate", "oversized-text"] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&258_u64.to_le_bytes());
        let kv_count: u64 = match mode {
            "metadata-count" => 129,
            "duplicate" => 2,
            _ => 1,
        };
        buf.extend_from_slice(&kv_count.to_le_bytes());
        if mode != "metadata-count" {
            let entries = if mode == "duplicate" { 2 } else { 1 };
            for _ in 0..entries {
                let key = b"general.type";
                buf.extend_from_slice(
                    &u64::try_from(key.len())
                        .map_err(|e| e.to_string())?
                        .to_le_bytes(),
                );
                buf.extend_from_slice(key);
                buf.extend_from_slice(&8_u32.to_le_bytes());
                if mode == "oversized-text" {
                    buf.extend_from_slice(&1_048_577_u64.to_le_bytes());
                } else {
                    let text = b"adapter";
                    buf.extend_from_slice(
                        &u64::try_from(text.len())
                            .map_err(|e| e.to_string())?
                            .to_le_bytes(),
                    );
                    buf.extend_from_slice(text);
                }
            }
        }
        let p = scratch.path().join(format!("bad-{mode}.gguf"));
        fs::write(&p, buf).map_err(|e| e.to_string())?;
        assert!(ref_run(&json!({ "operation": "adapter", "path": p })).is_err());
    }
    Ok(())
}

#[test]
fn public_pack_affine_f16_oracle_and_reconstruction_closed_form_and_rounding() -> Result<()> {
    let self_check = numerics(&["self-check"])?;
    assert_eq!(self_check["passed"], true);
    assert_eq!(self_check["binary16Roundtrips"], 63_488);
    assert_eq!(self_check["affineCases"], 184_320);

    let scratch = Scratch::new("public-pack-recon")?;

    // Closed-form inverse Hadamard + signs check
    let (affine, scales, biases, signs, direction, output, matrix) =
        make_reconstruction_fixture(&scratch.path().join("closed-form"), 2, 2048)?;
    invoke_reconstruction(
        &affine, scales, biases, signs, 2, 2048, &direction, &output, &matrix,
    )?;
    let raw = fs::read(&output).map_err(|e| e.to_string())?;
    assert_eq!(raw.len(), 2048 * 4);
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        let position = if i < 1024 { 3_u32 } else { 5_u32 };
        let amplitude = if i < 1024 { 0.25_f32 } else { -0.75_f32 };
        let parity = ((u32::try_from(i % 1024).unwrap_or(0)) & position).count_ones() % 2;
        let sign = if (i & 8) == 0 { 1.0_f32 } else { -1.0_f32 };
        let parity_sign = if parity == 1 { -1.0_f32 } else { 1.0_f32 };
        let expected = amplitude * parity_sign * sign / 32.0;
        let actual = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        assert_eq!(actual.to_bits(), expected.to_bits(), "index {i}");
    }

    // F16 checkpoint storage rounding check
    let (affine, scales, biases, signs, direction, output, matrix) =
        make_reconstruction_fixture(&scratch.path().join("rounding"), 1, 1024)?;
    let mut mutated = fs::read(&affine).map_err(|e| e.to_string())?;
    mutated[..256].fill(0x55);
    mutated[0] = 0x56;
    mutated[32] = 0x56;
    let s_idx = usize::try_from(scales).map_err(|e| e.to_string())? + 2;
    let b_idx = usize::try_from(biases).map_err(|e| e.to_string())? + 2;
    mutated[s_idx..s_idx + 2].copy_from_slice(&0x1000_u16.to_le_bytes());
    mutated[b_idx..b_idx + 2].copy_from_slice(&0x9000_u16.to_le_bytes());
    fs::write(&affine, mutated).map_err(|e| e.to_string())?;
    invoke_reconstruction(
        &affine, scales, biases, signs, 1, 1024, &direction, &output, &matrix,
    )?;
    let out_bytes = fs::read(&output).map_err(|e| e.to_string())?;
    let observed = f32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
    assert_eq!(observed, 0.03125_f32);

    // Invalid codes/biases/signs/scales reject
    for mode in ["code", "bias", "sign", "scale"] {
        let (affine, scales, biases, signs, direction, output, matrix) =
            make_reconstruction_fixture(&scratch.path().join(mode), 1, 1024)?;
        let mut mutated = fs::read(&affine).map_err(|e| e.to_string())?;
        match mode {
            "code" => mutated[0] = 0xff,
            "bias" => {
                let idx = usize::try_from(biases).map_err(|e| e.to_string())? + 1;
                mutated[idx] = 0x3c;
            }
            "sign" => {
                let idx = usize::try_from(signs).map_err(|e| e.to_string())?;
                mutated[idx..idx + 4].fill(0);
            }
            _ => {
                let idx = usize::try_from(scales).map_err(|e| e.to_string())? + 1;
                mutated[idx] = 0x7c;
            }
        }
        fs::write(&affine, mutated).map_err(|e| e.to_string())?;
        assert!(
            invoke_reconstruction(
                &affine, scales, biases, signs, 1, 1024, &direction, &output, &matrix,
            )
            .is_err(),
            "{mode}"
        );
    }
    Ok(())
}

#[test]
fn public_pack_metrics_config_transfer_directory_hosted_and_sealed_source() -> Result<()> {
    // audit-metrics tolerance boundary
    let pass_m = ref_run(&json!({
        "operation": "audit-metrics",
        "actualHex": const_hex::encode(0.000_009_f32.to_le_bytes()),
        "referenceHex": const_hex::encode(0.0_f32.to_le_bytes()),
        "count": 1,
        "absolute": 0.00001,
        "relative": 0.00001,
    }))?;
    let fail_m = ref_run(&json!({
        "operation": "audit-metrics",
        "actualHex": const_hex::encode(0.000_011_f32.to_le_bytes()),
        "referenceHex": const_hex::encode(0.0_f32.to_le_bytes()),
        "count": 1,
        "absolute": 0.00001,
        "relative": 0.00001,
    }))?;
    assert_eq!(pass_m["mismatchedElements"], 0);
    assert_eq!(fail_m["mismatchedElements"], 1);

    // public-config site checks
    let modules: Vec<Value> = reference_blocks()
        .into_iter()
        .map(|b| {
            json!({
                "path": format!("model.layers.{b}.linear_attn.out_proj"),
                "block": 1024,
                "dtype": "float16",
                "embedding": false,
            })
        })
        .collect();
    let valid_cfg = json!({
        "schema_version": 2,
        "model_type": "prism_hadamard_qwen35",
        "base_model_type": "qwen3_5",
        "tensor_namespace": "mlx-vlm-qwen3_5",
        "gdn_activation_layout": "grouped",
        "quantization": { "bits": 2, "group_size": 128, "mode": "affine" },
        "modules": modules,
    });
    let cfg_bytes = serde_json::to_vec(&valid_cfg).map_err(|e| e.to_string())?;
    let sites =
        ref_run(&json!({ "operation": "public-config", "rawHex": const_hex::encode(&cfg_bytes) }))?;
    assert_eq!(sites.as_array().map(Vec::len), Some(48));

    for mode in ["layout", "schema", "missing", "duplicate", "transform"] {
        let mut mutated = valid_cfg.clone();
        match mode {
            "layout" => mutated["gdn_activation_layout"] = json!("ungrouped"),
            "schema" => mutated["schema_version"] = json!(1),
            "missing" => {
                mutated["modules"] = Value::Array(
                    mutated["modules"]
                        .as_array()
                        .ok_or("modules")?
                        .iter()
                        .take(47)
                        .cloned()
                        .collect(),
                );
            }
            "duplicate" => {
                let first = mutated["modules"][0].clone();
                mutated["modules"]
                    .as_array_mut()
                    .ok_or("modules")?
                    .push(first);
            }
            _ => mutated["modules"][0]["block"] = json!(512),
        }
        let raw = serde_json::to_vec(&mutated).map_err(|e| e.to_string())?;
        assert!(
            ref_run(&json!({ "operation": "public-config", "rawHex": const_hex::encode(raw) }))
                .is_err(),
            "{mode}"
        );
    }

    // public-hosted isolated environment test via child process
    let base_env = [
        ("GITHUB_ACTIONS", "true"),
        ("RUNNER_ENVIRONMENT", "github-hosted"),
        ("RUNNER_OS", "Windows"),
        ("RUNNER_ARCH", "ARM64"),
        ("GITHUB_REPOSITORY", "symbiogenesis/SnapdragonBonsaiRunner"),
        ("GITHUB_REF", "refs/heads/main"),
        ("GITHUB_EVENT_NAME", "workflow_dispatch"),
        ("GITHUB_SHA", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    ];
    let ok = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args([
            "native-reference",
            "--json",
            "{\"operation\":\"public-hosted\"}",
        ])
        .env_clear()
        .envs(base_env)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(ok.status.success(), "public-hosted valid env failed");
    for (bad_k, bad_v) in [
        ("RUNNER_ENVIRONMENT", "self-hosted"),
        ("GITHUB_REF", "refs/heads/work"),
        ("RUNNER_ARCH", "X64"),
        ("GITHUB_SHA", "main"),
    ] {
        let bad = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
            .args([
                "native-reference",
                "--json",
                "{\"operation\":\"public-hosted\"}",
            ])
            .env_clear()
            .envs(base_env)
            .env(bad_k, bad_v)
            .output()
            .map_err(|e| e.to_string())?;
        assert!(
            !bad.status.success(),
            "expected rejection for {bad_k}={bad_v}"
        );
    }

    // transfer-validate
    let raw = b"fixed synthetic input";
    let pin = json!({ "bytes": raw.len(), "sha256": sha256_bytes(raw)? });
    ref_run(
        &json!({ "operation": "transfer-validate", "rawHex": const_hex::encode(raw), "pin": pin }),
    )?;
    for bad in [
        &raw[..raw.len() - 1],
        &[raw, &[1_u8][..]].concat(),
        &vec![0_u8; raw.len()],
    ] {
        assert!(
            ref_run(
                &json!({ "operation": "transfer-validate", "rawHex": const_hex::encode(bad), "pin": pin })
            )
            .is_err()
        );
    }

    // public-directories
    let scratch = Scratch::new("public-pack-dirs")?;
    let temporary = scratch.path().join("admission");
    let outside = scratch.path().join("admission-outside");
    fs::create_dir(&temporary).map_err(|e| e.to_string())?;
    fs::create_dir(&outside).map_err(|e| e.to_string())?;
    let data = temporary.join("new/data");
    let evidence = temporary.join("new/evidence");
    ref_run(
        &json!({ "operation": "public-directories", "data": data, "evidence": evidence, "temporary": temporary }),
    )?;
    ref_run(
        &json!({ "operation": "public-directories", "data": data, "evidence": data.with_file_name("data-evidence"), "temporary": temporary }),
    )?;
    assert!(!temporary.join("new").exists());
    for (d, e) in [
        (PathBuf::from("relative"), evidence.clone()),
        (outside.join("data"), evidence.clone()),
        (temporary.join("../escaped"), evidence.clone()),
        (data.clone(), data.clone()),
        (temporary.clone(), evidence.clone()),
        (data.clone(), temporary.clone()),
        (evidence.join("data"), evidence.clone()),
        (data.clone(), data.join("intermediates/./evidence")),
    ] {
        assert!(
            ref_run(&json!({ "operation": "public-directories", "data": d, "evidence": e, "temporary": temporary })).is_err()
        );
    }
    #[cfg(windows)]
    {
        let upper = PathBuf::from(data.to_string_lossy().to_uppercase());
        assert!(
            ref_run(&json!({ "operation": "public-directories", "data": data, "evidence": upper, "temporary": temporary })).is_err()
        );
        assert!(
            ref_run(&json!({ "operation": "public-directories", "data": data, "evidence": upper.join("evidence"), "temporary": temporary })).is_err()
        );
    }
    let file = temporary.join("file");
    fs::write(&file, "non-directory fixture").map_err(|e| e.to_string())?;
    assert!(
        ref_run(&json!({ "operation": "public-directories", "data": file.join("data"), "evidence": evidence, "temporary": temporary })).is_err()
    );

    #[cfg(windows)]
    {
        let redirect = temporary.join("redirect");
        if let Err(error) = std::os::windows::fs::symlink_dir(&outside, &redirect) {
            if error.raw_os_error() != Some(1314) {
                return Err(error.to_string());
            }
            let status = std::process::Command::new("cmd.exe")
                .args(["/d", "/c", "mklink", "/J"])
                .arg(&redirect)
                .arg(&outside)
                .output()
                .map_err(|e| e.to_string())?;
            if !status.status.success() {
                return Err(format!(
                    "mklink /J failed: {}",
                    String::from_utf8_lossy(&status.stderr)
                ));
            }
        }
        assert!(
            ref_run(&json!({ "operation": "public-directories", "data": redirect.join("data"), "evidence": evidence, "temporary": temporary })).is_err()
        );
        assert!(
            ref_run(&json!({ "operation": "public-directories", "data": data, "evidence": redirect.join("evidence"), "temporary": temporary })).is_err()
        );
        assert!(
            ref_run(&json!({ "operation": "public-directories", "data": redirect.join("data"), "evidence": redirect.join("evidence"), "temporary": redirect })).is_err()
        );
        fs::remove_dir(&redirect).map_err(|e| e.to_string())?;
        assert!(!outside.join("data").exists() && !outside.join("evidence").exists());
    }

    // public-save-source legacy=true
    let repo = scratch.path().join("source");
    let ev = scratch.path().join("evidence");
    fs::create_dir(&ev).map_err(|e| e.to_string())?;
    for relative in REPLAY_SOURCE_FILES {
        let target = repo.join(relative);
        fs::create_dir_all(target.parent().ok_or("parent")?).map_err(|e| e.to_string())?;
        fs::write(&target, format!("{relative}\r\n")).map_err(|e| e.to_string())?;
    }
    let rev = "a".repeat(40);
    let binding = ref_run(&json!({
        "operation": "public-save-source",
        "repository": repo,
        "evidence": ev,
        "revision": rev,
        "legacy": true,
    }))?;
    let manifest_rel = binding["replaySourceManifestFile"]
        .as_str()
        .ok_or("manifest file")?;
    let manifest = ref_run(&json!({
        "operation": "read-json",
        "path": ev.join(manifest_rel),
        "maximum": 1_048_576,
    }))?;
    let files = manifest["files"].as_array().ok_or("manifest files")?;
    assert_eq!(files.len(), REPLAY_SOURCE_FILES.len());
    for item in files {
        let rel = item["path"].as_str().ok_or("item path")?;
        let bytes = item["bytes"].as_u64().ok_or("item bytes")?;
        let sha = item["sha256"].as_str().ok_or("item sha")?;
        let raw_item = ref_run(&json!({
            "operation": "read-bytes",
            "path": ev.join(format!("replay-source/{rel}")),
            "maximum": bytes,
            "exact": bytes,
            "sha256": sha,
        }))?;
        let decoded = const_hex::decode(raw_item["rawHex"].as_str().ok_or("rawHex")?)
            .map_err(|e| e.to_string())?;
        assert_eq!(sha256_bytes(&decoded)?, sha256_file(&repo.join(rel))?);
    }
    assert!(
        ref_run(&json!({
            "operation": "public-save-source",
            "repository": repo,
            "evidence": ev,
            "revision": rev,
            "legacy": true,
        }))
        .is_err()
    );
    Ok(())
}

// =========================================================================
// Public-audit replay tests (ported from test_audit_public_reference.ps1)
// =========================================================================

struct PublicReplayFixture {
    _scratch: Scratch,
    source: PathBuf,
    evidence: PathBuf,
    adapter: PathBuf,
    direction: PathBuf,
    report: Value,
}

impl PublicReplayFixture {
    fn new(name: &str) -> Result<Self> {
        let scratch = Scratch::new(&format!("public-replay-{name}"))?;
        let source = scratch.path().join("source");
        let evidence = scratch.path().join("evidence");
        fs::create_dir(&evidence).map_err(|e| e.to_string())?;

        let mut direction = vec![0_u8; 20_480];
        direction[..4].copy_from_slice(&1.0_f32.to_le_bytes());
        let direction_path = scratch.path().join("direction");
        fs::write(&direction_path, &direction).map_err(|e| e.to_string())?;

        let mut negative = vec![0_u8; 20_480];
        for i in 0..5120 {
            negative[i * 4 + 3] = 0x80;
        }
        negative[..4].copy_from_slice(&(-1.0_f32).to_le_bytes());

        let mut factor_keys: Vec<(String, Vec<u8>)> = vec![
            ("token_embd.weight.lora_a".into(), vec![0_u8; 248_320 * 4]),
            ("token_embd.weight.lora_b".into(), negative.clone()),
        ];
        for block in 0..64 {
            let family = if (block + 1) % 4 == 0 {
                "attn_output"
            } else {
                "ssm_out"
            };
            for (site, len) in [
                (format!("blk.{block}.ffn_down.weight"), 17_408_usize),
                (format!("blk.{block}.{family}.weight"), 6144),
            ] {
                factor_keys.push((format!("{site}.lora_a"), vec![0_u8; len * 4]));
                factor_keys.push((format!("{site}.lora_b"), negative.clone()));
            }
        }

        let adapter_path = scratch.path().join("adapter");
        let mut gguf = Vec::new();
        let write_str = |buf: &mut Vec<u8>, text: &str| -> Result<()> {
            buf.extend_from_slice(
                &u64::try_from(text.len())
                    .map_err(|e| e.to_string())?
                    .to_le_bytes(),
            );
            buf.extend_from_slice(text.as_bytes());
            Ok(())
        };
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3_u32.to_le_bytes());
        gguf.extend_from_slice(&258_u64.to_le_bytes());
        gguf.extend_from_slice(&4_u64.to_le_bytes());
        for (k, v) in [
            ("general.architecture", "qwen35"),
            ("general.type", "adapter"),
            ("adapter.type", "lora"),
        ] {
            write_str(&mut gguf, k)?;
            gguf.extend_from_slice(&8_u32.to_le_bytes());
            write_str(&mut gguf, v)?;
        }
        write_str(&mut gguf, "adapter.lora_alpha")?;
        gguf.extend_from_slice(&6_u32.to_le_bytes());
        gguf.extend_from_slice(&1.0_f32.to_le_bytes());
        let mut offset = 0_u64;
        for (key, payload) in &factor_keys {
            write_str(&mut gguf, key)?;
            gguf.extend_from_slice(&2_u32.to_le_bytes());
            let payload_len = u64::try_from(payload.len()).map_err(|e| e.to_string())?;
            let count = payload_len / 4;
            let (d0, d1) = if key.ends_with(".lora_b") {
                (1_u64, 5120_u64)
            } else if key.starts_with("token_embd.") {
                (1, 248_320)
            } else {
                (count, 1)
            };
            gguf.extend_from_slice(&d0.to_le_bytes());
            gguf.extend_from_slice(&d1.to_le_bytes());
            gguf.extend_from_slice(&0_u32.to_le_bytes());
            gguf.extend_from_slice(&offset.to_le_bytes());
            offset += payload_len;
        }
        while !gguf.len().is_multiple_of(32) {
            gguf.push(0);
        }
        for (_, payload) in &factor_keys {
            gguf.extend_from_slice(payload);
        }
        fs::write(&adapter_path, &gguf).map_err(|e| e.to_string())?;

        let config = b"{\"synthetic\":true}";
        fs::write(evidence.join("config.json"), config).map_err(|e| e.to_string())?;

        let blocks = reference_blocks();
        let mut header_map = Map::new();
        let mut cursor = 0_u64;
        for &block in &blocks {
            for suffix in ["weight", "scales", "biases", "signs"] {
                let (shape, dtype, elem_size): (Vec<u64>, &str, u64) = match suffix {
                    "weight" => (vec![5120, 384], "U32", 4),
                    "signs" => (vec![6144], "F32", 4),
                    _ => (vec![5120, 48], "F16", 2),
                };
                let count: u64 = shape.iter().product();
                let length = count * elem_size;
                header_map.insert(
                    format!("language_model.model.layers.{block}.linear_attn.out_proj.{suffix}"),
                    json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [cursor, cursor + length],
                    }),
                );
                cursor += length;
            }
        }
        let header_raw =
            serde_json::to_vec(&Value::Object(header_map)).map_err(|e| e.to_string())?;
        fs::write(evidence.join("model-header.json"), &header_raw).map_err(|e| e.to_string())?;

        let pins = json!({
            "schemaVersion": 2,
            "arithmeticId": ARITHMETIC_ID,
            "absoluteTolerance": 0.00001,
            "relativeTolerance": 0.00001,
            "normalization": "scalar-f64-sum-sqrt-rounded-f32",
            "reduction": "scalar-sequential-f32-no-fma",
            "model": { "filename": "model.safetensors", "bytes": u64::try_from(header_raw.len()).map_err(|e| e.to_string())? + 8 + cursor, "sha256": "1".repeat(64), "url": "https://example.invalid/model" },
            "config": { "filename": "config.json", "bytes": config.len(), "sha256": sha256_bytes(config)?, "url": "https://example.invalid/config" },
            "adapter": { "filename": "adapter.gguf", "bytes": gguf.len(), "sha256": sha256_file(&adapter_path)?, "url": "https://example.invalid/adapter" },
            "direction": { "filename": "direction.bin", "bytes": 20_480, "sha256": sha256_bytes(&direction)?, "url": "https://example.invalid/direction" },
        });

        for relative in REPLAY_SOURCE_FILES {
            let target = source.join(relative);
            fs::create_dir_all(target.parent().ok_or("parent")?).map_err(|e| e.to_string())?;
            let value = match *relative {
                "tools/native-reference/public-authoring-pins.json" => pins.clone(),
                "config/swift-lora.lock.json" => json!({ "adapter": pins["adapter"] }),
                "config/swift-lora.direction.json" => json!({ "direction": pins["direction"] }),
                _ => json!({ "syntheticSource": relative }),
            };
            ref_run(&json!({ "operation": "write-json", "path": target, "value": value }))?;
        }

        let mut report = json!({
            "schemaVersion": 2,
            "kind": "independent-public-pack-A-reference",
            "status": "complete-public-reference-match",
            "stage": "complete",
            "arithmeticId": ARITHMETIC_ID,
            "referencePinsSha256": sha256_file(&source.join("tools/native-reference/public-authoring-pins.json"))?,
            "inputPins": pins,
            "repository": "symbiogenesis/SnapdragonBonsaiRunner",
            "workflowPath": ".github/workflows/ptq1-public-authoring-reference.yml",
            "sourceRevision": "a".repeat(40),
            "runId": "123",
            "runAttempt": "1",
            "runnerEnvironment": "github-hosted",
            "ownerDeviceTrials": 0,
            "modelInferenceCommands": 0,
            "directionF32NormBeforeNormalization": 1.0,
            "normalizedDirectionSha256": sha256_bytes(&direction)?,
            "all129BComparisonsPassed": true,
            "all48PublicAComparisonPassed": true,
            "sites": [],
            "modelHeaderFile": "model-header.json",
            "modelHeaderBytes": header_raw.len(),
            "modelHeaderSha256": sha256_bytes(&header_raw)?,
            "modelTensorCount": 48 * 4,
            "authorOriginalProvenanceQualified": false,
            "nativeWriterBasisQualified": false,
            "logitsOrStateQualified": false,
            "defaultMayChange": false,
            "fullCheckpointWritten": false,
        });

        let descriptors = ref_run(&json!({
            "operation": "audit-descriptors",
            "evidence": evidence,
            "report": report,
            "pins": pins,
        }))?;

        let neg_sha = sha256_bytes(&negative)?;
        let b_results: Vec<Value> = factor_keys
            .iter()
            .filter(|(k, _)| k.ends_with(".lora_b"))
            .map(|(k, _)| {
                json!({
                    "tensor": k,
                    "sha256": neg_sha,
                    "comparedElements": 5120,
                    "mismatchedElements": 0,
                    "maximumAbsoluteDifference": 0.0,
                })
            })
            .collect();
        ref_run(&json!({
            "operation": "write-json",
            "path": evidence.join("direction-comparison.json"),
            "value": { "sites": b_results },
        }))?;

        let zero_vec = vec![0_u8; 24_576];
        let zero_sha = sha256_bytes(&zero_vec)?;
        let mut sites = Vec::new();
        for &block in &blocks {
            let name = format!("ssm-{block:02}.f32le");
            fs::write(evidence.join(&name), &zero_vec).map_err(|e| e.to_string())?;
            let prefix = format!("language_model.model.layers.{block}.linear_attn.out_proj");
            let mut wanted = Map::new();
            let mut hashes = Map::new();
            for suffix in ["weight", "scales", "biases", "signs"] {
                let key = format!("{prefix}.{suffix}");
                wanted.insert(suffix.into(), descriptors[&key].clone());
                hashes.insert(suffix.into(), json!("b".repeat(64)));
            }
            sites.push(json!({
                "block": block,
                "publicTensorPrefix": prefix,
                "candidateF16MatrixSha256": "c".repeat(64),
                "authoringAFile": name,
                "authoringASha256": zero_sha,
                "authoringABytes": 24_576,
                "shippedASha256": zero_sha,
                "inputTensorDescriptors": Value::Object(wanted),
                "inputTensorSha256": Value::Object(hashes),
                "comparedElements": 6144,
                "mismatchedElements": 0,
                "maximumAbsoluteDifference": 0.0,
            }));
        }
        report["sites"] = Value::Array(sites);

        ref_run(&json!({
            "operation": "write-json",
            "path": evidence.join("toolchain.json"),
            "value": {
                "powershell": "7.6.0",
                "rust": "rustc synthetic fixture",
                "threads": 1,
                "reduction": pins["reduction"],
                "normalization": pins["normalization"],
                "numericExecutableSha256": "d".repeat(64),
                "referenceScriptSha256": sha256_file(&source.join("tools/native-reference/public_pack_reference.ps1"))?,
                "formatScriptSha256": sha256_file(&source.join("tools/native-reference/public_pack_formats.ps1"))?,
                "numericSourceSha256": sha256_file(&source.join("tools/native-reference/reference_numerics.rs"))?,
            },
        }))?;

        Ok(Self {
            _scratch: scratch,
            source,
            evidence,
            adapter: adapter_path,
            direction: direction_path,
            report,
        })
    }

    fn replay(&self, mutate: impl FnOnce(&mut Value) -> Result<()>, run_id: &str) -> Result<Value> {
        let mut report = self.report.clone();
        mutate(&mut report)?;
        ref_run(
            &json!({ "operation": "write-json", "path": self.evidence.join("report.json"), "value": report }),
        )?;
        ref_run(
            &json!({ "operation": "write-json", "path": self.evidence.join("attempt.json"), "value": report }),
        )?;
        ref_run(&self.replay_request(run_id))
    }

    fn replay_request(&self, run_id: &str) -> Value {
        json!({
            "operation": "public-replay",
            "evidenceDirectory": self.evidence,
            "adapter": self.adapter,
            "direction": self.direction,
            "expectedSourceRevision": "a".repeat(40),
            "expectedRunId": run_id,
            "expectedRunAttempt": "1",
            "repository": self.source,
        })
    }

    fn save_sealed_source(&self) -> Result<Value> {
        ref_run(&json!({
            "operation": "public-save-source",
            "repository": self.source,
            "evidence": self.evidence,
            "revision": "a".repeat(40),
            "legacy": true,
        }))
    }
}

#[test]
fn public_audit_replay_complete_losing_and_metric_mutation_controls() -> Result<()> {
    let f = PublicReplayFixture::new("replay-a")?;
    let res = f.replay(|_| Ok(()), "123")?;
    assert_eq!(res["sites"].as_array().map(Vec::len), Some(48));
    assert_eq!(
        res["reportSha256"],
        sha256_file(&f.evidence.join("report.json"))?
    );
    assert_eq!(
        res["toolchainSha256"],
        sha256_file(&f.evidence.join("toolchain.json"))?
    );
    assert_eq!(res["all48PublicAComparisonPassed"], true);
    assert_eq!(res["retainedReplaySourceVerified"], false);
    assert_eq!(res["producerAuthenticated"], false);
    assert_eq!(res["defaultMayChange"], false);

    let mut pinned = f.replay_request("123");
    pinned["expectedReportSha256"] = res["reportSha256"].clone();
    pinned["expectedToolchainSha256"] = res["toolchainSha256"].clone();
    let pinned_replay = ref_run(&pinned)?;
    assert_eq!(pinned_replay["reportPinVerified"], true);
    assert_eq!(pinned_replay["toolchainPinVerified"], true);
    assert_eq!(pinned_replay["producerAuthenticated"], false);
    let mut misspelled_pin = f.replay_request("123");
    misspelled_pin["expectedReportSHA256"] = res["reportSha256"].clone();
    assert!(matches!(
        ref_run(&misspelled_pin),
        Err(error) if error == "Invalid public replay request fields."
    ));
    for (file, diagnostic) in [
        ("report.json", "Retained report differs"),
        ("toolchain.json", "Retained toolchain differs"),
    ] {
        let path = f.evidence.join(file);
        let original = fs::read(&path).map_err(|e| e.to_string())?;
        let mut changed = original.clone();
        changed.push(b' ');
        fs::write(&path, changed).map_err(|e| e.to_string())?;
        assert!(matches!(ref_run(&pinned), Err(error) if error.contains(diagnostic)));
        fs::write(&path, original).map_err(|e| e.to_string())?;
    }

    // Valid losing result preserved without relabelling
    let ssm0 = f.evidence.join("ssm-00.f32le");
    let orig = fs::read(&ssm0).map_err(|e| e.to_string())?;
    let mut losing = orig.clone();
    losing[..4].copy_from_slice(&1.0_f32.to_le_bytes());
    let losing_sha = sha256_bytes(&losing)?;
    fs::write(&ssm0, &losing).map_err(|e| e.to_string())?;
    let losing_res = f.replay(
        |r| {
            r["status"] = json!("rejected-public-A-comparison");
            r["all48PublicAComparisonPassed"] = json!(false);
            r["sites"][0]["authoringASha256"] = json!(losing_sha);
            r["sites"][0]["mismatchedElements"] = json!(1);
            r["sites"][0]["maximumAbsoluteDifference"] = json!(1.0);
            Ok(())
        },
        "123",
    )?;
    assert_eq!(losing_res["all48PublicAComparisonPassed"], false);
    assert_eq!(losing_res["status"], "retained-result-verified");
    assert_eq!(
        losing_res["reportSha256"],
        sha256_file(&f.evidence.join("report.json"))?
    );
    assert!(f.replay(|_| Ok(()), "123").is_err());
    fs::write(&ssm0, &orig).map_err(|e| e.to_string())?;

    // Fabricated metrics / missing / duplicate / reordered / path / descriptor / promotion
    for mode in [
        "metric",
        "missing",
        "duplicate",
        "reordered",
        "path",
        "descriptor",
        "promotion",
    ] {
        assert!(
            f.replay(
                |r| {
                    match mode {
                        "metric" => r["sites"][0]["mismatchedElements"] = json!(1),
                        "missing" => {
                            let arr = r["sites"].as_array().ok_or("sites")?[..47].to_vec();
                            r["sites"] = Value::Array(arr);
                        }
                        "duplicate" => r["sites"][1] = r["sites"][0].clone(),
                        "reordered" => r["sites"].as_array_mut().ok_or("sites")?.reverse(),
                        "path" => r["sites"][0]["authoringAFile"] = json!("../ssm-00.f32le"),
                        "descriptor" => {
                            r["sites"][0]["inputTensorDescriptors"]["weight"]["absoluteByteBegin"] =
                                json!(0)
                        }
                        _ => r["defaultMayChange"] = json!(true),
                    }
                    Ok(())
                },
                "123",
            )
            .is_err(),
            "{mode}"
        );
    }

    // Wrong run_id or substituted source file rejects
    assert!(f.replay(|_| Ok(()), "124").is_err());
    let formats_ps1 = f
        .source
        .join("tools/native-reference/public_pack_formats.ps1");
    let orig_fmt = fs::read(&formats_ps1).map_err(|e| e.to_string())?;
    fs::write(&formats_ps1, b"substituted").map_err(|e| e.to_string())?;
    assert!(f.replay(|_| Ok(()), "123").is_err());
    fs::write(&formats_ps1, &orig_fmt).map_err(|e| e.to_string())?;

    // Missing or extra vector files reject
    let orig_ssm0 = fs::read(&ssm0).map_err(|e| e.to_string())?;
    fs::remove_file(&ssm0).map_err(|e| e.to_string())?;
    assert!(f.replay(|_| Ok(()), "123").is_err());
    fs::write(&ssm0, orig_ssm0).map_err(|e| e.to_string())?;
    fs::write(f.evidence.join("ssm-03.f32le"), vec![0_u8; 24_576]).map_err(|e| e.to_string())?;
    assert!(f.replay(|_| Ok(()), "123").is_err());
    Ok(())
}

#[test]
fn public_audit_sealed_source_replay_and_tamper_controls() -> Result<()> {
    // The cases only mutate their own evidence or checkout inputs. Restore each
    // mutation before the next case so every replay verifies the same sealed fixture.
    let f = PublicReplayFixture::new("sealed")?;
    let binding = f.save_sealed_source()?;
    let bundle = f.evidence.join("replay-source");

    // 1. Sealed source succeeds even when checkout bytes differ
    {
        let checkout = f
            .source
            .join("tools/native-reference/public_pack_formats.ps1");
        let original = fs::read(&checkout).map_err(|e| e.to_string())?;
        fs::write(&checkout, b"changed reviewer checkout").map_err(|e| e.to_string())?;
        let res = f.replay(
            |r| {
                for (k, v) in binding.as_object().ok_or("binding")? {
                    r[k] = v.clone();
                }
                Ok(())
            },
            "123",
        )?;
        assert_eq!(res["retainedReplaySourceVerified"], true);
        assert_eq!(res["producerAuthenticated"], false);
        fs::write(&checkout, original).map_err(|e| e.to_string())?;
    }

    // 2. Sealed source losing result preserves verdict
    {
        let vector = f.evidence.join("ssm-00.f32le");
        let original = fs::read(&vector).map_err(|e| e.to_string())?;
        let mut losing = original.clone();
        losing[..4].copy_from_slice(&1.0_f32.to_le_bytes());
        let losing_sha = sha256_bytes(&losing)?;
        fs::write(&vector, &losing).map_err(|e| e.to_string())?;
        let res = f.replay(
            |r| {
                for (k, v) in binding.as_object().ok_or("binding")? {
                    r[k] = v.clone();
                }
                r["status"] = json!("rejected-public-A-comparison");
                r["all48PublicAComparisonPassed"] = json!(false);
                r["sites"][0]["authoringASha256"] = json!(losing_sha);
                r["sites"][0]["mismatchedElements"] = json!(1);
                r["sites"][0]["maximumAbsoluteDifference"] = json!(1.0);
                Ok(())
            },
            "123",
        )?;
        assert_eq!(res["retainedReplaySourceVerified"], true);
        assert_eq!(res["all48PublicAComparisonPassed"], false);
        fs::write(&vector, original).map_err(|e| e.to_string())?;
    }

    // 3. Sealed source rejects missing/extra/changed/wrong-type/unbound entries
    {
        let target = bundle.join("tools/native-reference/public_pack_reference.ps1");
        let orig = fs::read(&target).map_err(|e| e.to_string())?;
        for mode in [
            "missing",
            "extra-root",
            "extra-nested",
            "changed",
            "wrong-type",
            "unbound",
        ] {
            let mut extra: Option<PathBuf> = None;
            match mode {
                "missing" => fs::remove_file(&target).map_err(|e| e.to_string())?,
                "extra-root" => {
                    let p = bundle.join("unexpected.txt");
                    fs::write(&p, b"extra").map_err(|e| e.to_string())?;
                    extra = Some(p);
                }
                "extra-nested" => {
                    let p = bundle.join("tools/native-reference/unexpected.ps1");
                    fs::write(&p, b"extra").map_err(|e| e.to_string())?;
                    extra = Some(p);
                }
                "changed" => fs::write(&target, b"changed producer").map_err(|e| e.to_string())?,
                "wrong-type" => {
                    fs::remove_file(&target).map_err(|e| e.to_string())?;
                    fs::create_dir(&target).map_err(|e| e.to_string())?;
                }
                _ => {}
            }
            let attempt = if mode == "unbound" {
                f.replay(|_| Ok(()), "123")
            } else {
                f.replay(
                    |r| {
                        for (k, v) in binding.as_object().ok_or("binding")? {
                            r[k] = v.clone();
                        }
                        Ok(())
                    },
                    "123",
                )
            };
            assert!(attempt.is_err(), "{mode}");
            if let Some(p) = extra {
                fs::remove_file(p).map_err(|e| e.to_string())?;
            }
            if target.is_dir() {
                fs::remove_dir(&target).map_err(|e| e.to_string())?;
            }
            fs::write(&target, &orig).map_err(|e| e.to_string())?;
        }
    }

    // 4. Sealed source rejects manifest tampering and approved-lock substitution
    {
        let manifest_path = bundle.join("source-manifest.json");
        let orig_manifest = fs::read(&manifest_path).map_err(|e| e.to_string())?;
        for mode in [
            "digest",
            "revision",
            "duplicate",
            "path",
            "outside",
            "approved-lock",
        ] {
            let mut manifest: Value =
                serde_json::from_slice(&orig_manifest).map_err(|e| e.to_string())?;
            let mut restores: Vec<(PathBuf, Vec<u8>)> = Vec::new();
            match mode {
                "revision" => manifest["sourceRevision"] = json!("b".repeat(40)),
                "duplicate" => manifest["files"][1] = manifest["files"][0].clone(),
                "path" => manifest["files"][0]["path"] = json!("../swift-lora.lock.json"),
                "approved-lock" => {
                    let pin_rel = "tools/native-reference/public-authoring-pins.json";
                    let pin_path = bundle.join(pin_rel);
                    let orig_pin = fs::read(&pin_path).map_err(|e| e.to_string())?;
                    let mut pins: Value =
                        serde_json::from_slice(&orig_pin).map_err(|e| e.to_string())?;
                    pins["adapter"]["url"] = json!("https://example.invalid/substitution");
                    for rel in [pin_rel, "config/swift-lora.lock.json"] {
                        let t = bundle.join(rel);
                        restores.push((t.clone(), fs::read(&t).map_err(|e| e.to_string())?));
                        let v = if rel == pin_rel {
                            pins.clone()
                        } else {
                            json!({ "adapter": pins["adapter"] })
                        };
                        ref_run(&json!({ "operation": "write-json", "path": t, "value": v }))?;
                        let bytes = fs::metadata(&t).map_err(|e| e.to_string())?.len();
                        let sha = sha256_file(&t)?;
                        for item in manifest["files"].as_array_mut().ok_or("files")? {
                            if item["path"] == rel {
                                item["bytes"] = json!(bytes);
                                item["sha256"] = json!(sha);
                            }
                        }
                    }
                }
                _ => {}
            }
            ref_run(
                &json!({ "operation": "write-json", "path": manifest_path, "value": manifest }),
            )?;
            let manifest_sha = sha256_file(&manifest_path)?;
            assert!(
                f.replay(
                    |r| {
                        r["replaySourceManifestFile"] = if mode == "outside" {
                            json!("../source-manifest.json")
                        } else {
                            binding["replaySourceManifestFile"].clone()
                        };
                        r["replaySourceManifestSha256"] = if mode == "digest" {
                            json!("0".repeat(64))
                        } else {
                            json!(manifest_sha)
                        };
                        Ok(())
                    },
                    "123",
                )
                .is_err(),
                "{mode}"
            );
            fs::write(&manifest_path, &orig_manifest).map_err(|e| e.to_string())?;
            for (t, bytes) in restores {
                fs::write(t, bytes).map_err(|e| e.to_string())?;
            }
        }
    }

    // 5. Sealed source rejects recipe substitution despite consistent report/manifest
    {
        let pin_rel = "tools/native-reference/public-authoring-pins.json";
        let pin_path = bundle.join(pin_rel);
        let manifest_path = bundle.join("source-manifest.json");
        let config_path = f.evidence.join("config.json");
        let orig_pin = fs::read(&pin_path).map_err(|e| e.to_string())?;
        let orig_manifest = fs::read(&manifest_path).map_err(|e| e.to_string())?;
        let orig_config = fs::read(&config_path).map_err(|e| e.to_string())?;
        for mode in ["model", "config"] {
            let mut pins: Value = serde_json::from_slice(&orig_pin).map_err(|e| e.to_string())?;
            let mut manifest: Value =
                serde_json::from_slice(&orig_manifest).map_err(|e| e.to_string())?;
            if mode == "model" {
                pins["model"]["sha256"] = json!("0".repeat(64));
            } else {
                let raw = b"{\"substituted\":true}";
                pins["config"]["bytes"] = json!(raw.len());
                pins["config"]["sha256"] = json!(sha256_bytes(raw)?);
                fs::write(&config_path, raw).map_err(|e| e.to_string())?;
            }
            ref_run(&json!({ "operation": "write-json", "path": pin_path, "value": pins }))?;
            let pin_bytes = fs::metadata(&pin_path).map_err(|e| e.to_string())?.len();
            let pin_sha = sha256_file(&pin_path)?;
            for item in manifest["files"].as_array_mut().ok_or("files")? {
                if item["path"] == pin_rel {
                    item["bytes"] = json!(pin_bytes);
                    item["sha256"] = json!(pin_sha);
                }
            }
            ref_run(
                &json!({ "operation": "write-json", "path": manifest_path, "value": manifest }),
            )?;
            let manifest_sha = sha256_file(&manifest_path)?;
            assert!(
                f.replay(
                    |r| {
                        r["replaySourceManifestFile"] = binding["replaySourceManifestFile"].clone();
                        r["replaySourceManifestSha256"] = json!(manifest_sha);
                        r["inputPins"] = pins.clone();
                        r["referencePinsSha256"] = json!(pin_sha);
                        Ok(())
                    },
                    "123",
                )
                .is_err(),
                "{mode}"
            );
            fs::write(&pin_path, &orig_pin).map_err(|e| e.to_string())?;
            fs::write(&manifest_path, &orig_manifest).map_err(|e| e.to_string())?;
            fs::write(&config_path, &orig_config).map_err(|e| e.to_string())?;
        }
    }

    // 6. Duplicate/nonfinite JSON and truncated/misaligned audit-adapter reject
    let scratch = Scratch::new("public-audit-bad-adapter")?;
    let bad_gguf_a = scratch.path().join("empty.gguf");
    fs::write(&bad_gguf_a, []).map_err(|e| e.to_string())?;
    let bad_gguf_b = scratch.path().join("trunc.gguf");
    fs::write(
        &bad_gguf_b,
        [
            b"GGUF".as_slice(),
            &3_u32.to_le_bytes(),
            &258_u64.to_le_bytes(),
            &0_u64.to_le_bytes(),
        ]
        .concat(),
    )
    .map_err(|e| e.to_string())?;
    for path in [bad_gguf_a, bad_gguf_b] {
        assert!(ref_run(&json!({ "operation": "audit-adapter", "path": path })).is_err());
    }

    // 7. Native-reference self-check via bonsai-tools + bonsai-reference-numerics
    let self_check_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args([
            "native-reference",
            "--json",
            "{\"operation\":\"self-check\"}",
        ])
        .env(
            "BONSAI_REFERENCE_NUMERIC_TOOL",
            env!("CARGO_BIN_EXE_bonsai-reference-numerics"),
        )
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        self_check_out.status.success(),
        "native-reference self-check failed: {}",
        String::from_utf8_lossy(&self_check_out.stderr)
    );
    Ok(())
}
