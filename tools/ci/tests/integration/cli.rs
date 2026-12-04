//! End-to-end command checks with real Git and external output files.
#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn rust_lane_policy_preserves_complete_and_affected_selection() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let select = |lane, scope, affected: Option<&str>| -> std::io::Result<_> {
        let mut command = Command::new(env!("CARGO_BIN_EXE_bonsai-ci"));
        command
            .args(["rust-select", "--lane-scope", scope, "--root"])
            .arg(&root)
            .env("RUST_LANE", lane)
            .env_remove("GITHUB_OUTPUT")
            .env_remove("GITHUB_ENV")
            .env_remove("LANE_PACKAGES")
            .env_remove("AFFECTED_PACKAGES");
        if let Some(affected) = affected {
            command.env("AFFECTED_PACKAGES", affected);
        }
        command.output()
    };
    let cases: [(&str, &[&str]); 6] = [
        (
            "core",
            &[
                "bonsai-broker",
                "bonsai-markdown",
                "bonsai-markdown-wire",
                "bonsai-speech-service",
            ],
        ),
        ("ui", &["bonsai-chat"]),
        ("asr", &["bonsai-speech-asr"]),
        ("tts", &["bonsai-speech-tts"]),
        ("tools", &["bonsai-tools"]),
        (
            "maintenance",
            &[
                "bonsai-artifacts",
                "bonsai-audio",
                "bonsai-ci",
                "bonsai-cpu-policy",
                "bonsai-windows-credentials",
                "bonsai-windows-process",
            ],
        ),
    ];
    for (lane, packages) in cases {
        for (scope, affected) in [
            ("complete", None),
            ("release", None),
            ("affected", Some("[]")),
        ] {
            let output = select(lane, scope, affected)?;
            assert!(
                output.status.success(),
                "{lane}/{scope}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let actual: Vec<String> = serde_json::from_slice(&output.stdout)?;
            let mut expected = packages.to_vec();
            match (lane, scope) {
                ("maintenance", "release") => {
                    expected.push("bonsai-tools");
                    expected.sort_unstable();
                }
                (_, "affected") => expected.clear(),
                _ => {}
            }
            assert_eq!(actual, expected, "{lane}/{scope}");
        }
    }
    let affected = r#"["bonsai-chat","bonsai-markdown"]"#;
    let output = select("core", "affected", Some(affected))?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Vec<String>>(&output.stdout)?,
        ["bonsai-markdown"]
    );
    assert!(!select("core", "affected", None)?.status.success());
    assert!(!select("unknown", "complete", None)?.status.success());
    Ok(())
}

#[test]
fn empty_repository_diff_writes_unselected_actions_outputs() -> Result<(), Box<dyn Error>> {
    let temporary_root = fs::canonicalize(std::env::temp_dir())?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch = temporary_root.join(format!("Bonsai-CiCommand-{}-{nonce}", std::process::id()));
    fs::create_dir(&scratch)?;
    let root = std::env::var_os("CARGO_MANIFEST_DIR")
        .filter(|path| !path.is_empty())
        .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")), PathBuf::from)
        .join("../..");
    let output_path = scratch.join("output.txt");
    let summary_path = scratch.join("summary.txt");
    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-ci"))
        .args(["impact", "--before", "HEAD", "--after", "HEAD", "--root"])
        .arg(root)
        .env("GITHUB_EVENT_NAME", "push")
        .env("GITHUB_OUTPUT", &output_path)
        .env("GITHUB_STEP_SUMMARY", &summary_path)
        .current_dir(&scratch)
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(plan["full"], false, "{plan}");
    assert_eq!(plan["packages"], serde_json::json!([]));
    assert_eq!(plan["reason"], "changes since successful validation");
    assert!(fs::read_to_string(output_path)?.contains("packages=[]\n"));
    assert!(fs::read_to_string(summary_path)?.contains("Affected crates: none\n"));
    // Only remove the uniquely owned child verified beneath system temp.
    if scratch.parent() != Some(temporary_root.as_path()) {
        return Err("Unexpected command-test scratch ownership.".into());
    }
    fs::remove_dir_all(scratch)?;
    Ok(())
}
