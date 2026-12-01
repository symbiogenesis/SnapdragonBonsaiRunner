//! Source routing for an immutable candidate and its reviewed workflow base.

use std::ffi::OsString;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::{Result, impact};

use super::planning;

const USAGE: &str =
    "Usage: bonsai-ci candidate-plan --root PATH --policy-root PATH --base SHA --candidate SHA";

fn require_checkout(root: &Path, revision: &str) -> Result<()> {
    let head = planning::git(root, &["rev-parse", "--verify", "HEAD^{commit}"])?;
    if std::str::from_utf8(&head)
        .map_err(|error| error.to_string())?
        .trim_end()
        != revision
    {
        return Err("Candidate or policy checkout is not its exact reviewed SHA.".into());
    }
    Ok(())
}

fn markdown_changed(plan: &impact::Plan, present: impl Fn(&str) -> bool) -> bool {
    plan.full
        || plan.paths.iter().any(|path| {
            !present(path)
                || matches!(
                    Path::new(path).file_name().and_then(|name| name.to_str()),
                    Some(".rumdl.toml" | ".gitignore" | ".markdownlintignore")
                )
                || path.as_str() == ".github/workflows/source-checks.yml"
                || Path::new(path).extension().is_some_and(|extension| {
                    extension.eq_ignore_ascii_case("md")
                        || extension.eq_ignore_ascii_case("markdown")
                })
        })
}

pub(super) fn plan(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let root = cursor.expect_path("--root")?;
    let policy = cursor.expect_path("--policy-root")?;
    let base = cursor.expect_hex("--base", 40)?;
    let candidate = cursor.expect_hex("--candidate", 40)?;
    cursor.finish()?;
    if base == candidate {
        return Err("Candidate must advance the reviewed main commit.".into());
    }
    require_checkout(root, candidate)?;
    require_checkout(policy, base)?;
    planning::git(root, &["merge-base", "--is-ancestor", base, candidate])
        .map_err(|_| "Candidate does not descend from the reviewed main commit.")?;

    let inputs = planning::candidate_inputs(root, candidate);
    let config: Value = serde_json::from_slice(
        &fs::read(policy.join(".github/ci/impact.json")).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let selected = impact::select(root, &inputs.paths, inputs.full, &config, inputs.reason)?;
    let group = |name: &str| -> Result<bool> {
        selected
            .groups
            .get(name)
            .copied()
            .ok_or_else(|| format!("Reviewed impact policy lacks {name}."))
    };
    let portable = group("candidate_portable")?;
    let hexagon = group("candidate_hexagon")?;
    let markdown = markdown_changed(&selected, |path| root.join(path).exists());
    let rustdoc = !selected.packages.is_empty();
    let packages = serde_json::to_string(&selected.packages).map_err(|error| error.to_string())?;
    let channel = impact::workspace::pinned_toolchain_channel(root)?;
    super::append_environment_file(
        "GITHUB_OUTPUT",
        &format!(
            "portable={portable}\nhexagon={hexagon}\nmarkdown={markdown}\nrustdoc={rustdoc}\npackages={packages}\nlinux={channel}-aarch64-unknown-linux-gnu\nwindows={channel}-aarch64-pc-windows-msvc\n"
        ),
    )?;
    Ok(format!(
        "Selected candidate {candidate} against reviewed main {base}: {}.",
        selected.reason
    ))
}

#[cfg(test)]
mod tests {
    use super::{impact, markdown_changed};

    #[test]
    fn markdown_screen_covers_complete_tree_on_text_or_policy_changes() {
        let mut plan = impact::Plan {
            packages: Vec::new(),
            groups: Default::default(),
            full: false,
            paths: Vec::new(),
            reason: String::new(),
        };
        for path in ["README.md", "docs/example.MARKDOWN", ".rumdl.toml"] {
            plan.paths = vec![path.into()];
            assert!(markdown_changed(&plan, |_| true), "{path}");
        }
        plan.paths = vec!["src/broker/src/lib.rs".into()];
        assert!(!markdown_changed(&plan, |_| true));
        assert!(markdown_changed(&plan, |_| false));
        plan.full = true;
        assert!(markdown_changed(&plan, |_| true));
    }
}
