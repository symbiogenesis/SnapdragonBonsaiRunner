//! Exact live CI identity for the workspace's GitHub repository.

pub(crate) fn repository() -> Option<&'static str> {
    env!("CARGO_PKG_REPOSITORY").strip_prefix("https://github.com/")
}

pub(crate) fn is_main_arm64(value: impl Fn(&str) -> Option<String>) -> bool {
    repository().is_some_and(|expected| {
        value("GITHUB_REPOSITORY").as_deref() == Some(expected)
            && value("GITHUB_ACTIONS").as_deref() == Some("true")
            && value("GITHUB_REF").as_deref() == Some("refs/heads/main")
            && value("RUNNER_ARCH").as_deref() == Some("ARM64")
    })
}
