//! Default per-user data directory resolution.

use std::path::PathBuf;

pub(crate) const DEFAULT_DIR_NAME: &str = "SnapdragonBonsai";

pub(crate) fn default_data_directory() -> crate::Result<PathBuf> {
    let local_app_data = std::env::var_os("LOCALAPPDATA")
        .filter(|value| !value.is_empty())
        .ok_or("LOCALAPPDATA is required.")?;
    Ok(PathBuf::from(local_app_data).join(DEFAULT_DIR_NAME))
}

pub(crate) fn default_subpath(relative: &str) -> crate::Result<PathBuf> {
    Ok(default_data_directory()?.join(relative))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_subpath_joins_relative_segment_when_localappdata_present() {
        if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|value| !value.is_empty()) {
            let expected = PathBuf::from(local)
                .join(DEFAULT_DIR_NAME)
                .join("updates");
            assert_eq!(default_subpath("updates").ok(), Some(expected));
        }
    }
}
