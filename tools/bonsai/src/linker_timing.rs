//! Source-bound device capture for a fixed ABBA linker replay.

#[cfg(windows)]
mod windows;

/// Start the original owner CI allowance or run its exact reviewed replay.
///
/// # Errors
/// Rejects foreign CI context, workloads or hosts and malformed stage requests.
pub fn run(request: serde_json::Value) -> crate::Result<serde_json::Value> {
    #[cfg(windows)]
    {
        windows::run(request)
    }
    #[cfg(not(windows))]
    {
        let _ = request;
        Err("Linker timing requires native Windows ARM64 device CI.".into())
    }
}
