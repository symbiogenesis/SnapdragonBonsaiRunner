//! Bounded Authenticode signer and live-module observations for device supervisors.

mod catalog;

use std::fs::File;
use std::io;
use std::os::windows::ffi::{OsStrExt as _, OsStringExt as _};
use std::os::windows::io::AsRawHandle as _;
use std::path::{Path, PathBuf};
use std::ptr;

use windows_sys::Win32::Foundation::{ERROR_BAD_LENGTH, ERROR_NO_MORE_FILES};
use windows_sys::Win32::Security::Cryptography::{
    CERT_NAME_ATTR_TYPE, CERT_SHA1_HASH_PROP_ID, CertGetCertificateContextProperty,
    CertGetNameStringW, szOID_COMMON_NAME,
};
use windows_sys::Win32::Security::WinTrust::{
    WINTRUST_ACTION_GENERIC_VERIFY_V2, WINTRUST_DATA, WINTRUST_DATA_0, WINTRUST_FILE_INFO,
    WTD_CACHE_ONLY_URL_RETRIEVAL, WTD_CHOICE_FILE, WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT,
    WTD_REVOKE_NONE, WTD_STATEACTION_CLOSE, WTD_STATEACTION_VERIFY, WTD_UI_NONE,
    WTHelperGetProvCertFromChain, WTHelperGetProvSignerFromChain, WTHelperProvDataFromStateData,
    WinVerifyTrust,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE,
    TH32CS_SNAPMODULE32,
};

pub(crate) fn verify(file: &File, path: &Path) -> io::Result<crate::AuthenticodeSigner> {
    let mut wide: Vec<_> = path.as_os_str().encode_wide().collect();
    if !path.is_absolute() || wide.contains(&0) {
        return Err(super::invalid(
            "Signature verification requires an absolute path.",
        ));
    }
    wide.push(0);
    // Installed catalog membership takes precedence, matching Windows' signature
    // observation boundary for driver files that have no embedded signature.
    catalog::verify(file, &wide).or_else(|_| embedded(file, &wide))
}

pub(super) fn verify_wintrust(
    choice: u32,
    subject: WINTRUST_DATA_0,
    rejected_message: &'static str,
    close_message: &'static str,
) -> io::Result<crate::AuthenticodeSigner> {
    let mut data = WINTRUST_DATA {
        cbStruct: super::win_size::<WINTRUST_DATA>(),
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: choice,
        Anonymous: subject,
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT,
        ..WINTRUST_DATA::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: Caller keeps the selected subject and backing buffers live through
    // synchronous verification and matching provider-state closure.
    let status =
        unsafe { WinVerifyTrust(ptr::null_mut(), &raw mut action, (&raw mut data).cast()) };
    let result = if status == 0 {
        signer(&data)
    } else {
        Err(super::invalid(rejected_message))
    };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: Matching provider state and backing buffers remain live.
    // Closure is mandatory even after a rejected verification.
    let closed =
        unsafe { WinVerifyTrust(ptr::null_mut(), &raw mut action, (&raw mut data).cast()) };
    if closed != 0 {
        return Err(super::invalid(close_message));
    }
    result
}

fn embedded(file: &File, wide: &[u16]) -> io::Result<crate::AuthenticodeSigner> {
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: super::win_size::<WINTRUST_FILE_INFO>(),
        pcwszFilePath: wide.as_ptr(),
        hFile: file.as_raw_handle(),
        pgKnownSubject: ptr::null_mut(),
    };
    verify_wintrust(
        WTD_CHOICE_FILE,
        WINTRUST_DATA_0 {
            pFile: &raw mut info,
        },
        "Authenticode trust verification failed.",
        "Authenticode provider state did not close.",
    )
}

fn signer(data: &WINTRUST_DATA) -> io::Result<crate::AuthenticodeSigner> {
    // SAFETY: data owns a successful, unclosed WinVerifyTrust provider state.
    let provider = unsafe { WTHelperProvDataFromStateData(data.hWVTStateData) };
    if provider.is_null() {
        return Err(super::invalid("Trust provider omitted signer state."));
    }
    // SAFETY: The live provider owns its primary signer chain; no counter-signer is selected.
    let signer = unsafe { WTHelperGetProvSignerFromChain(provider, 0, 0, 0) };
    if signer.is_null() {
        return Err(super::invalid("Trust provider omitted the primary signer."));
    }
    // SAFETY: The live primary signer owns its leaf certificate at chain index zero.
    let certificate = unsafe { WTHelperGetProvCertFromChain(signer, 0) };
    if certificate.is_null() {
        return Err(super::invalid(
            "Trust provider omitted the signer certificate.",
        ));
    }
    // SAFETY: The returned certificate record remains owned by the unclosed provider.
    let context = unsafe { (*certificate).pCert };
    if context.is_null() {
        return Err(super::invalid("Signer certificate context is missing."));
    }
    let mut common_name = [0_u16; 1024];
    // SAFETY: context is live, the OID is a static terminated ANSI string and the
    // UTF-16 destination is writable for its explicit bounded element count.
    let length = unsafe {
        CertGetNameStringW(
            context,
            CERT_NAME_ATTR_TYPE,
            0,
            szOID_COMMON_NAME.cast(),
            common_name.as_mut_ptr(),
            1024,
        )
    };
    if !(2..=1024).contains(&length) {
        return Err(super::invalid("Signer common name exceeds its bound."));
    }
    let end =
        usize::try_from(length - 1).map_err(|_| super::invalid("Signer name length overflow."))?;
    if common_name[end] != 0 {
        return Err(super::invalid("Signer name was not terminated."));
    }
    let common_name = String::from_utf16(&common_name[..end])
        .map_err(|_| super::invalid("Signer name is not valid UTF-16."))?;
    if common_name.chars().any(char::is_control) {
        return Err(super::invalid(
            "Signer common name contains control characters.",
        ));
    }
    let mut digest = [0_u8; 20];
    let mut size = 20_u32;
    // SAFETY: context remains live; digest and size are writable for SHA-1's
    // fixed certificate-thumbprint property. This does not select a file hash.
    super::check_win32_bool(unsafe {
        CertGetCertificateContextProperty(
            context,
            CERT_SHA1_HASH_PROP_ID,
            digest.as_mut_ptr().cast(),
            &raw mut size,
        )
    })?;
    if size != 20 {
        return Err(super::invalid("Signer thumbprint length changed."));
    }
    let thumbprint = const_hex::encode(digest);
    Ok(crate::AuthenticodeSigner {
        common_name,
        thumbprint,
    })
}

fn retry_bad_length<T>(
    mut acquire: impl FnMut() -> io::Result<T>,
    mut sleep: impl FnMut(std::time::Duration),
) -> io::Result<T> {
    const MAX_ATTEMPTS: usize = 16;
    let bad_length = i32::try_from(ERROR_BAD_LENGTH).ok();
    for attempt in 0..MAX_ATTEMPTS {
        match acquire() {
            Ok(value) => return Ok(value),
            Err(error) if error.raw_os_error() == bad_length && attempt + 1 < MAX_ATTEMPTS => {
                let delay_ms = u64::try_from((attempt + 1).min(5)).unwrap_or(5);
                sleep(std::time::Duration::from_millis(delay_ms));
            }
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::other("Module snapshot retry loop exhausted."))
}

pub(crate) fn modules(id: u32, basename: &str) -> io::Result<Vec<PathBuf>> {
    if id == 0
        || basename.is_empty()
        || basename.len() > 260
        || basename.contains(['/', '\\', '\0'])
    {
        return Err(super::invalid("Invalid process module selection."));
    }
    let snapshot = retry_bad_length(
        || {
            // SAFETY: This creates a read-only snapshot for a numeric process identifier.
            super::owned(unsafe {
                CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, id)
            })
        },
        std::thread::sleep,
    )?;
    let mut entry = MODULEENTRY32W {
        dwSize: super::win_size::<MODULEENTRY32W>(),
        ..MODULEENTRY32W::default()
    };
    let mut paths = Vec::new();
    // SAFETY: The owned snapshot and correctly sized writable record remain live.
    let mut found = unsafe { Module32FirstW(snapshot.as_raw_handle(), &raw mut entry) };
    let mut count = 0;
    while found != 0 {
        count += 1;
        if count > 2048 {
            return Err(super::invalid(
                "Process module inventory exceeds its bound.",
            ));
        }
        let module_units = super::utf16_z(&entry.szModule, "Unterminated module name.")?;
        let matches_basename = if basename.is_ascii() {
            super::utf16_eq_ignore_ascii_case(module_units, basename)
        } else {
            String::from_utf16_lossy(module_units).eq_ignore_ascii_case(basename)
        };
        if matches_basename {
            let path_units = super::utf16_z(&entry.szExePath, "Unterminated module path.")?;
            paths.push(std::ffi::OsString::from_wide(path_units).into());
        }
        // SAFETY: The same snapshot and initialized writable record remain live.
        found = unsafe { Module32NextW(snapshot.as_raw_handle(), &raw mut entry) };
    }
    let error = io::Error::last_os_error();
    if error.raw_os_error() != i32::try_from(ERROR_NO_MORE_FILES).ok() {
        return Err(error);
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_bad_length_recovers_exhausts_at_16_and_stops_on_other_errors() {
        let bad = i32::try_from(ERROR_BAD_LENGTH).unwrap_or(24);
        let mut attempts = 0_usize;
        let mut sleeps = Vec::new();
        let ok = retry_bad_length(
            || {
                attempts += 1;
                if attempts < 4 {
                    Err(io::Error::from_raw_os_error(bad))
                } else {
                    Ok(42_usize)
                }
            },
            |d| sleeps.push(d),
        );
        assert_eq!(ok.ok(), Some(42));
        assert_eq!(attempts, 4);
        assert_eq!(sleeps.len(), 3);

        let mut exh_attempts = 0_usize;
        let mut exh_sleeps = Vec::new();
        let exh = retry_bad_length::<()>(
            || {
                exh_attempts += 1;
                Err(io::Error::from_raw_os_error(bad))
            },
            |d| exh_sleeps.push(d),
        );
        assert_eq!(exh.err().and_then(|e| e.raw_os_error()), Some(bad));
        assert_eq!(exh_attempts, 16);
        assert_eq!(exh_sleeps.len(), 15);

        let mut perm_attempts = 0_usize;
        let perm = retry_bad_length::<()>(
            || {
                perm_attempts += 1;
                Err(io::Error::from_raw_os_error(5))
            },
            |_| {},
        );
        assert_eq!(perm.err().and_then(|e| e.raw_os_error()), Some(5));
        assert_eq!(perm_attempts, 1);
    }
}
