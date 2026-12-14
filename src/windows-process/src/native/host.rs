//! Bounded immutable observations used to partition host-native build caches.

use std::io;

fn decode_registry_text(buffer: &[u16], bytes: u32) -> io::Result<String> {
    let units = usize::try_from(bytes / 2)
        .map_err(|_| io::Error::other("registry string length is not representable"))?;
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid CPU registry identity");
    if !bytes.is_multiple_of(2) || units < 2 || units > buffer.len() {
        return Err(invalid());
    }
    let text = &buffer[..units - 1];
    if buffer[units - 1] != 0 || text.contains(&0) {
        return Err(invalid());
    }
    let text = String::from_utf16(text).map_err(|_| invalid())?;
    if text.trim().is_empty()
        || text.trim().eq_ignore_ascii_case("unknown")
        || text.chars().any(char::is_control)
    {
        return Err(invalid());
    }
    Ok(text)
}

fn registry_text(subkey: &str, value: &str) -> io::Result<String> {
    use windows_sys::Win32::System::Registry::{
        HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RRF_SUBKEY_WOW6464KEY, RRF_ZEROONFAILURE, RegGetValueW,
    };

    let subkey = super::wide(subkey);
    let value = super::wide(value);
    let mut buffer = [0_u16; 512];
    let mut bytes = 1024_u32;
    // SAFETY: The fixed subkey and caller-owned value names are NUL-terminated.
    // The initialized aligned buffer has the advertised 1024-byte capacity and
    // remains live throughout the call. RegGetValueW retains no pointers/handles.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            subkey.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ | RRF_SUBKEY_WOW6464KEY | RRF_ZEROONFAILURE,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &raw mut bytes,
        )
    };
    if status != 0 {
        return Err(io::Error::from_raw_os_error(status.cast_signed()));
    }
    decode_registry_text(&buffer, bytes)
}

pub(crate) fn computer_identity() -> io::Result<crate::ComputerIdentity> {
    const BIOS: &str = "HARDWARE\\DESCRIPTION\\System\\BIOS";
    Ok(crate::ComputerIdentity {
        manufacturer: registry_text(BIOS, "SystemManufacturer")?,
        model: registry_text(BIOS, "SystemProductName")?,
    })
}

fn non_empty_firmware_identity(
    identity: crate::FirmwareIdentity,
) -> io::Result<crate::FirmwareIdentity> {
    if identity.bios_vendor.is_none()
        && identity.bios_version.is_none()
        && identity.bios_release_date.is_none()
        && identity.system_version.is_none()
        && identity.baseboard_product.is_none()
    {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "BIOS firmware identity is unavailable",
        ));
    }
    Ok(identity)
}

pub(crate) fn firmware_identity() -> io::Result<crate::FirmwareIdentity> {
    const BIOS: &str = "HARDWARE\\DESCRIPTION\\System\\BIOS";
    non_empty_firmware_identity(crate::FirmwareIdentity {
        bios_vendor: registry_text(BIOS, "BIOSVendor").ok(),
        bios_version: registry_text(BIOS, "BIOSVersion").ok(),
        bios_release_date: registry_text(BIOS, "BIOSReleaseDate").ok(),
        system_version: registry_text(BIOS, "SystemVersion").ok(),
        baseboard_product: registry_text(BIOS, "BaseBoardProduct").ok(),
    })
}

fn registry_key_exists(subkey: &str) -> bool {
    use windows_sys::Win32::System::Registry::{
        HKEY_LOCAL_MACHINE, KEY_READ, KEY_WOW64_64KEY, RegOpenKeyExW,
    };

    let subkey = super::wide(subkey);
    let mut handle = std::ptr::null_mut();
    // SAFETY: `subkey` is NUL-terminated and live; `handle` is writable local storage.
    // RegOpenKeyExW retains no caller pointers and transfers key ownership only on status 0.
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            subkey.as_ptr(),
            0,
            KEY_READ | KEY_WOW64_64KEY,
            &raw mut handle,
        )
    };
    if status == 0 {
        if !handle.is_null() {
            let _guard = super::RegistryKey(handle);
        }
        true
    } else {
        false
    }
}

pub(crate) fn reboot_pending() -> bool {
    [
        "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Component Based Servicing\\RebootPending",
        "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\WindowsUpdate\\Auto Update\\RebootRequired",
    ]
    .into_iter()
    .any(registry_key_exists)
}

pub(crate) fn query() -> io::Result<crate::NativeBuildHost> {
    #[cfg(target_arch = "aarch64")]
    {
        use windows_sys::Wdk::System::SystemServices::RtlGetVersion;
        use windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW;
        use windows_sys::Win32::System::Threading::IsProcessorFeaturePresent;

        let mut version = OSVERSIONINFOW {
            dwOSVersionInfoSize: super::win_size::<OSVERSIONINFOW>(),
            ..OSVERSIONINFOW::default()
        };
        // SAFETY: The version structure is initialized with its exact native size,
        // writable for the duration of the call, and not retained by RtlGetVersion.
        let status = unsafe { RtlGetVersion(&raw mut version) };
        if status < 0 || version.dwMajorVersion == 0 || version.dwBuildNumber == 0 {
            return Err(io::Error::other(
                "running Windows kernel identity is unavailable",
            ));
        }
        // Probe all currently relevant Windows feature IDs rather than only the
        // three packed-kernel flags: GGML's native compile also checks SVE/SME,
        // and clang's native CPU selection can include FP16 and other features.
        let processor_features = (0..256)
            .filter(|feature| {
                // SAFETY: The API accepts a numeric feature ID, has no pointer
                // arguments, retains nothing and returns false for unknown IDs.
                unsafe { IsProcessorFeaturePresent(*feature) != 0 }
            })
            .collect();
        Ok(crate::NativeBuildHost {
            processor_name: registry_text(
                "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                "ProcessorNameString",
            )?,
            processor_identifier: registry_text(
                "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                "Identifier",
            )?,
            vendor_identifier: registry_text(
                "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                "VendorIdentifier",
            )?,
            windows_version: [
                version.dwMajorVersion,
                version.dwMinorVersion,
                version.dwBuildNumber,
            ],
            processor_features,
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "native build-host observations require an ARM64 process",
    ))
}

#[cfg(test)]
mod tests {
    use super::decode_registry_text;

    #[test]
    fn cpu_registry_identity_rejects_malformed_or_missing_strings() -> std::io::Result<()> {
        assert_eq!(decode_registry_text(&[88, 50, 0], 6)?, "X2");
        for (buffer, bytes) in [
            (vec![0], 2),
            (vec![32, 0], 4),
            (vec![88, 0], 3),
            (vec![88], 4),
            (vec![88, 50], 4),
            (vec![88, 0, 0], 6),
            (vec![88, 10, 0], 6),
            (vec![0xd800, 0], 4),
        ] {
            assert!(decode_registry_text(&buffer, bytes).is_err());
        }
        assert!(decode_registry_text(&[85, 110, 107, 110, 111, 119, 110, 0], 16).is_err());
        Ok(())
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn native_build_host_observation_has_concrete_stable_facts() -> std::io::Result<()> {
        let host = super::query()?;
        assert_ne!(host.processor_name, "");
        assert_ne!(host.processor_identifier, "");
        assert_ne!(host.vendor_identifier, "");
        assert!(host.windows_version[0] >= 10);
        assert!(host.windows_version[2] > 0);
        assert!(
            host.processor_features
                .array_windows()
                .all(|[first, second]| first < second)
        );
        assert_eq!(host, super::query()?);
        Ok(())
    }

    #[test]
    fn registry_key_existence_observes_known_and_missing_hklm_keys() {
        assert!(super::registry_key_exists(
            "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion"
        ));
        assert!(!super::registry_key_exists(
            "SOFTWARE\\SnapdragonBonsaiRunner\\NonexistentRebootProbeKey"
        ));
        let _pending = super::reboot_pending();
    }

    #[test]
    fn firmware_identity_requires_at_least_one_observed_bios_field() -> std::io::Result<()> {
        let empty = crate::FirmwareIdentity {
            bios_vendor: None,
            bios_version: None,
            bios_release_date: None,
            system_version: None,
            baseboard_product: None,
        };
        let err = super::non_empty_firmware_identity(empty)
            .err()
            .ok_or_else(|| std::io::Error::other("all-missing firmware identity must fail"))?;
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);

        let partial = crate::FirmwareIdentity {
            bios_vendor: Some("Qualcomm".into()),
            bios_version: None,
            bios_release_date: None,
            system_version: None,
            baseboard_product: Some("X2-Reference".into()),
        };
        assert_eq!(
            super::non_empty_firmware_identity(partial.clone())?,
            partial
        );
        Ok(())
    }
}
