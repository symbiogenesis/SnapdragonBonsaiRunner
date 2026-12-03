//! OS instruction observations, independent of topology and runtime dispatch.

use std::io;

use crate::{Arm64Isa, Arm64ScalableIsa};

// winnt.h feature IDs absent from the pinned bindings. Query flags independently.
const PF_ARM_SVE_INSTRUCTIONS_AVAILABLE: u32 = 46;
const PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE: u32 = 47;
const PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE: u32 = 57;
const PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE: u32 = 66;
const PF_ARM_SME_INSTRUCTIONS_AVAILABLE: u32 = 70;
const PF_ARM_SME2_INSTRUCTIONS_AVAILABLE: u32 = 71;

fn observe(mut present: impl FnMut(u32) -> bool) -> Arm64Isa {
    use windows_sys::Win32::System::Threading::{
        PF_ARM_NEON_INSTRUCTIONS_AVAILABLE, PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE,
    };

    Arm64Isa {
        advsimd: present(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE),
        dotprod: present(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE),
        i8mm: present(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE),
    }
}

fn observe_scalable(mut present: impl FnMut(u32) -> bool) -> Arm64ScalableIsa {
    Arm64ScalableIsa {
        sve: present(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE),
        sve2: present(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE),
        sve_i8mm: present(PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE),
        sme: present(PF_ARM_SME_INSTRUCTIONS_AVAILABLE),
        sme2: present(PF_ARM_SME2_INSTRUCTIONS_AVAILABLE),
    }
}

#[cfg(target_arch = "aarch64")]
fn is_feature_present(feature: u32) -> bool {
    use windows_sys::Win32::System::Threading::IsProcessorFeaturePresent;

    // SAFETY: The API takes a documented numeric feature ID, has no
    // pointer/handle arguments and retains nothing. It reports OS
    // availability without executing any optional instruction.
    unsafe { IsProcessorFeaturePresent(feature) != 0 }
}

#[cfg(not(target_arch = "aarch64"))]
fn unsupported_arch() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "native ARM64 ISA observations require an ARM64 process",
    )
}

#[cfg_attr(
    target_arch = "aarch64",
    expect(
        clippy::unnecessary_wraps,
        reason = "Other Windows process architectures must return Unsupported rather than native ARM64 ISA evidence."
    )
)]
pub(crate) fn query() -> io::Result<Arm64Isa> {
    #[cfg(target_arch = "aarch64")]
    {
        Ok(observe(is_feature_present))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        Err(unsupported_arch())
    }
}

#[cfg_attr(
    target_arch = "aarch64",
    expect(
        clippy::unnecessary_wraps,
        reason = "Other Windows process architectures must return Unsupported rather than native ARM64 ISA evidence."
    )
)]
pub(crate) fn query_scalable() -> io::Result<Arm64ScalableIsa> {
    #[cfg(target_arch = "aarch64")]
    {
        Ok(observe_scalable(is_feature_present))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        Err(unsupported_arch())
    }
}

#[cfg(test)]
mod tests {
    use super::{observe, observe_scalable};

    #[test]
    fn native_isa_queries_each_vector_and_matrix_feature_independently() {
        let mut queried = Vec::new();
        let mut present = |feature| {
            queried.push(feature);
            matches!(feature, 46 | 66 | 70)
        };
        let observed = observe(&mut present);
        let scalable = observe_scalable(&mut present);
        assert_eq!(queried, [19, 43, 66, 46, 47, 57, 70, 71]);
        assert!(!observed.advsimd);
        assert!(!observed.dotprod);
        assert!(observed.i8mm);
        assert!(scalable.sve);
        assert!(!scalable.sve2);
        assert!(!scalable.sve_i8mm);
        assert!(scalable.sme);
        assert!(!scalable.sme2);

        let other = observe_scalable(|feature| matches!(feature, 47 | 57 | 71));
        assert!(!other.sve);
        assert!(other.sve2);
        assert!(other.sve_i8mm);
        assert!(!other.sme);
        assert!(other.sme2);
    }
}
