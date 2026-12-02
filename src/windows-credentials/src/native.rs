//! Audited native boundary: owned handles/LocalFree allocations, bounded token
//! and descriptor buffers, atomic ACL creation, and CSPRNG.

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{
    GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE, LocalFree,
};
use windows_sys::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, GetSecurityInfo,
    SDDL_REVISION_1, SE_FILE_OBJECT,
};
use windows_sys::Win32::Security::Cryptography::{
    BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
};
use windows_sys::Win32::Security::{
    ACE_HEADER, ACL, ACL_SIZE_INFORMATION, AclSizeInformation, DACL_SECURITY_INFORMATION, EqualSid,
    GetAce, GetAclInformation, GetSecurityDescriptorControl, GetSecurityDescriptorDacl,
    GetSecurityDescriptorOwner, GetTokenInformation, IsWellKnownSid, OWNER_SECURITY_INFORMATION,
    PSECURITY_DESCRIPTOR, SE_DACL_PROTECTED, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER,
    TokenIsAppContainer, TokenUser, WinLocalSystemSid,
};
use windows_sys::Win32::Storage::FileSystem::{
    CREATE_NEW, CreateDirectoryW, CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_REPARSE_POINT,
    FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ, GetDriveTypeW,
    MoveFileExW, READ_CONTROL,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
use windows_sys::Win32::System::WindowsProgramming::{DRIVE_FIXED, DRIVE_RAMDISK, DRIVE_REMOVABLE};

pub(super) const REPARSE_ATTRIBUTE: u32 = FILE_ATTRIBUTE_REPARSE_POINT;

struct Allocation(NonNull<c_void>);

impl Allocation {
    fn from_raw(pointer: *mut c_void) -> io::Result<Self> {
        NonNull::new(pointer)
            .map(Self)
            .ok_or_else(io::Error::last_os_error)
    }

    const fn pointer(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: this wrapper uniquely owns the live LocalAlloc-compatible
        // allocation returned by the security conversion/query APIs.
        unsafe { LocalFree(self.pointer()) };
    }
}

pub(super) struct Security(Allocation);

impl Security {
    pub(super) fn new(directory: bool) -> io::Result<Self> {
        let (owner, is_system) = current_sid()?;
        let inheritance = if directory { "OICI" } else { "" };
        let system = if is_system {
            String::new()
        } else {
            format!("(A;{inheritance};FA;;;SY)")
        };
        let sddl = format!("O:{owner}D:P(A;{inheritance};FA;;;{owner}){system}");
        let wide: Vec<_> = sddl.encode_utf16().chain([0]).collect();
        let mut descriptor = ptr::null_mut();
        // SAFETY: wide is NUL-terminated and lives for the call; descriptor is an
        // output slot. The returned LocalAlloc allocation is owned immediately.
        if unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide.as_ptr(),
                SDDL_REVISION_1,
                &raw mut descriptor,
                ptr::null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(Allocation::from_raw(descriptor)?))
    }

    const fn attributes(&self) -> SECURITY_ATTRIBUTES {
        SECURITY_ATTRIBUTES {
            nLength: win_size::<SECURITY_ATTRIBUTES>(),
            lpSecurityDescriptor: self.0.pointer(),
            bInheritHandle: 0,
        }
    }

    pub(super) fn verify(&self, file: &File) -> io::Result<()> {
        let mut descriptor = ptr::null_mut();
        // SAFETY: file owns a live readable security handle; all optional outputs
        // are null and descriptor receives a separately allocated descriptor.
        let result = unsafe {
            GetSecurityInfo(
                file.as_raw_handle(),
                SE_FILE_OBJECT,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut descriptor,
            )
        };
        if result != 0 {
            return Err(io::Error::from_raw_os_error(
                i32::try_from(result).unwrap_or(i32::MAX),
            ));
        }
        let actual = Allocation::from_raw(descriptor)?;
        verify_descriptors(&self.0, &actual)
    }
}

fn current_token() -> io::Result<OwnedHandle> {
    let mut raw_token = ptr::null_mut();
    // SAFETY: This API has no preconditions and returns a borrowed pseudo handle.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: the pseudo process handle is valid; raw_token is an output slot.
    if unsafe { OpenProcessToken(process, TOKEN_QUERY, &raw mut raw_token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: OpenProcessToken succeeded and transfers ownership of this handle.
    Ok(unsafe { OwnedHandle::from_raw_handle(raw_token) })
}

pub(super) fn is_app_container() -> io::Result<bool> {
    static APP_CONTAINER: OnceLock<bool> = OnceLock::new();
    if let Some(&cached) = APP_CONTAINER.get() {
        return Ok(cached);
    }
    let token = current_token()?;
    let mut value = 0_u32;
    let mut returned = 0_u32;
    // SAFETY: TokenIsAppContainer returns one DWORD into aligned writable
    // storage. The queried token and both output slots stay live for the call.
    if unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenIsAppContainer,
            (&raw mut value).cast(),
            4,
            &raw mut returned,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if returned != 4 || value > 1 {
        return Err(io::Error::other(
            "Windows returned an invalid container token flag.",
        ));
    }
    let flag = value != 0;
    let _ = APP_CONTAINER.set(flag);
    Ok(flag)
}

fn current_sid() -> io::Result<(String, bool)> {
    let token = current_token()?;
    let mut bytes = 0;
    // SAFETY: the null/zero buffer requests its required length; token is live.
    unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            ptr::null_mut(),
            0,
            &raw mut bytes,
        )
    };
    if bytes == 0 {
        return Err(io::Error::last_os_error());
    }
    let word_count = usize::try_from(bytes)
        .map_err(io::Error::other)?
        .div_ceil(size_of::<usize>());
    let mut buffer = vec![0_usize; word_count];
    let mut returned = 0_u32;
    // SAFETY: usize storage provides TOKEN_USER alignment and at least bytes
    // initialized bytes. The OS writes a token structure whose SID stays in it.
    if unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            buffer.as_mut_ptr().cast(),
            bytes,
            &raw mut returned,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if returned > bytes
        || usize::try_from(returned).map_err(io::Error::other)? < size_of::<TOKEN_USER>()
    {
        return Err(io::Error::other("Windows returned a truncated token user."));
    }
    // SAFETY: successful TokenUser query initialized an aligned TOKEN_USER.
    let user = unsafe { &*buffer.as_ptr().cast::<TOKEN_USER>() };
    if user.User.Sid.is_null() {
        return Err(io::Error::other(
            "Windows returned an empty token user SID.",
        ));
    }
    // SAFETY: user.User.Sid points to a valid SID inside the live TokenUser buffer.
    let is_system = unsafe { IsWellKnownSid(user.User.Sid, WinLocalSystemSid) } != 0;
    let mut sid = ptr::null_mut();
    // SAFETY: the SID pointer refers into the still-live token information buffer.
    if unsafe { ConvertSidToStringSidW(user.User.Sid, &raw mut sid) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let allocation = Allocation::from_raw(sid.cast())?;
    let mut length = 0;
    // SAFETY: ConvertSidToStringSidW returns a NUL-terminated allocation; SID
    // strings are bounded by Windows' finite SID structure (well below 256).
    while length < 256 && unsafe { *sid.wrapping_add(length) } != 0 {
        length += 1;
    }
    if length == 256 {
        return Err(io::Error::other("Windows returned an invalid SID string."));
    }
    // SAFETY: the scanned prefix is inside the live NUL-terminated allocation.
    let result = String::from_utf16(unsafe { std::slice::from_raw_parts(sid, length) })
        .map_err(io::Error::other)?;
    drop(allocation);
    Ok((result, is_system))
}

fn descriptor_parts(descriptor: PSECURITY_DESCRIPTOR) -> io::Result<(*mut c_void, *mut ACL)> {
    let mut owner = ptr::null_mut();
    let mut defaulted = 0;
    let mut present = 0;
    let mut dacl = ptr::null_mut();
    // SAFETY: only valid security descriptors returned by Windows enter this
    // function, and all output pointers reference live local slots.
    if unsafe { GetSecurityDescriptorOwner(descriptor, &raw mut owner, &raw mut defaulted) } == 0
        // SAFETY: same descriptor and valid local output slots as above.
        || unsafe { GetSecurityDescriptorDacl(descriptor, &raw mut present, &raw mut dacl, &raw mut defaulted) } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if owner.is_null() || present == 0 || dacl.is_null() {
        return Err(io::Error::other(
            "Credential security lacks an explicit owner or DACL.",
        ));
    }
    Ok((owner, dacl))
}

fn ace_count(acl: *mut ACL) -> io::Result<u32> {
    let mut information = ACL_SIZE_INFORMATION::default();
    // SAFETY: acl came from a valid descriptor; information is correctly sized.
    if unsafe {
        GetAclInformation(
            acl,
            (&raw mut information).cast(),
            win_size::<ACL_SIZE_INFORMATION>(),
            AclSizeInformation,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(information.AceCount)
}

fn ace_bytes<'a>(_owner: &'a Allocation, acl: *mut ACL, index: u32) -> io::Result<&'a [u8]> {
    if acl.is_null() || !acl.is_aligned() {
        return Err(io::Error::other(
            "Windows returned a malformed credential ACL.",
        ));
    }
    // SAFETY: non-null, aligned ACL header resides in the allocation owned by `_owner`.
    let acl_header = unsafe { &*acl };
    let acl_size = usize::from(acl_header.AclSize);
    if acl_size < size_of::<ACL>() {
        return Err(io::Error::other(
            "Windows returned a truncated credential ACL.",
        ));
    }
    let mut ace = ptr::null_mut();
    // SAFETY: index is bounded by the ACL's returned ACE count; acl stays live
    // for at least `'a` because its owning Allocation is borrowed by `_owner`.
    if unsafe { GetAce(acl, index, &raw mut ace) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let ace_header_ptr = ace.cast::<ACE_HEADER>();
    if ace_header_ptr.is_null() || !ace_header_ptr.is_aligned() {
        return Err(io::Error::other(
            "Windows returned a malformed access entry.",
        ));
    }
    let acl_start = acl.cast::<u8>().addr();
    let Some(acl_end) = acl_start.checked_add(acl_size) else {
        return Err(io::Error::other(
            "Credential ACL byte range overflows address space.",
        ));
    };
    let Some(min_ace_start) = acl_start.checked_add(size_of::<ACL>()) else {
        return Err(io::Error::other(
            "Credential ACL byte range overflows address space.",
        ));
    };
    let ace_start = ace.cast::<u8>().addr();
    if ace_start < min_ace_start
        || ace_start
            .checked_add(size_of::<ACE_HEADER>())
            .is_none_or(|header_end| header_end > acl_end)
    {
        return Err(io::Error::other(
            "Windows returned an out-of-bounds access entry header.",
        ));
    }
    // SAFETY: ace_header_ptr is aligned and verified to lie within [min_ace_start, acl_end).
    let header = unsafe { &*ace_header_ptr };
    let ace_size = usize::from(header.AceSize);
    if ace_size < size_of::<ACE_HEADER>()
        || ace_start
            .checked_add(ace_size)
            .is_none_or(|ace_end| ace_end > acl_end)
    {
        return Err(io::Error::other(
            "Windows returned an out-of-bounds access entry.",
        ));
    }
    // SAFETY: ace is verified to span [ace_start, ace_start + ace_size) within the live ACL.
    Ok(unsafe { std::slice::from_raw_parts(ace.cast::<u8>(), ace_size) })
}

fn verify_descriptors(expected: &Allocation, actual: &Allocation) -> io::Result<()> {
    let mut control = 0;
    let mut revision = 0;
    // SAFETY: actual is a live OS-returned descriptor; output slots are valid.
    if unsafe {
        GetSecurityDescriptorControl(actual.pointer(), &raw mut control, &raw mut revision)
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let (expected_owner, expected_dacl) = descriptor_parts(expected.pointer())?;
    let (actual_owner, actual_dacl) = descriptor_parts(actual.pointer())?;
    // SAFETY: both owner SID pointers come from live valid descriptors.
    if control & SE_DACL_PROTECTED == 0 || unsafe { EqualSid(expected_owner, actual_owner) } == 0 {
        return Err(io::Error::other(
            "Credential owner or protected DACL differs from the requested security.",
        ));
    }
    let count = ace_count(expected_dacl)?;
    if count != ace_count(actual_dacl)? {
        return Err(io::Error::other(
            "Credential DACL contains unexpected access rules.",
        ));
    }
    for index in 0..count {
        if ace_bytes(expected, expected_dacl, index)? != ace_bytes(actual, actual_dacl, index)? {
            return Err(io::Error::other(
                "Credential DACL differs from the requested access rules.",
            ));
        }
    }
    Ok(())
}

fn nul_terminated_utf16_path(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// Move a staged external path to an unused name on the same local volume.
///
/// # Errors
/// Returns an error for an inadmissible path, occupied destination or failed move.
pub fn rename_external_noreplace(source: &Path, destination: &Path) -> io::Result<()> {
    let extended = |path: &Path| -> io::Result<Vec<u16>> {
        super::validate_external_path(path)?;
        let text = path
            .to_str()
            .ok_or_else(|| super::invalid("Invalid local path."))?;
        // Validation admits expanded drive paths only. Verbatim Win32 paths
        // support long filenames and require backslashes even between components.
        let name = format!(r"\\?\{}", text.replace('/', r"\"));
        Ok(nul_terminated_utf16_path(Path::new(&name)))
    };
    let source = extended(source)?;
    let destination = extended(destination)?;
    // SAFETY: both validated, NUL-terminated buffers live through the call.
    // Zero flags prohibit replacement and cross-volume copy emulation.
    if unsafe { MoveFileExW(source.as_ptr(), destination.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn validate_local_drive(root: &Path) -> io::Result<()> {
    let root = nul_terminated_utf16_path(root);
    // SAFETY: root is a live NUL-terminated absolute drive root.
    let drive_type = unsafe { GetDriveTypeW(root.as_ptr()) };
    if matches!(drive_type, DRIVE_REMOVABLE | DRIVE_FIXED | DRIVE_RAMDISK) {
        Ok(())
    } else {
        Err(super::invalid(
            "Credential storage requires a recognized local disk.",
        ))
    }
}

pub(super) fn create_directory(path: &Path, security: &Security) -> io::Result<()> {
    let path = nul_terminated_utf16_path(path);
    let attributes = security.attributes();
    // SAFETY: both the NUL-terminated path and descriptor-backed attributes live
    // through the synchronous call. CreateDirectoryW fails if the name exists.
    if unsafe { CreateDirectoryW(path.as_ptr(), &raw const attributes) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn create_file(path: &Path, security: &Security) -> io::Result<File> {
    let path = nul_terminated_utf16_path(path);
    let attributes = security.attributes();
    // SAFETY: path and security descriptor live for this call; CREATE_NEW never
    // overwrites an object. The handle is not inherited and disallows deletion.
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            GENERIC_READ | GENERIC_WRITE | READ_CONTROL,
            FILE_SHARE_READ,
            &raw const attributes,
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
            ptr::null_mut(),
        )
    };
    file_from_handle(handle)
}

pub(super) fn open_reader(path: &Path, directory: bool) -> io::Result<File> {
    let flags = FILE_FLAG_OPEN_REPARSE_POINT
        | if directory {
            FILE_FLAG_BACKUP_SEMANTICS
        } else {
            FILE_ATTRIBUTE_NORMAL
        };
    let file = OpenOptions::new()
        .read(true)
        .access_mode(GENERIC_READ | READ_CONTROL)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(flags)
        .open(path)?;
    if file.metadata()?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(super::invalid("Credential object became a reparse point."));
    }
    Ok(file)
}

const fn win_size<T>() -> u32 {
    // Fixed Win32 structures here are far smaller than u32::MAX.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::as_conversions,
        reason = "Fixed Win32 structure sizes fit in their u32 byte-count fields."
    )]
    {
        size_of::<T>() as u32
    }
}

fn file_from_handle(handle: *mut c_void) -> io::Result<File> {
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: only successful CreateFileW handles enter here, and ownership is
    // transferred exactly once to File, whose destructor closes it.
    Ok(unsafe { File::from_raw_handle(handle) })
}

pub(super) fn fill_random_bytes(buffer: &mut [u8]) -> io::Result<()> {
    let length = u32::try_from(buffer.len()).map_err(io::Error::other)?;
    // SAFETY: buffer is live writable storage of exactly length bytes. A null
    // algorithm handle is required for the system-preferred CSPRNG flag.
    if unsafe {
        BCryptGenRandom(
            ptr::null_mut(),
            buffer.as_mut_ptr(),
            length,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    } < 0
    {
        return Err(io::Error::other(
            "Windows cryptographic random generation failed.",
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn is_noninheritable(file: &File) -> io::Result<bool> {
    use windows_sys::Win32::Foundation::{GetHandleInformation, HANDLE_FLAG_INHERIT};
    let mut flags = 0;
    // SAFETY: file owns a live handle; flags is a valid output slot.
    if unsafe { GetHandleInformation(file.as_raw_handle(), &raw mut flags) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(flags & HANDLE_FLAG_INHERIT == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ace_bytes_rejects_null_and_truncated_acls() -> io::Result<()> {
        let security = Security::new(false)?;
        assert!(ace_bytes(&security.0, ptr::null_mut(), 0).is_err());
        let mut truncated = ACL {
            AclRevision: 2,
            Sbz1: 0,
            AclSize: 4,
            AceCount: 0,
            Sbz2: 0,
        };
        assert!(ace_bytes(&security.0, &raw mut truncated, 0).is_err());
        Ok(())
    }
}
