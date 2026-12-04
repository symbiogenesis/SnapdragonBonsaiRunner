//! Fixed Windows ARM64 loader, Rust archive, unwind, and resource fixture.

#[cfg(not(all(windows, target_arch = "aarch64")))]
compile_error!("The linker fixture must target native Windows ARM64.");

use std::{
    cell::Cell,
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr::{null_mut, without_provenance},
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn FindResourceW(module: *mut c_void, name: *const u16, kind: *const u16) -> *mut c_void;
    fn SizeofResource(module: *mut c_void, resource: *mut c_void) -> u32;
    fn LoadResource(module: *mut c_void, resource: *mut c_void) -> *mut c_void;
    fn LockResource(data: *mut c_void) -> *const u8;
}

fn verify_resource() {
    const EXPECTED: &[u8] = &[1, 0, 3, 2, 10, 1];
    // SAFETY: null selects this executable. Windows accepts resource and type
    // IDs in the low word of the pointer without dereferencing those values.
    let resource =
        unsafe { FindResourceW(null_mut(), without_provenance(101), without_provenance(10)) };
    assert!(!resource.is_null());
    // SAFETY: resource is a live handle from FindResourceW for this module.
    assert_eq!(unsafe { SizeofResource(null_mut(), resource) }, 6);
    // SAFETY: resource is a live handle from FindResourceW for this module.
    let data = unsafe { LoadResource(null_mut(), resource) };
    assert!(!data.is_null());
    // SAFETY: data is a live resource handle from LoadResource.
    let bytes = unsafe { LockResource(data) };
    assert!(!bytes.is_null());
    // SAFETY: SizeofResource verified the length. A locked resource in this
    // executable is read-only and remains live through its process lifetime.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(bytes, EXPECTED.len()) },
        EXPECTED
    );
}

fn main() {
    verify_resource();
    let marks = Cell::new(0);
    let panic = catch_unwind(AssertUnwindSafe(|| bald_smoke_support::unwind(&marks)))
        .expect_err("unwind must reach the caller");
    assert_eq!(marks.get(), 1);
    assert_eq!(
        panic.downcast_ref::<&str>(),
        Some(&"Bald compatibility fixture")
    );
    println!("ARM64 fixture loaded its exact resource and unwound through its Rust archive");
}
