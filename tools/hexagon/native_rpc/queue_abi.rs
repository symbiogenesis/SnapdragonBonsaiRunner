//! Windows ARM64 public FastRPC queue declarations shared by the runtime and its ABI control.

use std::ffi::c_void;
use std::mem::offset_of;

pub(super) type Queue = *mut c_void;
pub(super) type Callback = Option<unsafe extern "C" fn(Queue, i32, *mut c_void)>;
pub(super) type QueueCreate =
    unsafe extern "C" fn(i32, u32, u32, u32, Callback, Callback, *mut c_void, *mut Queue) -> i32;
pub(super) type QueueExport = unsafe extern "C" fn(Queue, *mut u64) -> i32;
pub(super) type QueueClose = unsafe extern "C" fn(Queue) -> i32;
pub(super) type QueueWrite =
    unsafe extern "C" fn(Queue, u32, u32, *mut QueueBuffer, u32, *const u8, u32) -> i32;
pub(super) type QueueWriteNoBlock =
    unsafe extern "C" fn(Queue, u32, u32, *mut QueueBuffer, u32, *const u8) -> i32;
pub(super) type QueueRead = unsafe extern "C" fn(
    Queue,
    *mut u32,
    u32,
    *mut u32,
    *mut QueueBuffer,
    u32,
    *mut u32,
    *mut u8,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct QueueBuffer {
    pub(super) fd: u32,
    pub(super) size: u32,
    pub(super) offset: u32,
    pub(super) flags: u32,
    pub(super) pointer: *mut c_void,
}

const _: () = assert!(size_of::<Queue>() == 8);
const _: () = assert!(align_of::<Queue>() == 8);
const _: () = assert!(size_of::<QueueBuffer>() == 24);
const _: () = assert!(align_of::<QueueBuffer>() == 8);
const _: () = assert!(offset_of!(QueueBuffer, fd) == 0);
const _: () = assert!(offset_of!(QueueBuffer, size) == 4);
const _: () = assert!(offset_of!(QueueBuffer, offset) == 8);
const _: () = assert!(offset_of!(QueueBuffer, flags) == 12);
const _: () = assert!(offset_of!(QueueBuffer, pointer) == 16);
