//! Drives the runtime's actual queue declarations against local Rust callbacks.

use super::queue_abi::{
    Queue, QueueBuffer, QueueClose, QueueCreate, QueueExport, QueueRead, QueueWrite,
    QueueWriteNoBlock,
};
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::{null_mut, without_provenance_mut};

const QUEUE: Queue = without_provenance_mut(0x8123_4567_7654_3210);
const ID: u64 = 0xf102_0304_0506_0708;
const UNWRITTEN: u32 = 0xcccc_cccc;
const MESSAGE: [u8; 8] = [1, 3, 5, 7, 9, 11, 13, 15];
const MESSAGE_BYTES: u32 = 8;
const TIMED_MICROSECONDS: u32 = 100_000;
pub(super) const BUFFER: QueueBuffer = QueueBuffer {
    fd: 0xfedc_ba98,
    size: 0x1020_3040,
    offset: 0x0102_0304,
    flags: 4 | 16 | 128,
    pointer: without_provenance_mut(0x8123_4567_89ab_cdef),
};

#[derive(Clone, Copy, Default)]
struct Calls {
    total: u32,
    unexpected: u32,
    timed: u32,
    nonblocking: u32,
}

thread_local! {
    static CALLS: Cell<Calls> = const { Cell::new(Calls { total: 0, unexpected: 0, timed: 0, nonblocking: 0 }) };
}

fn record(position: u32, valid: bool) -> i32 {
    let mut calls = CALLS.get();
    let success = calls.total == position && valid;
    calls.total += 1;
    calls.unexpected += u32::from(!success);
    calls.timed += u32::from(position == 2);
    calls.nonblocking += u32::from(position == 3);
    CALLS.set(calls);
    if success { 0 } else { -77 }
}

unsafe extern "C" fn create(
    domain: i32,
    flags: u32,
    request_bytes: u32,
    response_bytes: u32,
    packet_callback: Option<unsafe extern "C" fn(*mut c_void, i32, *mut c_void)>,
    error_callback: Option<unsafe extern "C" fn(*mut c_void, i32, *mut c_void)>,
    context: *mut c_void,
    out: *mut Queue,
) -> i32 {
    let result = record(
        0,
        domain == 3
            && flags == 0
            && request_bytes == 4096
            && response_bytes == 4096
            && packet_callback.is_none()
            && error_callback.is_none()
            && context.is_null()
            && !out.is_null(),
    );
    if result == 0 {
        // SAFETY: the only caller supplies its live writable queue slot.
        unsafe { out.write(QUEUE) };
    }
    result
}

unsafe extern "C" fn export(queue: Queue, out: *mut u64) -> i32 {
    let result = record(1, queue == QUEUE && !out.is_null());
    if result == 0 {
        // SAFETY: the only caller supplies its live writable ID slot.
        unsafe { out.write(ID) };
    }
    result
}

unsafe fn valid_write(
    queue: Queue,
    flags: u32,
    count: u32,
    buffers: *mut QueueBuffer,
    bytes: u32,
    message: *const u8,
) -> bool {
    queue == QUEUE
        && flags == 3
        && count == 1
        && bytes == MESSAGE_BYTES
        && !buffers.is_null()
        && !message.is_null()
        // SAFETY: the only caller supplies a live descriptor and eight initialized bytes.
        && unsafe { *buffers == BUFFER && *message.cast::<[u8; 8]>() == MESSAGE }
}

unsafe extern "C" fn timed(
    queue: Queue,
    flags: u32,
    count: u32,
    buffers: *mut QueueBuffer,
    bytes: u32,
    message: *const u8,
    microseconds: u32,
) -> i32 {
    // SAFETY: these are the exact local descriptor and message from `observe`.
    let valid = unsafe { valid_write(queue, flags, count, buffers, bytes, message) };
    record(2, valid && microseconds == TIMED_MICROSECONDS)
}

unsafe extern "C" fn nonblocking(
    queue: Queue,
    flags: u32,
    count: u32,
    buffers: *mut QueueBuffer,
    bytes: u32,
    message: *const u8,
) -> i32 {
    // SAFETY: these are the exact local descriptor and message from `observe`.
    record(3, unsafe {
        valid_write(queue, flags, count, buffers, bytes, message)
    })
}

unsafe extern "C" fn read(
    queue: Queue,
    flags: *mut u32,
    maximum_buffers: u32,
    count: *mut u32,
    buffers: *mut QueueBuffer,
    maximum_bytes: u32,
    bytes: *mut u32,
    message: *mut u8,
) -> i32 {
    let result = record(
        4,
        queue == QUEUE
            && maximum_buffers == 1
            && maximum_bytes == MESSAGE_BYTES
            && !flags.is_null()
            && !count.is_null()
            && !buffers.is_null()
            && !bytes.is_null()
            && !message.is_null()
            // SAFETY: the only caller owns and initializes the scalar slots.
            && unsafe { *flags == UNWRITTEN && *count == UNWRITTEN && *bytes == UNWRITTEN },
    );
    if result == 0 {
        // SAFETY: the only caller supplies disjoint writable scalar, descriptor, and message slots.
        unsafe {
            flags.write(3);
            count.write(1);
            bytes.write(MESSAGE_BYTES);
            buffers.write(BUFFER);
            message.cast::<[u8; 8]>().write(MESSAGE);
        }
    }
    result
}

extern "C" fn close(queue: Queue) -> i32 {
    record(5, queue == QUEUE)
}

pub(super) fn observe() -> String {
    CALLS.set(Calls::default());
    let (create, export, timed, nonblocking, read, close): (
        QueueCreate,
        QueueExport,
        QueueWrite,
        QueueWriteNoBlock,
        QueueRead,
        QueueClose,
    ) = (create, export, timed, nonblocking, read, close);
    let mut queue = null_mut();
    let mut id = 0;
    let (mut flags, mut count, mut bytes) = (UNWRITTEN, UNWRITTEN, UNWRITTEN);
    let mut send = BUFFER;
    let mut receive = QueueBuffer {
        fd: UNWRITTEN,
        size: UNWRITTEN,
        offset: UNWRITTEN,
        flags: UNWRITTEN,
        pointer: null_mut(),
    };
    let mut message = [0xcc; 8];
    // SAFETY: each pointer is valid for its exact slot or message extent. The
    // callbacks are local, never retain pointers, and use the queue as an opaque value.
    let result = unsafe {
        create(3, 0, 4096, 4096, None, None, null_mut(), &raw mut queue)
            | export(queue, &raw mut id)
            | timed(
                queue,
                3,
                1,
                &raw mut send,
                MESSAGE_BYTES,
                MESSAGE.as_ptr(),
                TIMED_MICROSECONDS,
            )
            | nonblocking(queue, 3, 1, &raw mut send, MESSAGE_BYTES, MESSAGE.as_ptr())
            | read(
                queue,
                &raw mut flags,
                1,
                &raw mut count,
                &raw mut receive,
                MESSAGE_BYTES,
                &raw mut bytes,
                message.as_mut_ptr(),
            )
            | close(queue)
    };
    let calls = CALLS.get();
    let returned = (id, flags, count, bytes) == (ID, 3, 1, MESSAGE_BYTES)
        && receive == BUFFER
        && message == MESSAGE;
    format!(
        concat!(
            "\"queueWrites\":{{\"timed\":{{\"arguments\":7,\"timeoutMicroseconds\":{},\"calls\":{}}},",
            "\"nonblocking\":{{\"arguments\":6,\"calls\":{}}}}},",
            "\"mockCalls\":{},\"unexpectedCalls\":{},\"returnCode\":{}"
        ),
        TIMED_MICROSECONDS,
        calls.timed,
        calls.nonblocking,
        calls.total,
        calls.unexpected + u32::from(!returned),
        result,
    )
}
