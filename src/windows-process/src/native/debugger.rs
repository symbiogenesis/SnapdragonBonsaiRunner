//! Minimal debugger for an exact Job-owned Windows ARM64 test root.

use std::ffi::c_void;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek as _, SeekFrom, Write as _};
use std::os::windows::io::AsRawHandle as _;
use std::path::Path;
use std::ptr::{null, null_mut};
use std::time::Instant;

use windows_sys::Win32::Foundation::{
    CloseHandle, DBG_CONTINUE, DBG_EXCEPTION_NOT_HANDLED, ERROR_SEM_TIMEOUT,
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, S_FALSE, S_OK, WAIT_TIMEOUT,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_ARM64, CREATE_PROCESS_DEBUG_EVENT, CancelCallback as CANCEL_CALLBACK,
    ContinueDebugEvent, DEBUG_EVENT, EXCEPTION_DEBUG_EVENT, EXCEPTION_POINTERS, EXCEPTION_RECORD,
    EXIT_PROCESS_DEBUG_EVENT, GetThreadContext, IoFinishCallback as IO_FINISH_CALLBACK,
    IoStartCallback as IO_START_CALLBACK, IoWriteAllCallback as IO_WRITE_ALL_CALLBACK,
    LOAD_DLL_DEBUG_EVENT, MINIDUMP_CALLBACK_INFORMATION, MINIDUMP_CALLBACK_INPUT,
    MINIDUMP_CALLBACK_OUTPUT, MINIDUMP_CALLBACK_OUTPUT_0_1, MINIDUMP_EXCEPTION_INFORMATION,
    MiniDumpNormal, MiniDumpWriteDump, RaiseException, WaitForDebugEvent,
};
use windows_sys::Win32::System::Threading::{
    DEBUG_ONLY_THIS_PROCESS, OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
};

use super::{NativeProcess, check_win32_bool, owned};

pub(crate) const CREATION_FLAGS: u32 = DEBUG_ONLY_THIS_PROCESS;

/// Exit and optional fault information for the exact debugged root.
#[derive(Debug)]
pub struct DebuggedToolExit {
    /// The unsigned native process exit status.
    pub exit_code: u32,
    /// Second-chance access violation, if observed.
    pub fault: Option<ToolAccessViolation>,
}

/// Captured access violation information from the debugger event.
#[derive(Debug)]
pub struct ToolAccessViolation {
    /// The native ID of the suspended faulting thread.
    pub thread_id: u32,
    /// The exception instruction address in the debuggee.
    pub address: u64,
    /// Verified dump length when capture completed.
    pub dump_bytes: Option<u64>,
    /// Capture failure, when the root still supplied an exception and exit.
    pub dump_error: Option<String>,
}

/// Raises a fixed inert exception in the current disposable test process.
///
/// The hosted test command must run this in a supervised child.
pub fn raise_debug_fixture_exception() {
    // SAFETY: A noncontinuable synthetic exception in this disposable
    // child needs no argument memory and does not dereference invalid data.
    unsafe {
        RaiseException(EXCEPTION_ACCESS_VIOLATION.cast_unsigned(), 1, 0, null());
    }
}

pub(crate) fn capture(
    process: &NativeProcess,
    path: &Path,
    deadline: Instant,
    max_bytes: u64,
) -> io::Result<DebuggedToolExit> {
    let mut loader_breakpoint = true;
    let mut fault = None;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Debugged tool deadline expired.",
            ));
        }
        let wait = u32::try_from(remaining.as_millis().clamp(1, 50)).unwrap_or(50);
        let mut event = DEBUG_EVENT::default();
        // SAFETY: This same thread launched the single debuggee. The out
        // pointer is writable, aligned storage valid for the bounded call.
        if unsafe { WaitForDebugEvent(&raw mut event, wait) } == 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error().is_some_and(|code| {
                code.cast_unsigned() == ERROR_SEM_TIMEOUT || code.cast_unsigned() == WAIT_TIMEOUT
            }) {
                continue;
            }
            return Err(error);
        }
        if event.dwProcessId != process.id {
            return Err(io::Error::other(
                "Unexpected process in single-root debugger.",
            ));
        }
        let mut disposition = DBG_CONTINUE;
        let mut exit = None;
        match event.dwDebugEventCode {
            CREATE_PROCESS_DEBUG_EVENT | LOAD_DLL_DEBUG_EVENT => {
                let file = if event.dwDebugEventCode == CREATE_PROCESS_DEBUG_EVENT {
                    // SAFETY: This is a create-process event. Windows transfers
                    // its file handle and retains its process and thread handles.
                    unsafe { event.u.CreateProcessInfo.hFile }
                } else {
                    // SAFETY: This is a load-DLL event. Windows transfers its
                    // file handle to the debugger.
                    unsafe { event.u.LoadDll.hFile }
                };
                if !file.is_null() {
                    // SAFETY: This event transferred the live file handle.
                    let _ = unsafe { CloseHandle(file) };
                }
            }
            EXCEPTION_DEBUG_EVENT => {
                // SAFETY: The exception discriminant initialized this member.
                let exception = unsafe { event.u.Exception };
                let code = exception.ExceptionRecord.ExceptionCode;
                if loader_breakpoint && exception.dwFirstChance != 0 && code == EXCEPTION_BREAKPOINT
                {
                    loader_breakpoint = false;
                } else {
                    disposition = DBG_EXCEPTION_NOT_HANDLED;
                    if code == EXCEPTION_ACCESS_VIOLATION
                        && exception.dwFirstChance == 0
                        && fault.is_none()
                    {
                        // ARM64 pointer addresses and u64 have the same width.
                        let address = u64::from_ne_bytes(
                            exception
                                .ExceptionRecord
                                .ExceptionAddress
                                .addr()
                                .to_ne_bytes(),
                        );
                        let mut entry = ToolAccessViolation {
                            thread_id: event.dwThreadId,
                            address,
                            dump_bytes: None,
                            dump_error: None,
                        };
                        match write_dump(
                            process,
                            entry.thread_id,
                            exception.ExceptionRecord,
                            path,
                            deadline,
                            max_bytes,
                        ) {
                            Ok(bytes) => entry.dump_bytes = Some(bytes),
                            Err(error) => entry.dump_error = Some(error.to_string()),
                        }
                        fault = Some(entry);
                    }
                }
            }
            EXIT_PROCESS_DEBUG_EVENT => {
                // SAFETY: The exit discriminant initialized this member.
                exit = Some(unsafe { event.u.ExitProcess.dwExitCode });
            }
            _ => {}
        }
        // SAFETY: These IDs came from the current pending event. Continue
        // exactly once with the appropriate exception disposition.
        check_win32_bool(unsafe {
            ContinueDebugEvent(event.dwProcessId, event.dwThreadId, disposition)
        })?;
        if let Some(exit_code) = exit {
            return Ok(DebuggedToolExit { exit_code, fault });
        }
    }
}

struct DumpOutput {
    file: File,
    deadline: Instant,
    max_bytes: u64,
    finished: bool,
}

unsafe extern "system" fn dump_callback(
    parameter: *mut c_void,
    input: *const MINIDUMP_CALLBACK_INPUT,
    output: *mut MINIDUMP_CALLBACK_OUTPUT,
) -> i32 {
    // SAFETY: The synchronous callback receives the sole mutable DumpOutput
    // pointer supplied to MiniDumpWriteDump.
    let state = unsafe { &mut *parameter.cast::<DumpOutput>() };
    // SAFETY: DbgHelp supplies a live input record for this callback.
    let input = unsafe { &*input };
    // SAFETY: DbgHelp supplies a live, writable output record for this callback.
    let output = unsafe { &mut *output };
    let expired = Instant::now() >= state.deadline;
    match i32::try_from(input.CallbackType).unwrap_or(-1) {
        CANCEL_CALLBACK => {
            output.Anonymous.Anonymous2 = MINIDUMP_CALLBACK_OUTPUT_0_1 {
                CheckCancel: 1,
                Cancel: i32::from(expired),
            };
        }
        IO_START_CALLBACK if !expired => output.Anonymous.Status = S_FALSE,
        IO_WRITE_ALL_CALLBACK if !expired => {
            // SAFETY: DbgHelp selected the Io member for this callback only.
            let data = unsafe { input.Anonymous.Io };
            let size = u64::from(data.BufferBytes);
            if data
                .Offset
                .checked_add(size)
                .is_none_or(|end| end > state.max_bytes)
            {
                return 0;
            }
            if size != 0 {
                if data.Buffer.is_null() {
                    return 0;
                }
                let Ok(buffer_len) = usize::try_from(data.BufferBytes) else {
                    return 0;
                };
                // SAFETY: DbgHelp owns the indicated readable buffer until
                // return. The u32 byte count fits the ARM64 slice range.
                let bytes =
                    unsafe { std::slice::from_raw_parts(data.Buffer.cast::<u8>(), buffer_len) };
                if state
                    .file
                    .seek(SeekFrom::Start(data.Offset))
                    .and_then(|_| state.file.write_all(bytes))
                    .is_err()
                {
                    return 0;
                }
            }
            output.Anonymous.Status = S_OK;
        }
        IO_FINISH_CALLBACK if !expired => {
            state.finished = true;
            output.Anonymous.Status = S_OK;
        }
        IO_START_CALLBACK | IO_WRITE_ALL_CALLBACK | IO_FINISH_CALLBACK => return 0,
        _ => {}
    }
    1
}

fn write_dump(
    process: &NativeProcess,
    thread_id: u32,
    mut exception: EXCEPTION_RECORD,
    destination: &Path,
    deadline: Instant,
    max_bytes: u64,
) -> io::Result<u64> {
    // SAFETY: The current debug event has stopped this exact live thread.
    let thread =
        owned(unsafe { OpenThread(THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, thread_id) })?;
    // The Windows SDK requires 16-byte alignment for ARM64_NT_CONTEXT.
    // The windows-sys CONTEXT binding does not carry that alignment.
    #[repr(C, align(16))]
    struct AlignedContext(CONTEXT);

    let mut context = AlignedContext(CONTEXT {
        ContextFlags: CONTEXT_FULL_ARM64,
        ..CONTEXT::default()
    });
    let context = &raw mut context.0;
    // SAFETY: The retained ARM64 thread is suspended at its debug event,
    // and the destination has the SDK's required alignment.
    check_win32_bool(unsafe { GetThreadContext(thread.as_raw_handle(), context) })?;
    // The record is local. Do not follow any nested addresses in target memory.
    exception.ExceptionRecord = null_mut();
    let mut pointers = EXCEPTION_POINTERS {
        ExceptionRecord: &raw mut exception,
        ContextRecord: context,
    };
    let information = MINIDUMP_EXCEPTION_INFORMATION {
        ThreadId: thread_id,
        ExceptionPointers: &raw mut pointers,
        ClientPointers: 0,
    };
    let sink = OpenOptions::new().write(true).open(r"\\.\NUL")?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    let mut state = DumpOutput {
        file,
        deadline,
        max_bytes,
        finished: false,
    };
    let callback = MINIDUMP_CALLBACK_INFORMATION {
        CallbackRoutine: Some(dump_callback),
        CallbackParam: (&raw mut state).cast(),
    };
    // Only the bounded I/O callback can write the output file. The fixed
    // Windows null device discards any direct writes. The separately owned
    // debugger process cannot extend the caller's deadline.
    // SAFETY: The exact process is suspended, its handle and the local
    // exception/context records stay live through the synchronous call.
    let result = check_win32_bool(unsafe {
        MiniDumpWriteDump(
            process.process.as_raw_handle(),
            process.id,
            sink.as_raw_handle(),
            MiniDumpNormal,
            &raw const information,
            null(),
            &raw const callback,
        )
    })
    .and_then(|()| {
        let bytes = state.file.metadata()?.len();
        if !state.finished || !(32..=max_bytes).contains(&bytes) {
            return Err(io::Error::other("DbgHelp did not finish a bounded dump."));
        }
        state.file.sync_all()?;
        Ok(bytes)
    });
    drop(state);
    if result.is_err() {
        fs::remove_file(destination)?;
    }
    result
}
