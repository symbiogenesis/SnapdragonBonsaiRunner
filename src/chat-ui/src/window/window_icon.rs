//! Native Windows taskbar, Alt+Tab, and title-bar icon installation.

use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use windows::{
    Win32::{
        Foundation::{HINSTANCE, HWND, LPARAM, WPARAM},
        System::LibraryLoader::GetModuleHandleW,
        UI::{
            HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi},
            WindowsAndMessaging::{
                CreateIconFromResourceEx, DestroyIcon, GCLP_HICON, GCLP_HICONSM,
                GET_CLASS_LONG_INDEX, GetClassLongPtrW, GetSystemMetrics, HICON, ICON_BIG,
                ICON_SMALL, IMAGE_ICON, IsWindow, LR_DEFAULTCOLOR, LR_SHARED, LoadImageW,
                SM_CXICON, SM_CXSMICON, SM_CYICON, SM_CYSMICON, SYSTEM_METRICS_INDEX, SendMessageW,
                SetClassLongPtrW, WM_GETICON, WM_SETICON,
            },
        },
    },
    core::PCWSTR,
};

const APP_ICON_RESOURCE_ID: u16 = 1;
const EMBEDDED_ICO: &[u8] = include_bytes!("../../assets/bonsai.ico");
const ICON_BIG_WPARAM: usize = 1;
const ICON_SMALL_WPARAM: usize = 0;

enum IconHandle {
    Shared(HICON),
    Owned(HICON),
}

impl IconHandle {
    fn raw_usize(&self) -> usize {
        match self {
            Self::Shared(handle) | Self::Owned(handle) => handle.0.addr(),
        }
    }

    fn raw_isize(&self) -> isize {
        self.raw_usize().cast_signed()
    }
}

impl Drop for IconHandle {
    fn drop(&mut self) {
        if let Self::Owned(handle) = *self
            && !handle.0.is_null()
        {
            // SAFETY: `Owned` holds a non-shared HICON created by `CreateIconFromResourceEx`.
            // `WindowIcons` detaches it from live windows before dropping this handle.
            let _ = unsafe { DestroyIcon(handle) };
        }
    }
}

/// Keeps DPI-matched big and small Windows icon handles applied to the root window.
pub(super) struct WindowIcons {
    hwnd: HWND,
    applied_dpi: u32,
    big: IconHandle,
    small: IconHandle,
}

impl WindowIcons {
    /// Install big (taskbar / Alt+Tab) and small (caption) icons before the window shows.
    pub(super) fn install(cc: &eframe::CreationContext<'_>) -> Option<Self> {
        let hwnd = win32_hwnd(cc)?;
        Self::install_for_hwnd(hwnd)
    }

    /// Refresh DPI-scaled icon sizes when the window moves to a different-DPI monitor.
    pub(super) fn sync_dpi(&mut self, frame: &eframe::Frame) {
        let Some(hwnd) = win32_hwnd(frame) else {
            return;
        };
        let dpi = window_dpi(hwnd);
        if dpi == 0 || dpi == self.applied_dpi {
            return;
        }
        let Some((big, small)) = load_pair(dpi) else {
            return;
        };
        apply_to_window(hwnd, &big, &small);
        // Replace fields only after `WM_SETICON` and `SetClassLongPtrW` point elsewhere.
        self.hwnd = hwnd;
        self.applied_dpi = dpi;
        self.big = big;
        self.small = small;
    }

    fn install_for_hwnd(hwnd: HWND) -> Option<Self> {
        let dpi = window_dpi(hwnd);
        let (big, small) = load_pair(dpi)?;
        apply_to_window(hwnd, &big, &small);
        Some(Self {
            hwnd,
            applied_dpi: dpi,
            big,
            small,
        })
    }
}

impl Drop for WindowIcons {
    fn drop(&mut self) {
        // SAFETY: `self.hwnd` was borrowed from a live UI-thread window; querying
        // `IsWindow` takes no ownership and guards against destroying after window teardown.
        if !unsafe { IsWindow(Some(self.hwnd)) }.as_bool() {
            return;
        }
        detach_if_owned(self.hwnd, GCLP_HICON, ICON_BIG_WPARAM, &self.big);
        detach_if_owned(self.hwnd, GCLP_HICONSM, ICON_SMALL_WPARAM, &self.small);
    }
}

fn detach_if_owned(
    hwnd: HWND,
    class_slot: GET_CLASS_LONG_INDEX,
    icon_slot: usize,
    icon: &IconHandle,
) {
    if !matches!(icon, IconHandle::Owned(_)) {
        return;
    }
    let expected_isize = icon.raw_isize();
    let expected_usize = icon.raw_usize();
    // SAFETY: `hwnd` is a verified live UI-thread window; `WM_GETICON` reads only.
    let current_window_icon =
        unsafe { SendMessageW(hwnd, WM_GETICON, Some(WPARAM(icon_slot)), None) };
    if current_window_icon.0 == expected_isize {
        // SAFETY: `hwnd` is a verified live UI-thread window; clearing `WM_SETICON`
        // prevents the window from holding a soon-to-be-destroyed owned HICON.
        let _ = unsafe { SendMessageW(hwnd, WM_SETICON, Some(WPARAM(icon_slot)), Some(LPARAM(0))) };
    }
    // SAFETY: `hwnd` is a verified live UI-thread window; `GetClassLongPtrW` reads only.
    if unsafe { GetClassLongPtrW(hwnd, class_slot) } == expected_usize {
        // SAFETY: `hwnd` is a verified live UI-thread window; clearing the class icon
        // prevents the window class from holding a soon-to-be-destroyed owned HICON.
        let _ = unsafe { SetClassLongPtrW(hwnd, class_slot, 0) };
    }
}

fn win32_hwnd<T: HasWindowHandle + ?Sized>(source: &T) -> Option<HWND> {
    let handle = source.window_handle().ok()?;
    let RawWindowHandle::Win32(win32) = handle.as_raw() else {
        return None;
    };
    Some(HWND(std::ptr::without_provenance_mut(
        win32.hwnd.get().cast_unsigned(),
    )))
}

fn window_dpi(hwnd: HWND) -> u32 {
    // SAFETY: `hwnd` is a live UI-thread window handle; `GetDpiForWindow` has no side effects.
    let dpi = unsafe { GetDpiForWindow(hwnd) };
    if dpi == 0 { 96 } else { dpi }
}

fn icon_metric(index: SYSTEM_METRICS_INDEX, dpi: u32, fallback: i32) -> i32 {
    // SAFETY: `GetSystemMetricsForDpi` reads a constant system metric at the supplied DPI.
    let for_dpi = unsafe { GetSystemMetricsForDpi(index, dpi) };
    if for_dpi > 0 {
        return for_dpi;
    }
    // SAFETY: `GetSystemMetrics` reads a constant system metric with no side effects.
    let system = unsafe { GetSystemMetrics(index) };
    if system > 0 { system } else { fallback }
}

fn load_pair(dpi: u32) -> Option<(IconHandle, IconHandle)> {
    let big_cx = icon_metric(SM_CXICON, dpi, 32);
    let big_cy = icon_metric(SM_CYICON, dpi, 32);
    let small_cx = icon_metric(SM_CXSMICON, dpi, 16);
    let small_cy = icon_metric(SM_CYSMICON, dpi, 16);
    let big = load_icon(big_cx, big_cy)?;
    let small = load_icon(small_cx, small_cy)?;
    Some((big, small))
}

fn load_icon(cx: i32, cy: i32) -> Option<IconHandle> {
    load_resource_icon(cx, cy).or_else(|| load_embedded_icon(cx, cy))
}

fn load_resource_icon(cx: i32, cy: i32) -> Option<IconHandle> {
    // SAFETY: Passing null returns the current executable's module handle without owning it.
    let module = unsafe { GetModuleHandleW(PCWSTR::null()) }.ok()?;
    let resource_id = PCWSTR(std::ptr::without_provenance(usize::from(
        APP_ICON_RESOURCE_ID,
    )));
    // SAFETY: `module` is the current process module, `resource_id` is an integer
    // resource ordinal (`MAKEINTRESOURCEW(1)`), and `LR_SHARED` returns a system-owned handle.
    let handle = unsafe {
        LoadImageW(
            Some(HINSTANCE(module.0)),
            resource_id,
            IMAGE_ICON,
            cx,
            cy,
            LR_DEFAULTCOLOR | LR_SHARED,
        )
    }
    .ok()?;
    (!handle.0.is_null()).then_some(IconHandle::Shared(HICON(handle.0)))
}

fn load_embedded_icon(cx: i32, cy: i32) -> Option<IconHandle> {
    let frame = select_ico_frame(EMBEDDED_ICO, cx.max(cy))?;
    // ICO frames have arbitrary byte offsets, while the Win32 resource API requires DWORD alignment.
    let alignment = align_of::<u32>();
    let mut storage = vec![0; frame.len().checked_add(alignment - 1)?];
    let start = storage.as_ptr().align_offset(alignment);
    let resource = storage.get_mut(start..start.checked_add(frame.len())?)?;
    resource.copy_from_slice(frame);
    // SAFETY: `resource` is DWORD-aligned and contains a complete embedded PNG frame.
    // `CreateIconFromResourceEx` reads it synchronously and returns a freshly owned HICON.
    let handle =
        unsafe { CreateIconFromResourceEx(resource, true, 0x0003_0000, cx, cy, LR_DEFAULTCOLOR) }
            .ok()?;
    (!handle.0.is_null()).then_some(IconHandle::Owned(handle))
}

fn apply_to_window(hwnd: HWND, big: &IconHandle, small: &IconHandle) {
    const {
        assert!(ICON_BIG == 1 && ICON_SMALL == 0);
    }
    // SAFETY: `hwnd` is a live UI-thread root window and `big` is a valid live HICON.
    let _ = unsafe {
        SendMessageW(
            hwnd,
            WM_SETICON,
            Some(WPARAM(ICON_BIG_WPARAM)),
            Some(LPARAM(big.raw_isize())),
        )
    };
    // SAFETY: `hwnd` is a live UI-thread root window and `small` is a valid live HICON.
    let _ = unsafe {
        SendMessageW(
            hwnd,
            WM_SETICON,
            Some(WPARAM(ICON_SMALL_WPARAM)),
            Some(LPARAM(small.raw_isize())),
        )
    };
    // SAFETY: `hwnd` is a live UI-thread root window and `big` is a valid live HICON.
    let _ = unsafe { SetClassLongPtrW(hwnd, GCLP_HICON, big.raw_isize()) };
    // SAFETY: `hwnd` is a live UI-thread root window and `small` is a valid live HICON.
    let _ = unsafe { SetClassLongPtrW(hwnd, GCLP_HICONSM, small.raw_isize()) };
}

fn select_ico_frame(ico: &[u8], target_px: i32) -> Option<&[u8]> {
    let header = ico.get(..6)?;
    let reserved = u16::from_le_bytes([header[0], header[1]]);
    let kind = u16::from_le_bytes([header[2], header[3]]);
    let count = usize::from(u16::from_le_bytes([header[4], header[5]]));
    if reserved != 0 || kind != 1 || count == 0 {
        return None;
    }
    let directory_end = count.checked_mul(16)?.checked_add(6)?;
    if ico.len() < directory_end {
        return None;
    }
    let target = u32::try_from(target_px.max(1)).ok()?;
    let mut best_ge: Option<(u32, &[u8])> = None;
    let mut best_any: Option<(u32, &[u8])> = None;
    for index in 0..count {
        let entry_start = 6_usize.checked_add(index.checked_mul(16)?)?;
        let entry = ico.get(entry_start..entry_start + 16)?;
        let width = if entry[0] == 0 {
            256_u32
        } else {
            u32::from(entry[0])
        };
        let height = if entry[1] == 0 {
            256_u32
        } else {
            u32::from(entry[1])
        };
        let size = width.max(height);
        let bytes_len = usize::try_from(u32::from_le_bytes([
            entry[8], entry[9], entry[10], entry[11],
        ]))
        .ok()?;
        let offset = usize::try_from(u32::from_le_bytes([
            entry[12], entry[13], entry[14], entry[15],
        ]))
        .ok()?;
        if bytes_len == 0 {
            continue;
        }
        let end = offset.checked_add(bytes_len)?;
        let slice = ico.get(offset..end)?;
        if size == target {
            return Some(slice);
        }
        if size >= target && best_ge.is_none_or(|(best_size, _)| size < best_size) {
            best_ge = Some((size, slice));
        }
        if best_any.is_none_or(|(best_size, _)| size > best_size) {
            best_any = Some((size, slice));
        }
    }
    best_ge.or(best_any).map(|(_, slice)| slice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt as _;
    use windows::Win32::Foundation::LRESULT;
    use windows::Win32::UI::WindowsAndMessaging::{
        CW_USEDEFAULT, CreateWindowExW, DefWindowProcW, DestroyWindow, RegisterClassExW,
        UnregisterClassW, WINDOW_EX_STYLE, WNDCLASSEXW, WS_OVERLAPPEDWINDOW,
    };

    fn png_dimensions(png: &[u8]) -> Option<(u32, u32)> {
        if png.len() < 24 || &png[..8] != b"\x89PNG\r\n\x1a\n" || &png[12..16] != b"IHDR" {
            return None;
        }
        let width = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
        let height = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
        Some((width, height))
    }

    #[test]
    fn select_ico_frame_picks_exact_and_next_larger_frames_from_committed_asset()
    -> Result<(), Box<dyn std::error::Error>> {
        for exact in [16, 24, 32, 48, 64, 128, 256] {
            let frame = select_ico_frame(EMBEDDED_ICO, exact)
                .ok_or("missing expected ICO frame for exact size")?;
            let expected = u32::try_from(exact)?;
            assert_eq!(png_dimensions(frame), Some((expected, expected)));
        }
        assert_eq!(
            select_ico_frame(EMBEDDED_ICO, 20).and_then(png_dimensions),
            Some((24, 24))
        );
        assert_eq!(
            select_ico_frame(EMBEDDED_ICO, 40).and_then(png_dimensions),
            Some((48, 48))
        );
        assert_eq!(
            select_ico_frame(EMBEDDED_ICO, 512).and_then(png_dimensions),
            Some((256, 256))
        );
        assert!(select_ico_frame(&[], 32).is_none());
        assert!(select_ico_frame(&[0, 0, 2, 0, 1, 0], 32).is_none());
        assert!(select_ico_frame(&[0, 0, 1, 0, 1, 0], 32).is_none());
        Ok(())
    }

    #[test]
    fn embedded_icon_fallback_loads_frames_at_different_dword_offsets() {
        for size in [16, 48] {
            assert!(matches!(
                load_embedded_icon(size, size),
                Some(IconHandle::Owned(handle)) if !handle.0.is_null()
            ));
        }
    }

    unsafe extern "system" fn test_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        // SAFETY: Forwards unhandled messages for the test window to `DefWindowProcW`.
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    #[test]
    fn install_for_hwnd_sets_big_and_small_window_and_class_icons()
    -> Result<(), Box<dyn std::error::Error>> {
        // SAFETY: Null requests the current executable's module handle without owning it.
        let module = unsafe { GetModuleHandleW(PCWSTR::null()) }?;
        let hinst = HINSTANCE(module.0);
        let class_name: Vec<u16> = OsStr::new(&format!(
            "BonsaiWindowIconTest-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("main")
        ))
        .encode_wide()
        .chain(Some(0))
        .collect();
        let wnd_class = WNDCLASSEXW {
            cbSize: u32::try_from(size_of::<WNDCLASSEXW>())?,
            lpfnWndProc: Some(test_wnd_proc),
            hInstance: hinst,
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..WNDCLASSEXW::default()
        };
        // SAFETY: `wnd_class` has valid size, window proc, and NUL-terminated class name.
        let atom = unsafe { RegisterClassExW(&raw const wnd_class) };
        if atom == 0 {
            return Err(std::io::Error::last_os_error().into());
        }

        struct ClassGuard {
            name: Vec<u16>,
            hinst: HINSTANCE,
        }
        impl Drop for ClassGuard {
            fn drop(&mut self) {
                // SAFETY: Unregisters the temporary class created by this test.
                let _ = unsafe { UnregisterClassW(PCWSTR(self.name.as_ptr()), Some(self.hinst)) };
            }
        }
        let _class_guard = ClassGuard {
            name: class_name.clone(),
            hinst,
        };

        // SAFETY: Creates a hidden (`!WS_VISIBLE`) test window on the registered class.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                PCWSTR(class_name.as_ptr()),
                PCWSTR(class_name.as_ptr()),
                WS_OVERLAPPEDWINDOW,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                200,
                200,
                None,
                None,
                Some(hinst),
                None,
            )
        }?;
        struct WindowGuard(HWND);
        impl Drop for WindowGuard {
            fn drop(&mut self) {
                // SAFETY: Destroys the temporary hidden window owned by this test.
                let _ = unsafe { DestroyWindow(self.0) };
            }
        }
        let _window_guard = WindowGuard(hwnd);

        let icons = WindowIcons::install_for_hwnd(hwnd)
            .ok_or("WindowIcons::install_for_hwnd returned None")?;
        // SAFETY: `hwnd` is a live test window created on this thread.
        let big_win =
            unsafe { SendMessageW(hwnd, WM_GETICON, Some(WPARAM(ICON_BIG_WPARAM)), None) };
        // SAFETY: `hwnd` is a live test window created on this thread.
        let small_win =
            unsafe { SendMessageW(hwnd, WM_GETICON, Some(WPARAM(ICON_SMALL_WPARAM)), None) };
        // SAFETY: `hwnd` is a live test window created on this thread.
        let big_class = unsafe { GetClassLongPtrW(hwnd, GCLP_HICON) };
        // SAFETY: `hwnd` is a live test window created on this thread.
        let small_class = unsafe { GetClassLongPtrW(hwnd, GCLP_HICONSM) };

        assert_ne!(icons.big.raw_isize(), 0);
        assert_ne!(icons.small.raw_isize(), 0);
        assert_eq!(big_win.0, icons.big.raw_isize());
        assert_eq!(small_win.0, icons.small.raw_isize());
        assert_eq!(big_class, icons.big.raw_usize());
        assert_eq!(small_class, icons.small.raw_usize());

        drop(icons);
        Ok(())
    }
}
