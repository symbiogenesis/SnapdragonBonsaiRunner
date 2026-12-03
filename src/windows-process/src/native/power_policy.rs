//! Read-only power-policy observations through documented Windows APIs.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::offset_of;
use std::sync::{Condvar, Mutex};
use std::time::Duration;
use std::{io, ptr};

use windows_sys::Win32::Foundation::{
    E_NOINTERFACE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, LocalFree, REGDB_E_CLASSNOTREG,
    RPC_E_CHANGED_MODE,
};
use windows_sys::Win32::System::Power::{
    DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS, EFFECTIVE_POWER_MODE, EFFECTIVE_POWER_MODE_V2,
    EffectivePowerModeBalanced as BALANCED, EffectivePowerModeBatterySaver as BATTERY_SAVER,
    EffectivePowerModeBetterBattery as BETTER_BATTERY, EffectivePowerModeGameMode as GAME_MODE,
    EffectivePowerModeHighPerformance as HIGH_PERFORMANCE,
    EffectivePowerModeMaxPerformance as MAX_PERFORMANCE,
    EffectivePowerModeMixedReality as MIXED_REALITY, POWERBROADCAST_SETTING, PowerGetActiveScheme,
    PowerRegisterForEffectivePowerModeNotifications, PowerSettingRegisterNotification,
    PowerSettingUnregisterNotification, PowerUnregisterFromEffectivePowerModeNotifications,
};
use windows_sys::Win32::UI::WindowsAndMessaging::DEVICE_NOTIFY_CALLBACK;
use windows_sys::core::{GUID, HRESULT, HSTRING, IInspectable_Vtbl};

use crate::{EffectivePowerMode, EnergySaverStatus, PowerPolicy};

// Serialize registrations so a missing initial notification cannot reuse a
// previous query's mode. The callback's only state has process lifetime, even
// if Windows fails to unregister. Such a failure disables subsequent queries.
static EFFECTIVE_MODE: Notifications<EFFECTIVE_POWER_MODE> = Notifications::new();
static ENERGY_SAVER: Notifications<u32> = Notifications::new();

struct Notifications<T> {
    cleanup_failed: Mutex<bool>,
    ready: Mutex<Observation<T>>,
    notification: Condvar,
}

struct Observation<T> {
    generation: usize,
    value: Option<T>,
}

impl<T> Notifications<T> {
    const fn new() -> Self {
        Self {
            cleanup_failed: Mutex::new(false),
            ready: Mutex::new(Observation {
                generation: 0,
                value: None,
            }),
            notification: Condvar::new(),
        }
    }

    fn observe<H>(
        &self,
        register: impl FnOnce(usize) -> io::Result<Option<H>>,
        unregister: impl FnOnce(H) -> io::Result<()>,
        timeout: Duration,
    ) -> io::Result<T> {
        let mut cleanup_failed = self
            .cleanup_failed
            .lock()
            .map_err(|_| io::Error::other("power notification query lock is poisoned"))?;
        if *cleanup_failed {
            return Err(io::Error::other("power notification cleanup failed"));
        }
        let generation = {
            let mut observation = self
                .ready
                .lock()
                .map_err(|_| io::Error::other("power notification lock is poisoned"))?;
            observation.generation = observation
                .generation
                .checked_add(1)
                .ok_or_else(|| io::Error::other("power notification generation exhausted"))?;
            observation.value = None;
            observation.generation
        };
        let Some(registration) = register(generation)? else {
            *cleanup_failed = true;
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "power notification registration returned no handle",
            ));
        };
        let observed = self.wait_for_notification(timeout);
        if let Err(error) = unregister(registration) {
            *cleanup_failed = true;
            return Err(error);
        }
        observed?;
        self.ready
            .lock()
            .map_err(|_| io::Error::other("power notification lock is poisoned"))?
            .value
            .take()
            .ok_or_else(|| io::Error::other("power notification has no value"))
    }

    fn wait_for_notification(&self, timeout: Duration) -> io::Result<()> {
        let (observation, _) = self
            .notification
            .wait_timeout_while(
                self.ready
                    .lock()
                    .map_err(|_| io::Error::other("power notification lock is poisoned"))?,
                timeout,
                |observation| observation.value.is_none(),
            )
            .map_err(|_| io::Error::other("power notification wait is poisoned"))?;
        if observation.value.is_some() {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "initial power notification did not arrive within its bound",
            ))
        }
    }

    fn notify(&self, generation: usize, value: T) {
        // A late callback from a previous registration cannot replace a new
        // observation. Callbacks acquire only the readiness lock.
        if let Ok(mut observation) = self.ready.lock()
            && observation.generation == generation
        {
            observation.value = Some(value);
            self.notification.notify_all();
        }
    }
}

unsafe extern "system" fn notified(mode: EFFECTIVE_POWER_MODE, context: *const c_void) {
    EFFECTIVE_MODE.notify(context.addr(), mode);
}

fn mode(value: EFFECTIVE_POWER_MODE) -> io::Result<EffectivePowerMode> {
    match value {
        BATTERY_SAVER => Ok(EffectivePowerMode::BatterySaver),
        BETTER_BATTERY => Ok(EffectivePowerMode::BetterBattery),
        BALANCED => Ok(EffectivePowerMode::Balanced),
        HIGH_PERFORMANCE => Ok(EffectivePowerMode::HighPerformance),
        MAX_PERFORMANCE => Ok(EffectivePowerMode::MaxPerformance),
        GAME_MODE => Ok(EffectivePowerMode::GameMode),
        MIXED_REALITY => Ok(EffectivePowerMode::MixedReality),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "effective power mode is missing or unknown",
        )),
    }
}

fn effective_mode() -> io::Result<EffectivePowerMode> {
    mode(EFFECTIVE_MODE.observe(register, unregister, Duration::from_secs(1))?)
}

fn register(generation: usize) -> io::Result<Option<ptr::NonNull<c_void>>> {
    let mut registration = ptr::null_mut();
    // SAFETY: The ABI-matching callback touches only process-lifetime synchronized
    // state, never unwinds and dereferences no context. The output handle is
    // writable and retained through unregister; version two is documented.
    let result = unsafe {
        PowerRegisterForEffectivePowerModeNotifications(
            EFFECTIVE_POWER_MODE_V2,
            Some(notified),
            ptr::without_provenance(generation),
            &raw mut registration,
        )
    };
    if result != 0 {
        return Err(io::Error::other(format!(
            "register power-mode notifications failed: {result:#x}"
        )));
    }
    Ok(ptr::NonNull::new(registration))
}

fn unregister(registration: ptr::NonNull<c_void>) -> io::Result<()> {
    // SAFETY: This exact successful registration is unregistered once, outside
    // the callback. Windows waits for callbacks before success. Static callback
    // state remains valid on failure; no later query will register again.
    let result =
        unsafe { PowerUnregisterFromEffectivePowerModeNotifications(registration.as_ptr()) };
    if result != 0 {
        return Err(io::Error::other(format!(
            "unregister power-mode notifications failed: {result:#x}"
        )));
    }
    Ok(())
}

// WinRT declarations from the Windows SDK's roapi.h, winstring.h and
// windows.system.power.h. The pinned windows-sys does not project these APIs.
#[link(
    name = "api-ms-win-core-winrt-l1-1-0.dll",
    kind = "raw-dylib",
    modifiers = "+verbatim"
)]
unsafe extern "system" {
    fn RoInitialize(init_type: i32) -> HRESULT;
    fn RoUninitialize();
    fn RoGetActivationFactory(
        class: HSTRING,
        iid: *const GUID,
        factory: *mut *mut c_void,
    ) -> HRESULT;
}

#[link(
    name = "api-ms-win-core-winrt-string-l1-1-0.dll",
    kind = "raw-dylib",
    modifiers = "+verbatim"
)]
unsafe extern "system" {
    fn WindowsCreateString(source: *const u16, length: u32, string: *mut HSTRING) -> HRESULT;
    fn WindowsDeleteString(string: HSTRING) -> HRESULT;
}

const RO_INIT_MULTITHREADED: i32 = 1;
const IID_POWER_MANAGER_STATICS2: GUID = GUID::from_u128(0x67a446c3_4f2e_5d56_b2e8_7707c264745b);

// Only the first two IPowerManagerStatics2 methods are needed.
#[repr(C)]
struct PowerManagerStatics2Vtable {
    base: IInspectable_Vtbl,
    energy_saver_status: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    is_energy_saver_status_supported: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
}

struct PowerManagerStatics2(ptr::NonNull<*const PowerManagerStatics2Vtable>);

impl PowerManagerStatics2 {
    fn vtable(&self) -> &PowerManagerStatics2Vtable {
        // SAFETY: This owned COM interface starts with a pointer to its vtable.
        let vtable = unsafe { *self.0.as_ref() };
        // SAFETY: The vtable is live for as long as this interface reference.
        unsafe { &*vtable }
    }
}

impl Drop for PowerManagerStatics2 {
    fn drop(&mut self) {
        let release = self.vtable().base.base.Release;
        // SAFETY: Activating the factory transferred one interface reference.
        unsafe { release(self.0.as_ptr().cast()) };
    }
}

struct WinRtString(HSTRING);

impl Drop for WinRtString {
    fn drop(&mut self) {
        // SAFETY: This is the handle created by WindowsCreateString.
        let _ = unsafe { WindowsDeleteString(self.0) };
    }
}

// Own one WinRT initialization on the current thread, including S_FALSE.
struct WinRtApartment(PhantomData<*mut ()>);

impl Drop for WinRtApartment {
    fn drop(&mut self) {
        // SAFETY: This thread successfully initialized WinRT for this guard.
        unsafe { RoUninitialize() };
    }
}

fn current_energy_saver() -> io::Result<Option<EnergySaverStatus>> {
    // SAFETY: Initialize WinRT for the calling thread. The guard outlives the factory.
    let _apartment = match unsafe { RoInitialize(RO_INIT_MULTITHREADED) } {
        RPC_E_CHANGED_MODE => None,
        result => {
            winrt_result(result)?;
            Some(WinRtApartment(PhantomData))
        }
    };
    let name: Vec<u16> = "Windows.System.Power.PowerManager".encode_utf16().collect();
    let length = u32::try_from(name.len()).map_err(io::Error::other)?;
    let mut class = ptr::null_mut();
    // SAFETY: The API copies exactly length UTF-16 units into its owned string.
    winrt_result(unsafe { WindowsCreateString(name.as_ptr(), length, &raw mut class) })?;
    let class = WinRtString(class);
    let mut factory = ptr::null_mut();
    // SAFETY: This thread has an apartment and the class and interface are from the SDK.
    let result =
        unsafe { RoGetActivationFactory(class.0, &IID_POWER_MANAGER_STATICS2, &raw mut factory) };
    if matches!(result, E_NOINTERFACE | REGDB_E_CLASSNOTREG) {
        return Ok(None);
    }
    winrt_result(result)?;
    let factory = PowerManagerStatics2(ptr::NonNull::new(factory.cast()).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Windows returned no power manager factory",
        )
    })?);
    let vtable = factory.vtable();
    let this = factory.0.as_ptr().cast();
    let mut supported = 0_u8;
    // SAFETY: The live factory has this vtable and the output is a WinRT boolean.
    winrt_result(unsafe { (vtable.is_energy_saver_status_supported)(this, &raw mut supported) })?;
    if supported == 0 {
        return Ok(None);
    }
    let mut value = 0_i32;
    // SAFETY: The live factory has this vtable and the output is a 32-bit WinRT enum.
    winrt_result(unsafe { (vtable.energy_saver_status)(this, &raw mut value) })?;
    energy_saver_status2(value).map(Some)
}

fn winrt_result(result: HRESULT) -> io::Result<()> {
    if result < 0 {
        return Err(io::Error::from_raw_os_error(result));
    }
    Ok(())
}

fn energy_saver_status2(value: i32) -> io::Result<EnergySaverStatus> {
    // WinRT reserves zero for Unknown. The Win32 notification starts at Off.
    match value {
        1 => Ok(EnergySaverStatus::Off),
        2 => Ok(EnergySaverStatus::Standard),
        3 => Ok(EnergySaverStatus::HighSavings),
        0 => Err(io::Error::other(
            "Windows Energy Saver status is unavailable",
        )),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unknown Windows EnergySaverStatus2 value",
        )),
    }
}

// The pinned windows-sys version predates this Win11 24H2 setting GUID.
const GUID_ENERGY_SAVER_STATUS: GUID = GUID::from_u128(0x550e8400_e29b_41d4_a716_446655440000);

fn energy_saver_mode(value: u32) -> io::Result<EnergySaverStatus> {
    match value {
        0 => Ok(EnergySaverStatus::Off),
        1 => Ok(EnergySaverStatus::Standard),
        2 => Ok(EnergySaverStatus::HighSavings),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unknown Windows Energy Saver status",
        )),
    }
}

unsafe extern "system" fn energy_saver_notified(
    context: *const c_void,
    _kind: u32,
    setting: *const c_void,
) -> u32 {
    if setting.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    let header = setting.cast::<POWERBROADCAST_SETTING>();
    // SAFETY: The notification API supplies a POWERBROADCAST_SETTING header.
    let guid = unsafe { (*header).PowerSetting };
    // SAFETY: DataLength belongs to the same fixed header.
    let length = unsafe { (*header).DataLength };
    let expected = GUID_ENERGY_SAVER_STATUS;
    if guid.data1 != expected.data1
        || guid.data2 != expected.data2
        || guid.data3 != expected.data3
        || guid.data4 != expected.data4
        || usize::try_from(length).ok() != Some(size_of::<u32>())
    {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: The validated Windows payload contains a DWORD in the flexible
    // array. Address it through the original buffer, beyond the binding's u8[1].
    let value = unsafe {
        setting
            .wrapping_byte_add(offset_of!(POWERBROADCAST_SETTING, Data))
            .cast::<u32>()
            .read_unaligned()
    };
    ENERGY_SAVER.notify(context.addr(), value);
    ERROR_SUCCESS
}

pub(crate) fn energy_saver_status() -> io::Result<EnergySaverStatus> {
    if let Some(status) = current_energy_saver()? {
        return Ok(status);
    }
    let value = ENERGY_SAVER.observe(
        |generation| {
            let mut parameters = Box::new(DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS {
                Callback: Some(energy_saver_notified),
                Context: ptr::without_provenance_mut(generation),
            });
            let mut registration = ptr::null_mut();
            // SAFETY: The callback matches the API and touches only static
            // state. The subscription parameters stay live through cleanup.
            let result = unsafe {
                PowerSettingRegisterNotification(
                    &GUID_ENERGY_SAVER_STATUS,
                    DEVICE_NOTIFY_CALLBACK,
                    ptr::from_mut(parameters.as_mut()).cast(),
                    &raw mut registration,
                )
            };
            if result != ERROR_SUCCESS {
                return Err(io::Error::from_raw_os_error(result.cast_signed()));
            }
            let Some(registration) = ptr::NonNull::new(registration) else {
                // No handle to unregister. Keep the parameters valid, and
                // observe() disables subsequent queries for this process.
                let _ = Box::leak(parameters);
                return Ok(None);
            };
            Ok(Some((registration, parameters)))
        },
        |(registration, parameters)| {
            let handle = registration.as_ptr().addr().cast_signed();
            // SAFETY: This is the exact success handle returned for these
            // still-live subscription parameters and is unregistered once.
            let result = unsafe { PowerSettingUnregisterNotification(handle) };
            if result != ERROR_SUCCESS {
                let _ = Box::leak(parameters);
                return Err(io::Error::from_raw_os_error(result.cast_signed()));
            }
            Ok(())
        },
        Duration::from_secs(1),
    )?;
    energy_saver_mode(value)
}

fn format_guid(guid: GUID) -> String {
    let tail = u64::from_be_bytes(guid.data4);
    format!(
        "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
        guid.data1,
        guid.data2,
        guid.data3,
        tail >> 48,
        tail & 0x0000_ffff_ffff_ffff,
    )
}

fn active_scheme() -> io::Result<String> {
    let mut allocation = ptr::null_mut();
    // SAFETY: The reserved registry key is null; the output pointer is writable.
    // Success transfers one LocalFree-owned GUID allocation to the caller.
    let result = unsafe { PowerGetActiveScheme(ptr::null_mut(), &raw mut allocation) };
    if result != 0 {
        return Err(io::Error::from_raw_os_error(result.cast_signed()));
    }
    if allocation.is_null() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "active power scheme returned no GUID",
        ));
    }
    // SAFETY: A successful non-null API allocation contains one initialized,
    // aligned GUID. Copy it while its LocalFree-owned storage remains live.
    let guid = unsafe { *allocation };
    // SAFETY: This pointer is the original allocation returned by the API and
    // is released exactly once with its documented allocator after the copy.
    if !unsafe { LocalFree(allocation.cast()) }.is_null() {
        return Err(io::Error::last_os_error());
    }
    if guid.data1 == 0 && guid.data2 == 0 && guid.data3 == 0 && guid.data4 == [0; 8] {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "active power scheme returned a zero GUID",
        ));
    }
    Ok(format_guid(guid))
}

pub(crate) fn query() -> io::Result<PowerPolicy> {
    Ok(PowerPolicy {
        active_scheme: active_scheme()?,
        effective_mode: effective_mode()?,
    })
}

#[cfg(test)]
mod tests {
    use super::{Notifications, energy_saver_mode, energy_saver_status2, format_guid, mode};
    use crate::{EffectivePowerMode, EnergySaverStatus};
    use std::io;
    use std::time::Duration;
    use windows_sys::core::GUID;

    #[test]
    fn power_policy_decodes_all_version_two_modes_and_rejects_unknowns() -> io::Result<()> {
        for (value, expected) in [
            (0, EffectivePowerMode::BatterySaver),
            (1, EffectivePowerMode::BetterBattery),
            (2, EffectivePowerMode::Balanced),
            (3, EffectivePowerMode::HighPerformance),
            (4, EffectivePowerMode::MaxPerformance),
            (5, EffectivePowerMode::GameMode),
            (6, EffectivePowerMode::MixedReality),
        ] {
            assert_eq!(mode(value)?, expected);
        }
        for value in [i32::MIN, -1, 7, i32::MAX] {
            assert_eq!(
                mode(value).err().map(|error| error.kind()),
                Some(io::ErrorKind::InvalidData)
            );
        }
        assert_eq!(
            format_guid(GUID::from_u128(0x381b4222_f694_41f0_9685_ff5bb260df2e)),
            "381b4222-f694-41f0-9685-ff5bb260df2e"
        );
        Ok(())
    }

    #[test]
    fn power_policy_queries_current_host_without_changing_settings() -> io::Result<()> {
        let policy = crate::power_policy()?;
        assert_eq!(policy.active_scheme.len(), 36);
        assert_ne!(policy.effective_mode.as_str(), "");
        Ok(())
    }

    #[test]
    fn energy_saver_decodes_enabled_modes_and_rejects_unknowns() -> io::Result<()> {
        assert_eq!(energy_saver_mode(0)?, EnergySaverStatus::Off);
        assert_eq!(energy_saver_mode(1)?, EnergySaverStatus::Standard);
        assert_eq!(energy_saver_mode(2)?, EnergySaverStatus::HighSavings);
        assert!(energy_saver_mode(3).is_err());
        Ok(())
    }

    #[test]
    fn energy_saver_status2_keeps_unknown_distinct_from_off() -> io::Result<()> {
        assert!(energy_saver_status2(0).is_err());
        assert_eq!(energy_saver_status2(1)?, EnergySaverStatus::Off);
        assert_eq!(energy_saver_status2(2)?, EnergySaverStatus::Standard);
        assert_eq!(energy_saver_status2(3)?, EnergySaverStatus::HighSavings);
        assert!(energy_saver_status2(4).is_err());
        Ok(())
    }

    #[test]
    fn power_policy_notification_lifecycle_rejects_missing_and_failed_observations()
    -> io::Result<()> {
        let state = Notifications::new();
        assert_eq!(
            state.observe(
                |generation| {
                    state.notify(generation, 2);
                    Ok(Some(generation))
                },
                |generation| {
                    // The last callback completed during cleanup is authoritative.
                    state.notify(generation, 4);
                    Ok(())
                },
                Duration::ZERO,
            )?,
            4
        );
        // A delayed callback cannot supply the value for a new registration.
        assert!(
            state
                .observe(
                    |generation| {
                        state.notify(generation - 1, 4);
                        Ok(Some(()))
                    },
                    |()| Ok(()),
                    Duration::ZERO,
                )
                .is_err()
        );
        assert!(
            state
                .observe(
                    |_| Err::<Option<()>, _>(io::Error::other("registration failure")),
                    |()| unreachable!(),
                    Duration::ZERO
                )
                .is_err()
        );
        assert!(
            state
                .observe(
                    |_| Ok(Some(())),
                    |()| Err(io::Error::other("cleanup failure")),
                    Duration::ZERO
                )
                .is_err()
        );
        assert!(
            state
                .observe(
                    |_| unreachable!("failed cleanup must prevent another registration"),
                    |()| Ok(()),
                    Duration::ZERO
                )
                .is_err()
        );
        let missing_handle = Notifications::<i32>::new();
        assert!(
            missing_handle
                .observe(|_| Ok(None::<()>), |()| unreachable!(), Duration::ZERO)
                .is_err()
        );
        assert!(
            missing_handle
                .observe(
                    |_| unreachable!("missing handle must prevent another registration"),
                    |()| Ok(()),
                    Duration::ZERO,
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn power_policy_notification_wait_observes_async_initial_callback() -> io::Result<()> {
        let state = Notifications::new();
        std::thread::scope(|scope| {
            assert_eq!(
                state.observe(
                    |generation| {
                        let state = &state;
                        scope.spawn(move || state.notify(generation, 2));
                        Ok(Some(()))
                    },
                    |()| Ok(()),
                    Duration::from_secs(1),
                )?,
                2
            );
            Ok(())
        })
    }
}
