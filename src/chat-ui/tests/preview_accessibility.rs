//! Windows UI Automation observations against the preview built by this Cargo invocation.
#![cfg(all(windows, target_arch = "aarch64"))]
#![allow(
    unsafe_code,
    reason = "The test exercises the Windows UI Automation COM client on its own MTA thread."
)]

use std::{
    fs, io,
    path::PathBuf,
    time::{Duration, Instant},
};

use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};
use windows::Win32::{
    System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        CoUninitialize,
    },
    UI::Accessibility::{
        CUIAutomation8, IUIAutomation2, IUIAutomationCondition, IUIAutomationElement,
        IUIAutomationInvokePattern, IUIAutomationTextPattern, TreeScope, TreeScope_Children,
        TreeScope_Descendants, UIA_ButtonControlTypeId, UIA_CONTROLTYPE_ID,
        UIA_ControlTypePropertyId, UIA_EditControlTypeId, UIA_InvokePatternId, UIA_NamePropertyId,
        UIA_ProcessIdPropertyId, UIA_TextPatternId, UIA_WindowControlTypeId,
    },
};

struct Apartment;

impl Drop for Apartment {
    fn drop(&mut self) {
        // SAFETY: The guard follows one successful initialization on this test thread.
        unsafe { CoUninitialize() };
    }
}

struct PreviewTree<'a> {
    automation: IUIAutomation2,
    owner: &'a OwnedProcess,
    process_condition: IUIAutomationCondition,
    deadline: Instant,
}

impl PreviewTree<'_> {
    fn named(&self, name: &str, role: UIA_CONTROLTYPE_ID) -> io::Result<IUIAutomationCondition> {
        // SAFETY: The name variant lives through this synchronous property call.
        let named = unsafe {
            self.automation
                .CreatePropertyCondition(UIA_NamePropertyId, &name.into())
        }?;
        // SAFETY: UIA expects a VT_I4 control type ID, held for the call.
        let typed = unsafe {
            self.automation
                .CreatePropertyCondition(UIA_ControlTypePropertyId, &role.0.into())
        }?;
        let conditions = [
            Some(self.process_condition.clone()),
            Some(named),
            Some(typed),
        ];
        // SAFETY: All three conditions belong to this client and outlive the call.
        Ok(unsafe {
            self.automation
                .CreateAndConditionFromNativeArray(&conditions)
        }?)
    }

    fn wait_for<T>(
        &self,
        observation: &str,
        mut probe: impl FnMut() -> io::Result<Option<T>>,
    ) -> io::Result<T> {
        loop {
            if let Some(code) = self.owner.try_wait()? {
                return Err(io::Error::other(format!(
                    "Preview exited with {code} while waiting for {observation}"
                )));
            }
            if Instant::now() >= self.deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("Timed out waiting for {observation}"),
                ));
            }
            if let Some(result) = probe()? {
                return Ok(result);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn element(
        &self,
        parent: &IUIAutomationElement,
        scope: TreeScope,
        name: &str,
        role: UIA_CONTROLTYPE_ID,
    ) -> io::Result<IUIAutomationElement> {
        let condition = self.named(name, role)?;
        self.wait_for(name, || {
            // SAFETY: The search is confined to the parent and exact owned process.
            let matches = unsafe { parent.FindAll(scope, &condition) }?;
            // SAFETY: The array comes from a successful search on this thread.
            match unsafe { matches.Length() }? {
                0 => Ok(None),
                // SAFETY: There is precisely one match at index zero.
                1 => Ok(Some(unsafe { matches.GetElement(0) }?)),
                count => Err(io::Error::other(format!(
                    "Expected one {name}, found {count}"
                ))),
            }
        })
    }

    fn focused(&self, name: &str, element: &IUIAutomationElement) -> io::Result<()> {
        self.wait_for(&format!("focus on {name}"), || {
            // SAFETY: Check the exact process-bound element, including while focus transitions.
            Ok(unsafe { element.CurrentHasKeyboardFocus() }?
                .as_bool()
                .then_some(()))
        })
    }
}

fn invoke_button(button: &IUIAutomationElement) -> io::Result<()> {
    // SAFETY: This is a live element from a process-scoped search.
    let enabled = unsafe { button.CurrentIsEnabled() }?.as_bool();
    if !enabled {
        return Err(io::Error::other("Expected an enabled UIA button"));
    }
    // SAFETY: Query the registered Invoke pattern for this verified button.
    let invoke: IUIAutomationInvokePattern =
        unsafe { button.GetCurrentPatternAs(UIA_InvokePatternId) }?;
    // SAFETY: Operate solely through that button's supported Invoke pattern.
    Ok(unsafe { invoke.Invoke() }?)
}

fn inspect(owner: &OwnedProcess, deadline: Instant) -> io::Result<()> {
    // SAFETY: This test uses the calling libtest thread as an MTA UIA client.
    unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok()?;
    let _apartment = Apartment;
    // SAFETY: CUIAutomation8 implements IUIAutomation2 on supported Windows.
    let automation: IUIAutomation2 =
        unsafe { CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER) }?;
    // SAFETY: Configure this newly created UIA client before performing searches.
    unsafe { automation.SetConnectionTimeout(1_500) }?;
    // SAFETY: This bounds individual cross-process calls on the same client.
    unsafe { automation.SetTransactionTimeout(1_500) }?;
    let pid = i32::try_from(owner.id()).map_err(io::Error::other)?;
    // SAFETY: The root PID belongs to the retained process handle; UIA expects VT_I4.
    let process_condition =
        unsafe { automation.CreatePropertyCondition(UIA_ProcessIdPropertyId, &pid.into()) }?;
    // SAFETY: Only direct desktop children are searched to locate this process's preview.
    let desktop = unsafe { automation.GetRootElement() }?;
    let tree = PreviewTree {
        automation,
        owner,
        process_condition,
        deadline,
    };
    let window = tree.element(
        &desktop,
        TreeScope_Children,
        "Snapdragon Bonsai · Preview",
        UIA_WindowControlTypeId,
    )?;
    let composer = tree.element(
        &window,
        TreeScope_Descendants,
        "Message",
        UIA_EditControlTypeId,
    )?;
    // SAFETY: The call succeeds only if this element exposes the UIA Text pattern.
    let _text: IUIAutomationTextPattern =
        unsafe { composer.GetCurrentPatternAs(UIA_TextPatternId) }?;
    // SAFETY: Focus only the editor in the foreground interactive fixture.
    unsafe { composer.SetFocus() }?;
    tree.focused("Message", &composer)?;
    invoke_button(&tree.element(
        &window,
        TreeScope_Descendants,
        "Settings",
        UIA_ButtonControlTypeId,
    )?)?;
    let response = tree.element(
        &window,
        TreeScope_Descendants,
        "Response",
        UIA_ButtonControlTypeId,
    )?;
    tree.focused("Response", &response)?;
    invoke_button(&tree.element(
        &window,
        TreeScope_Descendants,
        "Close settings",
        UIA_ButtonControlTypeId,
    )?)?;
    let restored = tree.element(
        &window,
        TreeScope_Descendants,
        "Message",
        UIA_EditControlTypeId,
    )?;
    // SAFETY: Both elements came from the same owned window and initialized client.
    if !unsafe { tree.automation.CompareElements(&composer, &restored) }?.as_bool() {
        return Err(io::Error::other("Focus returned to a different editor"));
    }
    tree.focused("Message", &restored)
}

#[test]
#[ignore = "requires a foreground interactive Windows ARM64 desktop and prebuilt source-bound preview"]
fn settings_focus_round_trip_in_owned_preview() -> io::Result<()> {
    let deadline = Instant::now() + Duration::from_secs(30);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    let directory =
        std::env::temp_dir().join(format!("bonsai-preview-uia-{}-{stamp}", std::process::id()));
    fs::create_dir(&directory)?;
    let spec = ToolProcessSpec {
        executable: PathBuf::from(env!("CARGO_BIN_EXE_bonsai-chat")),
        arguments: vec!["--preview".into()],
        working_directory: directory.clone(),
        stdout: directory.join("preview.stdout"),
        stderr: directory.join("preview.stderr"),
        environment: Default::default(),
    };
    let result = (|| {
        let preview = OwnedProcess::start_tool(&spec)?;
        let observed = inspect(&preview, deadline - Duration::from_secs(5));
        preview.stop(deadline.saturating_duration_since(Instant::now()))?;
        if preview.active_processes()? != 0 {
            return Err(io::Error::other(
                "Preview Job still contains running processes",
            ));
        }
        observed
    })();
    fs::remove_dir_all(directory)?;
    result
}
