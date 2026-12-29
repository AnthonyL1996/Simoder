#![allow(unsafe_code)]

//! Native Win32 modal crash report window (`CRASH-001..004`) displaying a redacted crash report
//! with buttons to copy the shareable anonymous report, open the crash/log folders, or close.

use std::ffi::c_void;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use parking_lot::Mutex;
use simoder_crash::validate_shareable_redaction;

use crate::win32_cstr::to_wide_null;
use crate::win32_native::open_url_in_browser;
use crate::win32_rundll32::{
    CrashViewRequest, MAX_CRASH_REQUEST_BYTES, rundll32_arguments, write_latest_report,
};
use crate::win32_semantic_abi::copy_text_to_clipboard;
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::Graphics::Gdi::{CreateFontW, DeleteObject, HBRUSH, UpdateWindow};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetDlgItem, GetMessageW,
    GetSystemMetrics, IsDialogMessageW, LoadCursorW, MSG, MessageBoxW, PostQuitMessage,
    RegisterClassExW, SendMessageW, SetWindowTextW, ShowWindow, TranslateMessage, WNDCLASSEXW,
    WS_EX_TOPMOST,
};

type HWnd = HWND;
type HMenu = windows_sys::Win32::UI::WindowsAndMessaging::HMENU;
type HBrush = HBRUSH;

const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
const WS_VISIBLE: u32 = 0x1000_0000;
const WS_CHILD: u32 = 0x4000_0000;
const WS_TABSTOP: u32 = 0x0001_0000;
const WS_VSCROLL: u32 = 0x0020_0000;
const WS_HSCROLL: u32 = 0x0010_0000;
const WS_BORDER: u32 = 0x0080_0000;
const ES_MULTILINE: u32 = 0x0004;
const ES_AUTOVSCROLL: u32 = 0x0040;
const ES_AUTOHSCROLL: u32 = 0x0080;
const ES_READONLY: u32 = 0x0800;
const BS_PUSHBUTTON: u32 = 0x0000;
const BS_DEFPUSHBUTTON: u32 = 0x0001;

const WM_CREATE: u32 = 0x0001;
const WM_DESTROY: u32 = 0x0002;
const WM_SETFONT: u32 = 0x0030;
const WM_COMMAND: u32 = 0x0111;
const COLOR_WINDOW: usize = 5;
const IDC_ARROW: usize = 32512;
const MB_OK: u32 = 0x0000_0000;
const MB_ICONERROR: u32 = 0x0000_0010;
const SW_SHOW: i32 = 5;
const SM_CXSCREEN: i32 = 0;
const SM_CYSCREEN: i32 = 1;

const ID_COPY: usize = 101;
const ID_OPEN_CRASH: usize = 102;
const ID_OPEN_LOGS: usize = 103;
const ID_CLOSE: usize = 104;

struct ActiveCrashWindowState {
    shareable_text: String,
    crash_dir: PathBuf,
    log_dir: PathBuf,
    header_text: String,
    mono_font: usize,
    ui_font: usize,
}

static ACTIVE_WINDOW_STATE: OnceLock<Mutex<Option<ActiveCrashWindowState>>> = OnceLock::new();

fn window_state_slot() -> &'static Mutex<Option<ActiveCrashWindowState>> {
    ACTIVE_WINDOW_STATE.get_or_init(|| Mutex::new(None))
}

/// Convert crash-window text for a Win32 call, falling back to an empty string when the text
/// contains an interior NUL. Redacted crash text should never carry one; an empty caption is
/// safer than a silently truncated one.
fn crash_ui_wide(text: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    to_wide_null(text).unwrap_or_else(|_| vec![0])
}

// SAFETY: Win32 window procedure called by the OS with a live `HWND` and message parameters on the crash UI thread; only handler-owned window state is accessed.
unsafe extern "system" fn crash_window_proc(
    hwnd: HWnd,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    match msg {
        WM_CREATE => {
            // SAFETY: Queries module instance for child control creation on the owning thread.
            let h_inst = unsafe { GetModuleHandleW(null()) };
            let (header_text, body_crlf, mono_font, ui_font) = {
                let mut guard = window_state_slot().lock();
                if let Some(st) = guard.as_mut() {
                    let mono_name = crash_ui_wide("Consolas");
                    let ui_name = crash_ui_wide("Segoe UI");
                    // SAFETY: Creates GDI fonts owned until `WM_DESTROY`.
                    let mono = unsafe {
                        CreateFontW(
                            -13,
                            0,
                            0,
                            0,
                            400,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            mono_name.as_ptr(),
                        )
                    };
                    // SAFETY: Creates GDI UI font owned until `WM_DESTROY`.
                    let ui = unsafe {
                        CreateFontW(-14, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 0, 0, ui_name.as_ptr())
                    };
                    st.mono_font = mono as usize;
                    st.ui_font = ui as usize;
                    (
                        st.header_text.clone(),
                        st.shareable_text.replace('\n', "\r\n"),
                        mono,
                        ui,
                    )
                } else {
                    (String::new(), String::new(), null_mut(), null_mut())
                }
            };

            let static_cls = crash_ui_wide("STATIC");
            let edit_cls = crash_ui_wide("EDIT");
            let btn_cls = crash_ui_wide("BUTTON");
            let hdr_w = crash_ui_wide(&header_text);
            let body_w = crash_ui_wide(&body_crlf);

            // SAFETY: Valid parent `hwnd` and child control parameters.
            unsafe {
                let lbl = CreateWindowExW(
                    0,
                    static_cls.as_ptr(),
                    hdr_w.as_ptr(),
                    WS_CHILD | WS_VISIBLE,
                    14,
                    12,
                    716,
                    40,
                    hwnd,
                    null_mut(),
                    h_inst,
                    null(),
                );
                if !lbl.is_null() && !ui_font.is_null() {
                    SendMessageW(lbl, WM_SETFONT, ui_font as usize, 1);
                }

                let edit = CreateWindowExW(
                    0,
                    edit_cls.as_ptr(),
                    body_w.as_ptr(),
                    WS_CHILD
                        | WS_VISIBLE
                        | WS_BORDER
                        | WS_VSCROLL
                        | WS_HSCROLL
                        | ES_MULTILINE
                        | ES_AUTOVSCROLL
                        | ES_AUTOHSCROLL
                        | ES_READONLY,
                    14,
                    58,
                    716,
                    386,
                    hwnd,
                    null_mut(),
                    h_inst,
                    null(),
                );
                if !edit.is_null() && !mono_font.is_null() {
                    SendMessageW(edit, WM_SETFONT, mono_font as usize, 1);
                }

                let specs = [
                    (ID_COPY, "Copy Anonymous Report", 14, 190, BS_DEFPUSHBUTTON),
                    (ID_OPEN_CRASH, "Open Crash Folder", 214, 150, BS_PUSHBUTTON),
                    (ID_OPEN_LOGS, "Open Logs Folder", 374, 150, BS_PUSHBUTTON),
                    (ID_CLOSE, "Close", 620, 110, BS_PUSHBUTTON),
                ];
                for (id, label, x, w, style) in specs {
                    let lbl_w = crash_ui_wide(label);
                    let btn = CreateWindowExW(
                        0,
                        btn_cls.as_ptr(),
                        lbl_w.as_ptr(),
                        WS_CHILD | WS_VISIBLE | WS_TABSTOP | style,
                        x,
                        458,
                        w,
                        32,
                        hwnd,
                        id as HMenu,
                        h_inst,
                        null(),
                    );
                    if !btn.is_null() && !ui_font.is_null() {
                        SendMessageW(btn, WM_SETFONT, ui_font as usize, 1);
                    }
                }
            }
            0
        }
        WM_COMMAND => {
            let cmd_id = w_param & 0xFFFF;
            match cmd_id {
                ID_COPY => {
                    let text_opt = window_state_slot()
                        .lock()
                        .as_ref()
                        .map(|s| s.shareable_text.clone());
                    if let Some(text) = text_opt
                        && validate_shareable_redaction(&text).is_ok()
                        && copy_text_to_clipboard(&text).is_ok()
                    {
                        // SAFETY: Updates button caption on owning window thread.
                        unsafe {
                            let btn = GetDlgItem(hwnd, ID_COPY as i32);
                            if !btn.is_null() {
                                let copied = crash_ui_wide("Copied!");
                                SetWindowTextW(btn, copied.as_ptr());
                            }
                        }
                    }
                }
                ID_OPEN_CRASH => {
                    // Release the lock first: opening a folder can run other window messages.
                    let dir = window_state_slot()
                        .lock()
                        .as_ref()
                        .map(|s| s.crash_dir.clone());
                    if let Some(dir) = dir {
                        open_url_in_browser(&dir.display().to_string());
                    }
                }
                ID_OPEN_LOGS => {
                    // Release the lock first: opening a folder can run other window messages.
                    let dir = window_state_slot()
                        .lock()
                        .as_ref()
                        .map(|s| s.log_dir.clone());
                    if let Some(dir) = dir {
                        open_url_in_browser(&dir.display().to_string());
                    }
                }
                ID_CLOSE => {
                    // SAFETY: Destroys our own crash report window on user click.
                    unsafe {
                        let _ = DestroyWindow(hwnd);
                    }
                }
                _ => {}
            }
            0
        }
        WM_DESTROY => {
            if let Some(st) = window_state_slot().lock().take() {
                // SAFETY: Deletes GDI font handles created in `WM_CREATE`.
                unsafe {
                    if st.mono_font != 0 {
                        let _ = DeleteObject(st.mono_font as *mut c_void);
                    }
                    if st.ui_font != 0 {
                        let _ = DeleteObject(st.ui_font as *mut c_void);
                    }
                }
            }
            // SAFETY: Ends the local modal crash window message loop.
            unsafe {
                PostQuitMessage(0);
            }
            0
        }
        // SAFETY: Standard Win32 default window procedure forwarding.
        _ => unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) },
    }
}

/// Show the crash window in a process of its own, so the dialog remains responsive even after OOM
/// or UI-thread corruption inside the faulted x86 game process.
///
/// The process is `rundll32.exe` with this same DLL, receiving [`CrashViewRequest`] over `stdin`.
fn launch_external_crash_viewer(request: &CrashViewRequest) -> bool {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    if validate_shareable_redaction(&request.shareable_text).is_err() {
        return false;
    }
    let fallback_dir = std::env::temp_dir().join("simoder-crashes");
    let effective_crash_dir = if write_latest_report(&request.crash_dir, &request.shareable_text) {
        request.crash_dir.clone()
    } else if write_latest_report(&fallback_dir, &request.shareable_text) {
        fallback_dir
    } else {
        return false;
    };
    let effective_request = CrashViewRequest {
        title: request.title.clone(),
        header_text: request.header_text.clone(),
        shareable_text: request.shareable_text.clone(),
        crash_dir: effective_crash_dir,
        log_dir: request.log_dir.clone(),
    };
    let (Some(dll), Ok(system), Ok(json)) = (
        crate::win32_loader::proxy_module_path(),
        crate::typescript_worker::system_directory(),
        serde_json::to_vec(&effective_request),
    ) else {
        return false;
    };
    if json.len() > MAX_CRASH_REQUEST_BYTES {
        return false;
    }

    let arguments = rundll32_arguments(&dll, "SimoderCrashReportW");
    let Ok(mut child) = std::process::Command::new(system.join("rundll32.exe"))
        .raw_arg(arguments)
        .current_dir(&system)
        .creation_flags(CREATE_NO_WINDOW)
        // Pass the request over stdin so no temp JSON file or command-line path escaping is needed.
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let Some(mut stdin) = child.stdin.take() else {
        return false;
    };
    stdin.write_all(&json).is_ok()
}

/// Show the crash window for a [`CrashViewRequest`] received over `stdin`. Entry point of the
/// detached viewer process.
/// _window: Unused rundll32 callback window.
/// _instance: Unused DLL instance.
/// _command: Unused command line; the request is received over `stdin`.
/// _show: Unused display mode.
///
/// # Safety
///
/// Standard `rundll32.exe` `EntryPointW` signature (`HWND, HINSTANCE, LPWSTR, int`).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn SimoderCrashReportW(
    _window: isize,
    _instance: isize,
    _command: *const u16,
    _show: i32,
) {
    let _ = std::panic::catch_unwind(|| {
        let mut bytes = Vec::new();
        let read_ok = std::io::stdin()
            .take((MAX_CRASH_REQUEST_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .is_ok();
        let request = if read_ok && bytes.len() <= MAX_CRASH_REQUEST_BYTES {
            serde_json::from_slice::<CrashViewRequest>(&bytes).ok()
        } else {
            None
        };
        if let Some(request) = request
            && validate_shareable_redaction(&request.shareable_text).is_ok()
        {
            run_crash_window(request);
        } else {
            let text = crash_ui_wide(
                "SimCity stopped because of an error, but its crash report viewer could not read the report.",
            );
            let title = crash_ui_wide("Simoder Crash Report");
            // SAFETY: Both strings are NUL-terminated and outlive the call.
            unsafe {
                MessageBoxW(
                    null_mut(),
                    text.as_ptr(),
                    title.as_ptr(),
                    MB_OK | MB_ICONERROR,
                );
            }
        }
    });
}

/// Display a native Win32 crash report window with copy-to-clipboard (re-validated for redaction)
/// and folder actions, falling back to `MessageBoxW` if window creation fails.
/// Returns `true` if an external Crash Handler process was launched and took over the UI.
pub(crate) fn show_crash_report_window(
    title: &str,
    shareable_text: &str,
    saved_path: Option<&Path>,
    crash_dir: &Path,
    log_dir: &Path,
) -> bool {
    let header_text = match saved_path {
        Some(p) => format!(
            "SimCity encountered a fatal native exception. Anonymous report saved to:\n{}",
            p.display()
        ),
        None => "SimCity encountered a fatal native exception. Review or copy the anonymous report below.".to_string(),
    };

    // The report can be in the fallback folder, so open the one that it is in.
    let crash_dir = saved_path.and_then(Path::parent).unwrap_or(crash_dir);
    let request = CrashViewRequest {
        title: title.to_string(),
        header_text,
        shareable_text: shareable_text.to_string(),
        crash_dir: crash_dir.to_path_buf(),
        log_dir: log_dir.to_path_buf(),
    };
    if launch_external_crash_viewer(&request) {
        return true;
    }
    run_crash_window(request);
    false
}

/// Show the crash window in this process and return when it is closed.
fn run_crash_window(request: CrashViewRequest) {
    let CrashViewRequest {
        title,
        header_text,
        shareable_text,
        crash_dir,
        log_dir,
    } = request;
    *window_state_slot().lock() = Some(ActiveCrashWindowState {
        shareable_text: shareable_text.clone(),
        crash_dir,
        log_dir,
        header_text: header_text.clone(),
        mono_font: 0,
        ui_font: 0,
    });

    let class_name = crash_ui_wide("SimoderCrashReportWindow");
    let title_w = crash_ui_wide(&title);
    // SAFETY: Registers window class, creates centered crash report window, and runs its message loop.
    unsafe {
        let h_inst = GetModuleHandleW(null());
        let wnd_cls = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: 0,
            lpfnWndProc: Some(crash_window_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: h_inst,
            hIcon: null_mut(),
            hCursor: LoadCursorW(null_mut(), IDC_ARROW as *const u16),
            hbrBackground: (COLOR_WINDOW + 1) as HBrush,
            lpszMenuName: null(),
            lpszClassName: class_name.as_ptr(),
            hIconSm: null_mut(),
        };
        let _ = RegisterClassExW(&wnd_cls);

        let win_w = 760;
        let win_h = 540;
        let scr_w = GetSystemMetrics(SM_CXSCREEN).max(win_w);
        let scr_h = GetSystemMetrics(SM_CYSCREEN).max(win_h);
        let x = (scr_w - win_w) / 2;
        let y = (scr_h - win_h) / 2;

        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST,
            class_name.as_ptr(),
            title_w.as_ptr(),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            x,
            y,
            win_w,
            win_h,
            null_mut(),
            null_mut(),
            h_inst,
            null(),
        );
        if hwnd.is_null() {
            let fallback_body = format!(
                "{header_text}\n\n{}",
                &shareable_text[..shareable_text.len().min(1200)]
            );
            let body_w = crash_ui_wide(&fallback_body);
            let _ = MessageBoxW(
                null_mut(),
                body_w.as_ptr(),
                title_w.as_ptr(),
                MB_OK | MB_ICONERROR,
            );
            *window_state_slot().lock() = None;
            return;
        }

        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = UpdateWindow(hwnd);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            // Tab, arrows and Enter move between and press the buttons.
            if IsDialogMessageW(hwnd, &msg) == 0 {
                let _ = TranslateMessage(&msg);
                let _ = DispatchMessageW(&msg);
            }
        }
    }
}
