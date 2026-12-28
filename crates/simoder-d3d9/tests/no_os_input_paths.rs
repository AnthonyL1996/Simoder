#![forbid(unsafe_code)]

//! Static audit guard: the shipped host must never synthesize input, activate or focus a window,
//! capture the desktop, or drive the game through window messages.
//!
//! The only permitted occurrences are the documented non-automation exceptions:
//!
//! * `ShowWindow` / `SendMessageW` in `win32_crash.rs` and `win32_crash_ui.rs` (crash-handler UI,
//!   never reachable from a game operation);
//! * the private `WM_APP_SIMODER_SYNC` wake-up (`PostMessageW`) and the developer-overlay drag
//!   hit-test (`WM_MOUSE*`, `WM_LBUTTON*`, `SetCapture`/`ReleaseCapture`) in
//!   `win32_window_dispatch.rs`; the overlay consumes real player input and never injects any;
//! * `SetWindowPos` (`SWP_NOZORDER | SWP_NOACTIVATE`, Simoder's own app-window overlay),
//!   `GetCursorPos` and `GetAsyncKeyState` (read-only queries) in `win32_window_dispatch.rs`.
//!
//! Every other source file must stay free of these APIs. Running on both targets keeps the x86
//! production build and the host build on the same audited source set.

use std::path::{Path, PathBuf};

/// One audited token and the only source files (relative to `src/`) allowed to contain it.
struct TokenPolicy {
    token: &'static str,
    allowed: &'static [&'static str],
}

const POLICY: &[TokenPolicy] = &[
    // Input injection and cursor movement: never allowed anywhere in the host.
    TokenPolicy {
        token: "SetForegroundWindow(",
        allowed: &[],
    },
    TokenPolicy {
        token: "SetActiveWindow(",
        allowed: &[],
    },
    TokenPolicy {
        token: "SendInput(",
        allowed: &[],
    },
    TokenPolicy {
        token: "mouse_event(",
        allowed: &[],
    },
    TokenPolicy {
        token: "keybd_event(",
        allowed: &[],
    },
    TokenPolicy {
        token: "SetCursorPos(",
        allowed: &[],
    },
    TokenPolicy {
        token: "BlockInput(",
        allowed: &[],
    },
    TokenPolicy {
        token: "ClipCursor(",
        allowed: &[],
    },
    TokenPolicy {
        token: "AttachThreadInput(",
        allowed: &[],
    },
    TokenPolicy {
        token: "SwitchToThisWindow(",
        allowed: &[],
    },
    TokenPolicy {
        token: "BringWindowToTop(",
        allowed: &[],
    },
    TokenPolicy {
        token: "FlashWindow",
        allowed: &[],
    },
    TokenPolicy {
        token: "SetFocus(",
        allowed: &[],
    },
    TokenPolicy {
        token: "SetWindowsHookEx(",
        allowed: &[],
    },
    // Desktop capture: never allowed anywhere in the host.
    TokenPolicy {
        token: "BitBlt(",
        allowed: &[],
    },
    TokenPolicy {
        token: "PrintWindow(",
        allowed: &[],
    },
    TokenPolicy {
        token: "GetDC(",
        allowed: &[],
    },
    TokenPolicy {
        token: "GetWindowDC(",
        allowed: &[],
    },
    TokenPolicy {
        token: "CreateDCW(",
        allowed: &[],
    },
    TokenPolicy {
        token: "CreateCompatibleDC(",
        allowed: &[],
    },
    // Keyboard messages are never handled or posted by the host.
    TokenPolicy {
        token: "WM_KEY",
        allowed: &[],
    },
    TokenPolicy {
        token: "WM_SYSKEY",
        allowed: &[],
    },
    TokenPolicy {
        token: "WM_CHAR",
        allowed: &[],
    },
    TokenPolicy {
        token: "SendMessageA(",
        allowed: &[],
    },
    TokenPolicy {
        token: "PostMessageA(",
        allowed: &[],
    },
    // Crash-handler UI only (not reachable from automation).
    TokenPolicy {
        token: "ShowWindow(",
        allowed: &["win32_crash.rs", "win32_crash_ui.rs"],
    },
    TokenPolicy {
        token: "SendMessageW(",
        allowed: &["win32_crash_ui.rs"],
    },
    // Private wake-up and developer-overlay drag handling only.
    TokenPolicy {
        token: "PostMessageW(",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "WM_MOUSE",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "WM_LBUTTON",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "WM_RBUTTON",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "WM_APP",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "SetCapture(",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "ReleaseCapture(",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "SetWindowPos(",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "GetCursorPos(",
        allowed: &["win32_window_dispatch.rs"],
    },
    TokenPolicy {
        token: "GetAsyncKeyState(",
        allowed: &["win32_window_dispatch.rs"],
    },
];

/// Collect every Rust, C, and header source below `directory` with a `/`-normalized path relative
/// to `root`.
fn host_sources(root: &Path, directory: &Path, out: &mut Vec<(String, PathBuf)>) {
    for entry in std::fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("read {}: {error}", directory.display()))
    {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            host_sources(root, &path, out);
        } else if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| matches!(extension, "rs" | "c" | "h"))
        {
            let relative = path
                .strip_prefix(root)
                .expect("source lives under src")
                .to_string_lossy()
                .replace('\\', "/");
            out.push((relative, path));
        }
    }
}

/// Every Rust, C, and header source file is free of forbidden input/activation/desktop-capture
/// APIs; the documented crash-handler and developer-overlay exceptions are the only allowed
/// occurrences.
#[test]
fn host_sources_have_no_os_input_activation_or_desktop_capture_path() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut sources = Vec::new();
    host_sources(&src, &src, &mut sources);
    assert!(
        !sources.is_empty(),
        "no host sources under {}",
        src.display()
    );
    assert!(
        sources.iter().any(|(relative, _)| relative.ends_with(".c")),
        "expected C adapter sources under {} to be scanned",
        src.display()
    );
    for (relative, path) in &sources {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        for policy in POLICY {
            if text.contains(policy.token) {
                assert!(
                    policy.allowed.contains(&relative.as_str()),
                    "{relative} contains the audited API {} outside its allowed files {:?}",
                    policy.token,
                    policy.allowed
                );
            }
        }
    }
}

/// The workload path files never reference the crash-handler UI or the developer-overlay drag
/// state, so those exceptions stay outside automation.
#[test]
fn automation_paths_do_not_reference_crash_or_overlay_window_handling() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for relative in [
        "game_operations.rs",
        "game_operations/interaction/mod.rs",
        "game_operations/interaction/types.rs",
        "game_operations/interaction/postcondition.rs",
        "win32_game_operations.rs",
        "game_operation_router.js",
    ] {
        let path = src.join(relative);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        for forbidden in ["win32_crash", "win32_crash_ui", "dev_ui_overlay_state"] {
            assert!(
                !text.contains(forbidden),
                "{relative} must not reference {forbidden}"
            );
        }
    }
}
