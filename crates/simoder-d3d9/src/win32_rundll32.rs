#![forbid(unsafe_code)]

//! Shared `rundll32.exe` argument formatting and `CrashViewRequest` IPC payload for detached
//! out-of-process Windows helpers (`SimoderTypeScriptCompilerW` and `SimoderCrashReportW`).

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use simoder_formats::{reject_reparse_or_symlink, write_atomic};

/// Maximum serialized [`CrashViewRequest`] payload accepted over `stdin` (256 KiB).
pub(crate) const MAX_CRASH_REQUEST_BYTES: usize = 256 * 1024;

/// Everything the crash window shows, handed to the viewer process over `stdin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CrashViewRequest {
    pub(crate) title: String,
    pub(crate) header_text: String,
    pub(crate) shareable_text: String,
    pub(crate) crash_dir: PathBuf,
    pub(crate) log_dir: PathBuf,
}

/// Format the `rundll32.exe` argument string `"<dll>",<entry_w>`.
pub(crate) fn rundll32_arguments(dll: &Path, entry_w: &str) -> OsString {
    let mut args = OsString::from("\"");
    args.push(dll);
    args.push("\",");
    args.push(entry_w);
    args
}

/// Persist `crash-report-latest.txt` safely into `dir`, rejecting symlinks/reparse points.
pub(crate) fn write_latest_report(dir: &Path, shareable_text: &str) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    if reject_reparse_or_symlink(dir).is_err() {
        return false;
    }
    let report_path = dir.join("crash-report-latest.txt");
    if report_path.exists() && reject_reparse_or_symlink(&report_path).is_err() {
        return false;
    }
    write_atomic(&report_path, shareable_text.as_bytes()).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rundll32_arguments_quotes_dll_path_with_spaces_and_commas() {
        let args = rundll32_arguments(
            Path::new(r"C:\My, Games\SimCity 2013\d3d9.dll"),
            "SimoderCrashReportW",
        );
        assert_eq!(
            args.to_string_lossy(),
            r#""C:\My, Games\SimCity 2013\d3d9.dll",SimoderCrashReportW"#
        );
    }

    #[test]
    fn crash_view_request_rejects_unknown_fields_and_round_trips() {
        let req = CrashViewRequest {
            title: "Simoder Crash Report".to_string(),
            header_text: "Header".to_string(),
            shareable_text: "Report body".to_string(),
            crash_dir: PathBuf::from(r"C:\Games\SimCity\crashes"),
            log_dir: PathBuf::from(r"C:\Games\SimCity\logs"),
        };
        let json = serde_json::to_vec(&req).expect("serialize CrashViewRequest");
        assert!(json.len() <= MAX_CRASH_REQUEST_BYTES);
        let parsed: CrashViewRequest =
            serde_json::from_slice(&json).expect("deserialize CrashViewRequest");
        assert_eq!(parsed, req);

        let with_extra = r#"{
            "title": "t",
            "header_text": "h",
            "shareable_text": "s",
            "crash_dir": "c",
            "log_dir": "l",
            "extra": true
        }"#;
        assert!(serde_json::from_str::<CrashViewRequest>(with_extra).is_err());
    }

    #[test]
    fn write_latest_report_writes_atomically_and_rejects_file_as_dir() {
        let temp = tempfile::tempdir().expect("tempdir");
        let crash_dir = temp.path().join("crashes");
        assert!(write_latest_report(&crash_dir, "anonymous report"));
        assert_eq!(
            std::fs::read_to_string(crash_dir.join("crash-report-latest.txt")).unwrap(),
            "anonymous report"
        );

        let file_not_dir = temp.path().join("not-a-dir");
        std::fs::write(&file_not_dir, b"x").unwrap();
        assert!(!write_latest_report(&file_not_dir, "anonymous report"));
    }
}
