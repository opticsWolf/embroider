//! Checking the ONNX Runtime library, and probing it for CUDA.

use std::ffi::{CStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::ep::{ExecutionProvider, CUDA};

/// Load the ONNX Runtime library, or say what is wrong with it.
///
/// It takes the library ort would take: `ORT_DYLIB_PATH` (which the runtime
/// locator fills in), else whatever the system finds under the usual name.
///
/// The library is checked *before* ort sees it. ort 2.0.0-rc.13 panics when
/// its load fails, and marks the library as loaded all the same: every later
/// call then reads a handle that was never written. So ort must not be asked
/// to load a library that it would refuse.
///
/// Once loaded, further calls cost nothing. A failure is not remembered: ort
/// is untouched, so a corrected `ORT_DYLIB_PATH` works in the same process.
pub(crate) fn load_runtime() -> crate::error::Result<()> {
    static LOADED: OnceLock<()> = OnceLock::new();
    if LOADED.get().is_some() {
        return Ok(());
    }
    crate::diag::ensure_runtime_located();
    let named = std::env::var_os("ORT_DYLIB_PATH").filter(|v| !v.is_empty());
    let path = as_ort_resolves(named.clone().unwrap_or_else(|| system_library_name().into()));
    check_library(&path, named.is_some()).map_err(|problem| {
        anyhow::anyhow!(
            "{problem} Install a current one (`pip install -U onnxruntime`, or onnxruntime-gpu), \
             or set ORT_DYLIB_PATH to the library file of one."
        )
    })?;
    // Only the load is wanted: without `commit()` the returned builder sets
    // nothing, and ort's own defaults apply as before.
    crate::error::oe(ort::init_from(&path))?;
    let _ = LOADED.set(());
    Ok(())
}

/// The name ort gives the system's loader when no path is set.
fn system_library_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// ort tries a relative path beside the executable first.
fn as_ort_resolves(path: OsString) -> PathBuf {
    let path = PathBuf::from(path);
    if path.is_absolute() {
        return path;
    }
    let beside = std::env::current_exe().ok().and_then(|exe| Some(exe.parent()?.join(&path)));
    beside.filter(|p| p.exists()).unwrap_or(path)
}

/// Whether ort can use the library at `path`; if not, what is wrong with it.
/// `named`: the path is somebody's choice, not left to the system's search.
///
/// A usable library stays loaded, as ort is about to load the same file.
fn check_library(path: &Path, named: bool) -> Result<(), String> {
    let shown = path.display();
    let found = if named { "" } else { " It is the copy the system finds, because no other was." };
    // SAFETY: loads the library this process is about to use, and calls the
    // entry point ONNX Runtime has kept stable since 1.0.
    let version = unsafe {
        let library = libloading::Library::new(path).map_err(|err| {
            if !named {
                return "No ONNX Runtime library was found.".to_string();
            }
            let reason = std::error::Error::source(&err).map(|s| s.to_string());
            let reason = reason.unwrap_or_else(|| err.to_string());
            format!("ONNX Runtime cannot be loaded from '{shown}': {}.", reason.trim_end_matches('.'))
        })?;
        let not_one = || format!("'{shown}' is not an ONNX Runtime library.{found}");
        let base = {
            let entry: libloading::Symbol<unsafe extern "C" fn() -> *const ort::sys::OrtApiBase> =
                library.get(b"OrtGetApiBase").map_err(|_| not_one())?;
            entry()
        };
        if base.is_null() {
            return Err(not_one());
        }
        let version = CStr::from_ptr(((*base).GetVersionString)()).to_string_lossy().into_owned();
        if is_new_enough(&version) {
            std::mem::forget(library);
        }
        version
    };
    if is_new_enough(&version) {
        return Ok(());
    }
    let needed = ort::MINOR_VERSION;
    Err(format!("'{shown}' is ONNX Runtime {version}, but 1.{needed} or newer is needed.{found}"))
}

/// ort's own rule: the minor version of ONNX Runtime 1.x decides.
fn is_new_enough(version: &str) -> bool {
    let minor = version.split('.').nth(1).and_then(|minor| minor.parse::<u32>().ok());
    minor.is_some_and(|minor| minor >= ort::MINOR_VERSION)
}

/// Probe the loaded ORT library for a usable CUDA execution provider.
/// Uses the EP availability check — deliberately NOT a session-builder
/// registration probe: in ort 2.0.0-rc.13 `with_execution_providers` returns
/// `Ok` even against a CPU-only dylib, which would report CUDA on every CPU
/// box. `apply_providers` still degrades gracefully if registration fails
/// despite this probe. Probed once per loaded library.
///
/// Panic-free by contract: without a usable library the answer is "no CUDA";
/// the probe must never be the thing that kills the process.
///
/// Every open and every runtime report goes through here, so the library is
/// located and checked first.
pub fn cuda_available() -> bool {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    static PROBE: OnceLock<bool> = OnceLock::new();
    if load_runtime().is_err() {
        return false;
    }
    *PROBE.get_or_init(|| {
        catch_unwind(AssertUnwindSafe(|| {
            CUDA::default().is_available().unwrap_or(false)
        }))
        .unwrap_or(false)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_minor_version_decides() {
        let needed = ort::MINOR_VERSION;
        assert!(is_new_enough(&format!("1.{needed}.0")));
        assert!(is_new_enough(&format!("1.{}.2", needed + 1)));
        assert!(!is_new_enough(&format!("1.{}.9", needed - 1)));
        assert!(!is_new_enough("1.17.1"));
        assert!(!is_new_enough(""));
    }

    #[test]
    fn a_library_nobody_named_is_simply_not_found() {
        let gone = Path::new("no-such-onnxruntime-library");
        assert_eq!(check_library(gone, false).unwrap_err(), "No ONNX Runtime library was found.");
        let named = check_library(gone, true).unwrap_err();
        assert!(named.contains("cannot be loaded from 'no-such-onnxruntime-library'"), "{named}");
    }
}
