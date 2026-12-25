//! An ONNX Runtime that cannot be used is reported, not panicked over.
//! One test: the library and `ORT_DYLIB_PATH` belong to the whole process.

use std::path::{Path, PathBuf};
use std::process::Command;

use embroider::{configure_runtime, runtime_report, DeviceReq, Precision, Reranker};

/// A library that says it is ONNX Runtime `@VERSION@` and can do nothing.
const STUB: &str = r#"
use std::ffi::{c_char, c_void};
#[repr(C)]
pub struct Base {
    get_api: extern "system" fn(u32) -> *const c_void,
    get_version_string: extern "system" fn() -> *const c_char,
}
extern "system" fn get_api(_: u32) -> *const c_void { std::ptr::null() }
extern "system" fn version() -> *const c_char { c"@VERSION@".as_ptr() }
static BASE: Base = Base { get_api, get_version_string: version };
#[no_mangle]
pub extern "system" fn OrtGetApiBase() -> *const Base { &BASE }
"#;

fn stub(dir: &Path, version: &str) -> PathBuf {
    let dir = dir.join(version);
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("stub.rs");
    std::fs::write(&source, STUB.replace("@VERSION@", version)).unwrap();
    let library = dir.join(format!("onnxruntime{}", std::env::consts::DLL_SUFFIX));
    let built = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
        .args(["--edition", "2021", "--crate-type", "cdylib", "--crate-name", "onnxruntime", "-o"])
        .arg(&library)
        .arg(&source)
        .output()
        .expect("cannot run rustc");
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    library
}

fn open_error() -> String {
    // Fails before any download: the id does not exist.
    Reranker::open("nobody/nothing", None, None, DeviceReq::Cpu, None, Precision::Fp32, false)
        .err()
        .expect("nothing can open")
        .to_string()
}

#[test]
fn an_unusable_library_is_an_error_and_can_be_corrected() {
    let dir = std::env::temp_dir().join(format!("embroider-runtime-{}", std::process::id()));
    let old = stub(&dir, "1.17.1");
    let report = configure_runtime(old.to_str(), &[]).unwrap();
    let problem = report["ort_problem"].as_str().expect("a problem").to_string();
    assert!(problem.contains("1.17.1") && problem.contains("or newer is needed"), "{problem}");
    assert!(problem.contains(old.to_str().unwrap()), "it names the file: {problem}");
    assert_eq!(report["cuda_usable"], false);
    assert_eq!(open_error(), problem, "an open says the same");

    let text = dir.join("text.dll");
    std::fs::write(&text, "not a library").unwrap();
    let report = configure_runtime(text.to_str(), &[]).unwrap();
    let problem = report["ort_problem"].as_str().expect("a problem");
    assert!(problem.contains("cannot be loaded") && problem.contains("text.dll"), "{problem}");

    let usable = stub(&dir, "1.28.0");
    configure_runtime(usable.to_str(), &[]).unwrap();
    assert!(runtime_report()["ort_problem"].is_null(), "a corrected path works in the same process");
    // The library stays loaded, so Windows keeps its file.
    std::fs::remove_dir_all(&dir).ok();
}
