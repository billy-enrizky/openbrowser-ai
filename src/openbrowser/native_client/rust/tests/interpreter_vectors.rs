//! CPython-computed vectors for the documented Python subset.
//!
//! The vectors are tracked beside the fixtures so a clean checkout and CI run
//! them. A missing file is a failure, never a skip.

use std::path::PathBuf;

use openbrowser_native_client::interp::{py_repr, ExecError, Interp};
use serde_json::Value;

fn vectors_path() -> PathBuf {
    if let Ok(path) = std::env::var("OPENBROWSER_M2_VECTORS") {
        return PathBuf::from(path);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/native_programs/vectors/interpreter.json")
}

#[test]
fn cpython_expression_and_program_vectors() {
    let path = vectors_path();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "tracked interpreter vectors missing at {}: {error}",
            path.display()
        )
    });
    let vectors: Value = serde_json::from_str(&text).expect("vectors json");
    let mut failures = Vec::new();
    for case in vectors["expressions"].as_array().expect("expressions") {
        let source = case["source"].as_str().expect("source");
        let expected = case["expected_repr"].as_str().expect("expected");
        let mut interp = Interp::new();
        match interp.eval_source(source) {
            Ok(value) => {
                let actual = py_repr(&value);
                if actual != expected {
                    failures.push(format!("{source} => {actual}, expected {expected}"));
                }
            }
            Err(ExecError::Py(error)) => failures.push(format!(
                "{source} raised {}: {}",
                error.class, error.message
            )),
            Err(ExecError::Unsupported(reason)) => {
                failures.push(format!("{source} unsupported: {reason}"))
            }
        }
    }
    for case in vectors["programs"].as_array().expect("programs") {
        let name = case["name"].as_str().expect("name");
        let source = case["source"].as_str().expect("source");
        let result_name = case["result_name"].as_str().expect("result_name");
        let expected = case["expected_repr"].as_str().expect("expected");
        let mut interp = Interp::new();
        match interp.run_module(source, name) {
            Ok(_) => match interp.lookup(result_name) {
                Some(value) => {
                    let actual = py_repr(&value);
                    if actual != expected {
                        failures.push(format!(
                            "{name}:{result_name} => {actual}, expected {expected}"
                        ));
                    }
                }
                None => failures.push(format!("{name}: missing result {result_name}")),
            },
            Err(ExecError::Py(error)) => {
                failures.push(format!("{name} raised {}: {}", error.class, error.message))
            }
            Err(ExecError::Unsupported(reason)) => {
                failures.push(format!("{name} unsupported: {reason}"))
            }
        }
    }
    assert!(
        failures.is_empty(),
        "vector mismatches:\n{}",
        failures.join("\n")
    );
}
