use std::path::PathBuf;

use openbrowser_native_client::canonical::python_float_repr;

#[test]
fn matches_python_float_repr_vectors() {
    let path = PathBuf::from(
        "/Users/billy/Documents/openbrowser-production/local_docs/benchmark_supervision/native-runtime/m2-float-vectors.json",
    );
    if !path.exists() {
        eprintln!("float vector file absent; skipping");
        return;
    }
    let data: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read vectors"))
            .expect("parse vectors");
    let mut checked = 0;
    for vector in data["vectors"].as_array().expect("vectors array") {
        let value = vector["value"].as_f64().expect("value");
        let expected = vector["repr"].as_str().expect("repr");
        assert_eq!(python_float_repr(value), expected, "value {value:?}");
        checked += 1;
    }
    assert!(checked >= 100, "checked {checked}");
}
