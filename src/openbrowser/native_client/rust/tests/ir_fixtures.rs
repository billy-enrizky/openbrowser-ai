use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use openbrowser_native_client::canonical::{canonical_json, canonical_sha256};
use openbrowser_native_client::ir::{program_template_sha256, recognize_program};
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/native_programs")
}

#[test]
fn program_fixture_hashes_match_the_manifest() {
    let root = fixtures();
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("manifest.json")).expect("manifest"),
    )
    .expect("parse manifest");
    let entries = manifest["entries"].as_array().expect("entries");
    assert_eq!(entries.len(), 18);
    let mut per_program: HashMap<String, HashSet<String>> = HashMap::new();
    for entry in entries {
        let relative = entry["path"].as_str().expect("path");
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative);
        let source = std::fs::read_to_string(&path).expect("fixture");
        let program = recognize_program(&source)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert_eq!(
            program.sha256,
            entry["raw_sha256"].as_str().unwrap(),
            "{}",
            path.display()
        );
        let template = program_template_sha256(&program.ir);
        assert_eq!(
            template,
            entry["template_sha256"].as_str().unwrap(),
            "{}",
            path.display()
        );
        per_program
            .entry(entry["program"].as_str().unwrap().to_string())
            .or_default()
            .insert(template);
    }
    assert_eq!(per_program.len(), 6);
    for (program, hashes) in &per_program {
        assert_eq!(hashes.len(), 1, "variant hashes differ for {program}");
    }
    let distinct: HashSet<&String> = per_program.values().flat_map(|set| set.iter()).collect();
    assert_eq!(distinct.len(), 6);
}

#[test]
fn node_fixtures_are_canonical_bytes() {
    let root = fixtures().join("nodes");
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("manifest.json")).expect("nodes manifest"),
    )
    .expect("parse nodes manifest");
    let nodes = manifest["nodes"].as_array().expect("nodes");
    assert!(nodes.len() >= 35, "node fixtures: {}", nodes.len());
    for node in nodes {
        let path = root.join(node["path"].as_str().unwrap().rsplit('/').next().unwrap());
        let text = std::fs::read_to_string(&path).expect("node fixture");
        let parsed: Value = serde_json::from_str(&text).expect("parse node");
        assert_eq!(canonical_json(&parsed), text, "{}", path.display());
        assert_eq!(canonical_sha256(&parsed), node["sha256"].as_str().unwrap());
    }
    let float_text = std::fs::read_to_string(root.join("const_float.json")).expect("float node");
    assert!(float_text.contains("1e+20"), "{float_text}");
}
