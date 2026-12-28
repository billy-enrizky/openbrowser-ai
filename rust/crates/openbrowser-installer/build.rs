use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=OPENBROWSER_EMBED_BROKER");
    println!("cargo:rerun-if-env-changed=OPENBROWSER_EMBED_NATIVE_HOST");
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    for (env_name, file_name) in [
        ("OPENBROWSER_EMBED_BROKER", "openbrowser-broker.bin"),
        (
            "OPENBROWSER_EMBED_NATIVE_HOST",
            "openbrowser-native-host.bin",
        ),
    ] {
        let target = out.join(file_name);
        match env::var(env_name) {
            Ok(path) if !path.trim().is_empty() => {
                let bytes = fs::read(path.trim())
                    .unwrap_or_else(|e| panic!("failed to read {path} from {env_name}: {e}"));
                fs::write(&target, bytes).expect("write embedded binary");
            }
            _ => {
                fs::write(&target, b"").expect("write empty embedded binary");
            }
        }
    }
}
