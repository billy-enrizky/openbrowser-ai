fn main() {
    println!("cargo:rerun-if-env-changed=OPENBROWSER_BUILD_VERSION");
    let version = std::env::var("OPENBROWSER_BUILD_VERSION").unwrap_or_default();
    if !version.is_empty() {
        println!("cargo:rustc-env=OPENBROWSER_BUILD_VERSION={version}");
    }
}
