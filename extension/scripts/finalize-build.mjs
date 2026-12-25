import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const dist = resolve(root, "dist");
const packageJson = JSON.parse(readFileSync(resolve(root, "package.json"), "utf8"));
const manifest = JSON.parse(readFileSync(resolve(root, "manifest.json"), "utf8"));
if (manifest.version !== packageJson.version) {
  throw new Error(`manifest version ${manifest.version} does not match package version ${packageJson.version}`);
}
if (!existsSync(dist)) throw new Error("dist is missing");
writeFileSync(resolve(dist, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
mkdirSync(resolve(dist, "icons"), { recursive: true });
cpSync(resolve(root, "icons"), resolve(dist, "icons"), { recursive: true });
const wasmSource = resolve(root, "..", "rust", "target", "wasm32-unknown-unknown", "release", "openbrowser_wasm.wasm");
if (!existsSync(wasmSource)) {
  throw new Error(`Rust WASM core missing at ${wasmSource}; build openbrowser-wasm for wasm32-unknown-unknown first`);
}
mkdirSync(resolve(dist, "assets"), { recursive: true });
cpSync(wasmSource, resolve(dist, "assets", "openbrowser_core.wasm"));
console.log(`extension package staged at ${dist} (with Rust openbrowser_core.wasm)`);
