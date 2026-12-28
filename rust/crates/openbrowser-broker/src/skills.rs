//! Links the skills that ship with OpenBrowser into the skill folders of the agents.

use crate::platform::{self, RealPath};
use crate::store::{ensure_private_dir, now_ms, read_versioned, write_versioned};
use openbrowser_broker_core::protocol::sha256_hex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// The setting that fixes the expected content, and its two older names.
const PIN_SETTINGS: [&str; 3] = [
    "OPENBROWSER_SKILLS_SHA256",
    "OPENBROWSER_SKILL_SOURCE_SHA256",
    "OPENBROWSER_SKILLS_EXPECTED_SHA256",
];
const LINK_NAME: &str = "openbrowser";
const FOREIGN_LINK: &str = "symlink is not owned by OpenBrowser";
const FOREIGN_FILE: &str = "target exists and is not a symlink";

pub fn pinned_digest(setting: impl Fn(&str) -> Option<String>) -> Option<String> {
    let value = PIN_SETTINGS.iter().find_map(|name| setting(name))?;
    Some(value.trim().to_ascii_lowercase())
}

pub struct SkillInstaller {
    source: PathBuf,
    receipts: PathBuf,
    roots: Vec<PathBuf>,
    pin: Option<String>,
}

/// What stands where the link belongs.
enum Place {
    Free,
    Current,
    /// A link that OpenBrowser made earlier, so it may be replaced.
    Outdated(PathBuf),
    ForeignLink(PathBuf),
    ForeignFile,
}

impl SkillInstaller {
    pub fn new(
        source: PathBuf,
        receipts: PathBuf,
        roots: Vec<PathBuf>,
        pin: Option<String>,
    ) -> Self {
        Self {
            source: source.real_path().unwrap_or(source),
            receipts,
            roots,
            pin,
        }
    }

    pub fn inventory(&self) -> Value {
        let skills = self.skills();
        let digest = folder_digest(&self.source);
        let matches = self.pin.as_ref().map(|pin| *pin == digest);
        let complete = !skills.is_empty() && skills.iter().all(|skill| skill["valid"] == true);
        let owned = self.owned_links();
        let targets: Vec<Value> = self
            .roots
            .iter()
            .map(|root| {
                let target = root.join(LINK_NAME);
                let place = self.place(&target, &owned);
                let link = match &place {
                    Place::Outdated(link) | Place::ForeignLink(link) => Some(link.clone()),
                    Place::Current => fs::read_link(&target).ok(),
                    Place::Free | Place::ForeignFile => None,
                };
                json!({
                    "root": root.to_string_lossy(),
                    "target": target.to_string_lossy(),
                    "root_exists": root.is_dir(),
                    "exists": !matches!(place, Place::Free),
                    "symlink": link.map(|link| link.to_string_lossy().into_owned()),
                    "current": matches!(place, Place::Current),
                    "conflict": match place {
                        Place::ForeignLink(_) => Some(FOREIGN_LINK),
                        Place::ForeignFile => Some(FOREIGN_FILE),
                        _ => None,
                    },
                })
            })
            .collect();
        json!({
            "source": self.source.to_string_lossy(),
            "version": self.version(),
            "sha256": digest,
            "pinned": self.pin.is_some(),
            "expected_sha256": self.pin,
            "digest_matches": matches,
            "valid": complete && matches != Some(false),
            "targets": targets,
            "skills": skills,
        })
    }

    pub fn install(&self) -> Result<Value, String> {
        let inventory = self.inventory();
        if inventory["digest_matches"] == false {
            return Err("the skill files do not match the pinned digest".into());
        }
        if inventory["valid"] != true {
            return Err("the skill files are missing or have no name and description".into());
        }
        let owned = self.owned_links();
        let mut results = Vec::new();
        for root in &self.roots {
            let target = root.join(LINK_NAME);
            let source = self.source.to_string_lossy();
            let (status, reason, link) = if !root.parent().is_none_or(Path::exists) {
                let reason = "parent directory does not exist";
                ("skipped", Some(reason), None)
            } else {
                match self.place(&target, &owned) {
                    Place::Current => ("current", None, Some(source.into_owned())),
                    Place::ForeignFile => ("conflict", Some(FOREIGN_FILE), None),
                    Place::ForeignLink(link) => {
                        let link = link.to_string_lossy().into_owned();
                        ("conflict", Some(FOREIGN_LINK), Some(link))
                    }
                    Place::Free | Place::Outdated(_) => {
                        self.link(root, &target).map_err(|e| {
                            format!("skills were not linked into {}: {e}", root.display())
                        })?;
                        ("linked", None, Some(source.into_owned()))
                    }
                }
            };
            let mut result = json!({
                "root": root.to_string_lossy(), "target": target.to_string_lossy(), "status": status,
            });
            if let Some(reason) = reason {
                result["reason"] = json!(reason);
            }
            if let Some(link) = link {
                result["link"] = json!(link);
            }
            results.push(result);
        }
        ensure_private_dir(&self.receipts)?;
        let now = now_ms();
        let path = self.receipts.join(format!("skills-install-{now}.json"));
        let mut receipt = inventory;
        receipt["generated_at_ms"] = json!(now);
        receipt["targets"] = json!(results);
        receipt["receipt_path"] = json!(path.to_string_lossy());
        write_versioned(&path, &receipt)?;
        Ok(receipt)
    }

    /// Installs at start when a link is missing or outdated.
    pub fn ensure_installed(&self) -> Option<Value> {
        let owned = self.owned_links();
        let needed = self.roots.iter().any(|root| {
            let place = self.place(&root.join(LINK_NAME), &owned);
            root.parent().is_none_or(Path::exists)
                && matches!(place, Place::Free | Place::Outdated(_))
        });
        needed.then(|| self.install().ok()).flatten()
    }

    fn link(&self, root: &Path, target: &Path) -> std::io::Result<()> {
        fs::create_dir_all(root)?;
        let new = root.join(format!(".{LINK_NAME}.tmp-{}", std::process::id()));
        if fs::symlink_metadata(&new).is_ok() {
            fs::remove_file(&new).or_else(|_| fs::remove_dir(&new))?;
        }
        platform::link_dir(&self.source, &new)?;
        platform::replace_link(&new, target)
    }

    fn skills(&self) -> Vec<Value> {
        let entries = fs::read_dir(&self.source).into_iter().flatten().flatten();
        let mut folders: Vec<PathBuf> = entries.map(|entry| entry.path()).collect();
        folders.sort();
        let read = |folder: &PathBuf| {
            let bytes = fs::read(folder.join("SKILL.md")).ok()?;
            let text = String::from_utf8_lossy(&bytes);
            let name = header_value(&text, "name");
            let described = header_value(&text, "description").is_some();
            let valid = name.is_some() && described;
            let folder_name = folder.file_name()?.to_string_lossy();
            Some(json!({
                "path": format!("{folder_name}/SKILL.md"),
                "source_path": folder.to_string_lossy(),
                "name": name,
                "sha256": sha256_hex(&bytes),
                "has_description": described,
                "valid": valid,
            }))
        };
        folders.iter().filter_map(read).collect()
    }

    /// The version of the plugin that the skills belong to.
    fn version(&self) -> String {
        let plugin = self.source.parent().unwrap_or(&self.source);
        fs::read(plugin.join(".claude-plugin").join("plugin.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .and_then(|plugin| plugin["version"].as_str().map(str::to_string))
            .unwrap_or_else(|| "unknown".into())
    }

    fn place(&self, target: &Path, owned: &BTreeSet<(PathBuf, PathBuf)>) -> Place {
        let Ok(found) = fs::symlink_metadata(target) else {
            return Place::Free;
        };
        let link = match fs::read_link(target) {
            Ok(link) if found.is_symlink() => link,
            _ => return Place::ForeignFile,
        };
        let destination = destination(target, &link);
        if destination == self.source {
            Place::Current
        } else if owned.contains(&(target.to_path_buf(), destination)) {
            Place::Outdated(link)
        } else {
            Place::ForeignLink(link)
        }
    }

    /// Every link that an earlier receipt names, as its place and its destination.
    fn owned_links(&self) -> BTreeSet<(PathBuf, PathBuf)> {
        let mut owned = BTreeSet::new();
        for entry in fs::read_dir(&self.receipts).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("skills-install-") || !name.ends_with(".json") {
                continue;
            }
            let Ok((_, Some(receipt))) = read_versioned(&entry.path()) else {
                continue;
            };
            for made in receipt["targets"].as_array().into_iter().flatten() {
                let link = made["link"].as_str().or(receipt["source"].as_str());
                let (Some("linked" | "current"), Some(target), Some(link)) =
                    (made["status"].as_str(), made["target"].as_str(), link)
                else {
                    continue;
                };
                let target = PathBuf::from(target);
                let destination = destination(&target, Path::new(link));
                owned.insert((target, destination));
            }
        }
        owned
    }
}

/// Where a link leads. A folder that is gone keeps the path that was written.
fn destination(target: &Path, link: &Path) -> PathBuf {
    let path = target.parent().unwrap_or(target).join(link);
    path.real_path().unwrap_or(path)
}

/// A value in the header of a skill file.
pub fn header_value(text: &str, key: &str) -> Option<String> {
    let header = text.strip_prefix("---")?.split_once("\n---")?.0;
    let mut lines = header.lines();
    let value = lines.find_map(|line| line.strip_prefix(key)?.strip_prefix(':'))?;
    let value = value.trim().trim_matches('"');
    (!value.is_empty()).then(|| value.to_string())
}

/// One digest over the names and contents of all files, so any added or changed file shows.
fn folder_digest(root: &Path) -> String {
    let mut files = Vec::new();
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
            match entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                true => folders.push(entry.path()),
                false => files.push(entry.path()),
            }
        }
    }
    files.sort();
    let mut digest = Sha256::new();
    for file in files {
        let name: Vec<_> = file
            .strip_prefix(root)
            .unwrap_or(&file)
            .components()
            .map(|part| part.as_os_str().to_string_lossy())
            .collect();
        digest.update(name.join("/"));
        digest.update(b"\0");
        // What cannot be read, such as a link to a folder, still counts by its name.
        digest.update(fs::read(&file).unwrap_or_default());
        digest.update(b"\0");
    }
    format!("{:x}", digest.finalize())
}

#[cfg(test)]
#[path = "skills_tests.rs"]
mod tests;
