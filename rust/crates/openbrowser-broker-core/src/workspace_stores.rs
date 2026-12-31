use crate::protocol::sha256_hex;

/// EX33: Containment check for relative paths of the editor.
pub fn validate_contained_relative_path(relative: &str) -> Result<String, String> {
    if relative.trim().is_empty() || relative.contains('\0') {
        return Err("path_traversal_save: empty or NUL path".into());
    }
    if relative.starts_with('/') || relative.starts_with('\\') {
        return Err("path_traversal_save: absolute paths are forbidden".into());
    }
    for segment in relative.split(['/', '\\']) {
        if segment == ".." {
            return Err("path_traversal_save: parent traversal '..' is forbidden".into());
        }
    }
    Ok(relative.replace('\\', "/"))
}

/// EX33: Verifies explicit write approval and optimistic concurrency hash before saving an edited file.
pub fn verify_editor_save(
    relative_path: &str,
    explicit_approval: bool,
    expected_base_sha256: &str,
    current_disk_content: &[u8],
    is_symlink_escape: bool,
) -> Result<(), String> {
    validate_contained_relative_path(relative_path)?;
    if is_symlink_escape {
        return Err("symlink_escape_save: resolved path escapes approved root".into());
    }
    if !explicit_approval {
        return Err("save_without_approval: writing project files requires write approval".into());
    }
    let actual_sha = sha256_hex(current_disk_content);
    if actual_sha != expected_base_sha256 {
        return Err(format!(
            "overwrite_external_edit: file changed externally (expected {expected_base_sha256}, actual {actual_sha})"
        ));
    }
    Ok(())
}
