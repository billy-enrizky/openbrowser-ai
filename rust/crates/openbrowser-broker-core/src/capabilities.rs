use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const MAX_RUN_PROMPT_BYTES: usize = 131_072;
pub const MAX_RUN_PROMPT_JSON_BYTES: usize = MAX_RUN_PROMPT_BYTES + 4_096;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Effort {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelCapability {
    pub id: String,
    pub name: String,
    pub provider: String,
    pub efforts: Vec<Effort>,
    pub image_support: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PermissionMode {
    pub id: String,
    pub name: String,
    pub terminal: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HarnessCapability {
    pub id: String,
    pub name: String,
    pub kind: String,
    #[serde(default = "default_true")]
    pub available: bool,
    #[serde(default)]
    pub experimental: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<Value>,
    pub models: Vec<ModelCapability>,
    pub permission_modes: Vec<PermissionMode>,
    pub supports: BTreeMap<String, bool>,
    pub rate_limits: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<Value>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProviderCapability {
    pub id: String,
    pub name: String,
    pub auth: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Selection {
    pub harness_id: String,
    pub model_id: String,
    pub effort_id: String,
    pub permission_mode: String,
    pub provider_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AtomicHarnessSwitchResult {
    pub state: String,
    pub selection: Selection,
    pub harness: HarnessCapability,
    pub model: ModelCapability,
    pub effort: Effort,
    pub permission_mode: PermissionMode,
    pub provider: ProviderCapability,
    pub stale_fields_cleared: Vec<String>,
}

/// Ordered least-privilege permission ranks. Lower rank is narrower/safer.
pub fn permission_rank(mode: &str) -> Option<u8> {
    match mode {
        "supervised" => Some(0),
        "auto-accept-edits" => Some(1),
        "auto" => Some(2),
        "full-access" => Some(3),
        _ => None,
    }
}

/// Computes the intersection of two permission modes; the result can only narrow.
pub fn intersect_permission_mode(parent: &str, requested: &str) -> Result<String, String> {
    let p_rank = permission_rank(parent)
        .ok_or_else(|| format!("unknown parent permission mode: {parent}"))?;
    let r_rank = permission_rank(requested)
        .ok_or_else(|| format!("unknown requested permission mode: {requested}"))?;
    let chosen = p_rank.min(r_rank);
    Ok(match chosen {
        0 => "supervised",
        1 => "auto-accept-edits",
        2 => "auto",
        _ => "full-access",
    }
    .to_string())
}

pub fn default_selection_for_harness(harness: &HarnessCapability) -> Result<Selection, String> {
    let model = harness
        .models
        .first()
        .ok_or_else(|| format!("Harness {} has no models", harness.id))?;
    let effort = model
        .efforts
        .first()
        .ok_or_else(|| format!("Model {} has no effort levels", model.id))?;
    let mode = harness
        .permission_modes
        .iter()
        .find(|m| m.id == "supervised")
        .or_else(|| harness.permission_modes.first())
        .ok_or_else(|| format!("Harness {} has no permission modes", harness.id))?;
    Ok(Selection {
        harness_id: harness.id.clone(),
        model_id: model.id.clone(),
        effort_id: effort.id.clone(),
        permission_mode: mode.id.clone(),
        provider_id: model.provider.clone(),
    })
}

/// Resolves an explicit (harness, model, effort, permission_mode) tuple strictly
/// against the live capability descriptor. Never invents models or efforts.
pub fn resolve_selection(
    harnesses: &[HarnessCapability],
    providers: &BTreeMap<String, ProviderCapability>,
    harness_id: &str,
    model_id: &str,
    effort_id: &str,
    permission_mode: &str,
) -> Result<AtomicHarnessSwitchResult, String> {
    let harness = harnesses
        .iter()
        .find(|h| h.id == harness_id)
        .ok_or_else(|| "unknown harness".to_string())?;
    let model = harness
        .models
        .iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| "model is not in the harness capability descriptor".to_string())?;
    let effort = model
        .efforts
        .iter()
        .find(|e| e.id == effort_id)
        .ok_or_else(|| "effort is not in the model capability descriptor".to_string())?;
    let mode = harness
        .permission_modes
        .iter()
        .find(|p| p.id == permission_mode)
        .ok_or_else(|| "permission mode is not in the harness capability descriptor".to_string())?;
    let provider = providers
        .get(&model.provider)
        .cloned()
        .unwrap_or_else(|| ProviderCapability {
            id: "none".into(),
            name: "None".into(),
            auth: serde_json::json!({
                "oauth": {"supported": false, "configured": false},
                "api_key": {"supported": false},
                "native": {"supported": false},
            }),
        });
    Ok(AtomicHarnessSwitchResult {
        state: "model_bound".into(),
        selection: Selection {
            harness_id: harness.id.clone(),
            model_id: model.id.clone(),
            effort_id: effort.id.clone(),
            permission_mode: mode.id.clone(),
            provider_id: model.provider.clone(),
        },
        harness: harness.clone(),
        model: model.clone(),
        effort: effort.clone(),
        permission_mode: mode.clone(),
        provider,
        stale_fields_cleared: vec![],
    })
}

/// EX27 / Harness switch state machine: atomically switches to `target_harness_id`,
/// preserving any field only if it is validly declared by the target harness descriptor
/// (and bounded by `permission_ceiling` if provided), otherwise replacing with target defaults
/// so no stale model, effort, auth path, or permission mode remains selectable.
pub fn atomic_switch_harness(
    harnesses: &[HarnessCapability],
    providers: &BTreeMap<String, ProviderCapability>,
    previous: Option<&Selection>,
    target_harness_id: &str,
    preferred_model: Option<&str>,
    preferred_effort: Option<&str>,
    preferred_permission: Option<&str>,
    permission_ceiling: Option<&str>,
) -> Result<AtomicHarnessSwitchResult, String> {
    let harness = harnesses
        .iter()
        .find(|h| h.id == target_harness_id)
        .ok_or_else(|| format!("unknown harness: {target_harness_id}"))?;
    let defaults = default_selection_for_harness(harness)?;
    let mut cleared = Vec::new();

    let requested_model = preferred_model.or_else(|| previous.map(|s| s.model_id.as_str()));
    let model = match requested_model.and_then(|mid| harness.models.iter().find(|m| m.id == mid)) {
        Some(m) => m.clone(),
        None => {
            if requested_model.is_some() {
                cleared.push("model_id".into());
            }
            harness
                .models
                .iter()
                .find(|m| m.id == defaults.model_id)
                .unwrap()
                .clone()
        }
    };

    let requested_effort = preferred_effort.or_else(|| previous.map(|s| s.effort_id.as_str()));
    let effort = match requested_effort.and_then(|eid| model.efforts.iter().find(|e| e.id == eid)) {
        Some(e) => e.clone(),
        None => {
            if requested_effort.is_some() {
                cleared.push("effort_id".into());
            }
            model.efforts[0].clone()
        }
    };

    let raw_perm = preferred_permission
        .or_else(|| previous.map(|s| s.permission_mode.as_str()))
        .unwrap_or(&defaults.permission_mode);
    let bounded_perm = match permission_ceiling {
        Some(ceil) => intersect_permission_mode(ceil, raw_perm)?,
        None => raw_perm.to_string(),
    };
    let mode = match harness
        .permission_modes
        .iter()
        .find(|p| p.id == bounded_perm)
    {
        Some(p) => p.clone(),
        None => {
            cleared.push("permission_mode".into());
            harness
                .permission_modes
                .iter()
                .find(|p| p.id == defaults.permission_mode)
                .unwrap()
                .clone()
        }
    };

    if let Some(prev) = previous {
        if prev.provider_id != model.provider {
            cleared.push("provider_id".into());
        }
    }

    let mut resolved = resolve_selection(
        harnesses,
        providers,
        &harness.id,
        &model.id,
        &effort.id,
        &mode.id,
    )?;
    resolved.stale_fields_cleared = cleared;
    Ok(resolved)
}

pub fn validate_run_prompt(prompt: &str) -> Result<(), String> {
    if prompt.trim().is_empty() {
        return Err("prompt is required".into());
    }
    if prompt.contains('\0') {
        return Err("prompt must not contain NUL bytes".into());
    }
    if prompt.len() > MAX_RUN_PROMPT_BYTES {
        return Err(format!(
            "prompt exceeds the {MAX_RUN_PROMPT_BYTES}-byte run budget"
        ));
    }
    let serialized = serde_json::to_string(prompt).unwrap_or_default();
    if serialized.len().saturating_sub(2) > MAX_RUN_PROMPT_JSON_BYTES {
        return Err(format!(
            "prompt exceeds the {MAX_RUN_PROMPT_JSON_BYTES}-byte serialized JSON prompt budget"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_harnesses() -> (Vec<HarnessCapability>, BTreeMap<String, ProviderCapability>) {
        let codex = HarnessCapability {
            id: "codex".into(),
            name: "Codex".into(),
            kind: "local-code-agent".into(),
            available: true,
            experimental: false,
            verification: None,
            models: vec![ModelCapability {
                id: "gpt-5.6-luna".into(),
                name: "GPT-5.6 Luna".into(),
                provider: "codex".into(),
                efforts: vec![
                    Effort { id: "low".into(), name: "Low".into() },
                    Effort { id: "xhigh".into(), name: "Extra high".into() },
                ],
                image_support: false,
            }],
            permission_modes: vec![
                PermissionMode { id: "supervised".into(), name: "Read-only".into(), terminal: "cli-read-only".into() },
                PermissionMode { id: "full-access".into(), name: "Full access".into(), terminal: "no-approval".into() },
            ],
            supports: BTreeMap::from([("agent_run".into(), true)]),
            rate_limits: BTreeMap::new(),
            execution: None,
            catalog: None,
        };
        let claude = HarnessCapability {
            id: "claude-code".into(),
            name: "Claude Code".into(),
            kind: "local-code-agent".into(),
            available: true,
            experimental: true,
            verification: None,
            models: vec![ModelCapability {
                id: "opus".into(),
                name: "Opus".into(),
                provider: "claude-code".into(),
                efforts: vec![Effort { id: "high".into(), name: "High".into() }],
                image_support: false,
            }],
            permission_modes: vec![
                PermissionMode { id: "supervised".into(), name: "Manual".into(), terminal: "cli-manual".into() },
            ],
            supports: BTreeMap::from([("agent_run".into(), true)]),
            rate_limits: BTreeMap::new(),
            execution: None,
            catalog: None,
        };
        let mut providers = BTreeMap::new();
        providers.insert("codex".into(), ProviderCapability { id: "codex".into(), name: "Codex".into(), auth: serde_json::json!({"native":{"supported":true}}) });
        providers.insert("claude-code".into(), ProviderCapability { id: "claude-code".into(), name: "Claude Code".into(), auth: serde_json::json!({"native":{"supported":true}}) });
        (vec![codex, claude], providers)
    }

    #[test]
    fn atomic_switch_replaces_stale_model_effort_and_permission() {
        let (harnesses, providers) = fixture_harnesses();
        let prev = Selection {
            harness_id: "codex".into(),
            model_id: "gpt-5.6-luna".into(),
            effort_id: "xhigh".into(),
            permission_mode: "full-access".into(),
            provider_id: "codex".into(),
        };
        let switched = atomic_switch_harness(
            &harnesses,
            &providers,
            Some(&prev),
            "claude-code",
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(switched.selection.harness_id, "claude-code");
        assert_eq!(switched.selection.model_id, "opus");
        assert_eq!(switched.selection.effort_id, "high");
        assert_eq!(switched.selection.permission_mode, "supervised");
        assert_eq!(switched.selection.provider_id, "claude-code");
        assert!(switched.stale_fields_cleared.contains(&"model_id".to_string()));
        assert!(switched.stale_fields_cleared.contains(&"effort_id".to_string()));
        assert!(switched.stale_fields_cleared.contains(&"permission_mode".to_string()));
    }

    #[test]
    fn permission_intersection_only_narrows() {
        assert_eq!(intersect_permission_mode("supervised", "full-access").unwrap(), "supervised");
        assert_eq!(intersect_permission_mode("full-access", "auto").unwrap(), "auto");
    }
}
