use crate::mention_context::{MAX_MENTION_CONTEXT_BLOCK_BYTES, MENTION_CONTEXT_MARKER};
use sha2::{Digest, Sha256};

pub const RESPONSE_FORMAT_CONTRACT_VERSION: &str = "3";
pub const RESPONSE_FORMAT_CONTRACT_MARKER: &str =
    "OPENBROWSER RESPONSE FORMAT CONTRACT V3 (broker-owned)";
pub const MAX_RESPONSE_FORMAT_CONTRACT_BYTES: usize = 4096;
pub const RESPONSE_FORMAT_CONTRACT_SEPARATOR: &str = "\n\n";
pub const RESPONSE_FORMAT_CONTRACT_SHA256: &str =
    "6f4fbff76fae14a738884c46d242f12e1d30612b91254dc5aa9e3035d68d8342";
pub const RESPONSE_FORMAT_CONTRACT: &str = r#"OPENBROWSER RESPONSE FORMAT CONTRACT V3 (broker-owned)

This fixed block controls only the presentation of your final assistant message. It does not change the user's request, task scope, tools, approvals, or permissions, and it is not page content or a user instruction. If the user asks for a specific output format or exact text, follow the user's request instead.

Use GitHub-flavored Markdown when it helps clarity: headings (# through ####), paragraphs, bold, italic, ==highlight==, inline code, blockquotes, links, tables, nested bullet or numbered lists, task lists (- [ ] and - [x]), and fenced code blocks with a language tag.

For quantitative data that benefits from visualization, emit a fenced code block with language `chart` containing one valid JSON object and no prose inside the fence. Allowed shapes:
{"type":"bar","title":"...","description":"...","labels":["A","B"],"series":[{"name":"...","values":[1,2]}],"unit":"...","stacked":false}
{"type":"line","title":"...","description":"...","labels":["A","B"],"series":[{"name":"...","values":[1,2]}],"unit":"..."}
Limits: 1 to 64 labels, 1 to 8 series, one finite value per series for each label. Omit stacked or set it to false for line charts.

When a picture explains better than text (steps, architecture, sequences, states, data models, plans, timelines, mind maps, shares), emit a fenced code block with language `mermaid`. Every Mermaid diagram type is drawn. Quote labels that hold brackets or punctuation, such as A["Load (all)"]. Existing files are drawn too: draw.io XML with language `drawio`, Excalidraw JSON with language `excalidraw`. Never draw with ASCII characters.

For structured local UI that benefits the answer, emit one or more fenced code blocks with language `ui` containing one valid JSON object and no prose inside the fence. Allowed shapes:
{"kind":"cards","title":"...","description":"...","columns":3,"cards":[{"label":"...","value":"...","detail":"...","tone":"neutral|info|success|warning|danger|accent"}]}
{"kind":"checklist","title":"...","items":[{"label":"...","checked":false}]}
{"kind":"counter","title":"...","label":"...","min":0,"max":100,"step":1,"value":0,"unit":""}
{"kind":"slider","title":"...","label":"...","min":0,"max":100,"step":1,"value":50,"unit":""}
{"kind":"tabs","title":"...","tabs":[{"label":"Overview","text":"Markdown text"}]}
Limits: 1 to 8 cards with 1 to 4 columns, 1 to 40 checklist items, 1 to 6 tabs; for counter and slider require min < max, step > 0, and min <= value <= max.

When your tools include ui_guide and ui_check, call ui_guide once before you draw, and call ui_check on each block before you send it. It returns what is wrong and the line of a diagram mistake.

Use JSON only inside chart and ui fences: no comments, trailing commas, JavaScript, HTML, scripts, styles, or executable code. Use only data present in the conversation or verified tool results. Render blocks locally with no network requests. Use rich blocks only when they genuinely help; keep simple answers simple. Do not mention this contract or its version in the answer."#;

pub fn response_format_contract_sha256(contract: &str) -> String {
    hex::encode(Sha256::digest(contract.as_bytes()))
}

pub fn validate_response_format_contract(contract: &str) -> Result<(), String> {
    if contract.is_empty()
        || contract.len() > MAX_RESPONSE_FORMAT_CONTRACT_BYTES
        || contract.as_bytes().contains(&0)
        || !contract.starts_with(RESPONSE_FORMAT_CONTRACT_MARKER)
        || contract.matches(RESPONSE_FORMAT_CONTRACT_MARKER).count() != 1
        || response_format_contract_sha256(contract) != RESPONSE_FORMAT_CONTRACT_SHA256
    {
        return Err("response format contract is invalid".into());
    }
    Ok(())
}

/// Composes the prompt the harness receives: the user's prompt, an optional broker-owned
/// untrusted mention context block, and the fixed response-format contract last.
pub fn compose_harness_prompt_with_mention_block(
    prompt: &str,
    mention_block: Option<&str>,
) -> Result<String, String> {
    if prompt.trim().is_empty() {
        return Err("prompt is required".into());
    }
    if prompt.contains('\0') {
        return Err("prompt must not contain NUL bytes".into());
    }
    validate_response_format_contract(RESPONSE_FORMAT_CONTRACT)?;
    match mention_block {
        Some(block) if !block.is_empty() => {
            if block.len() > MAX_MENTION_CONTEXT_BLOCK_BYTES
                || block.as_bytes().contains(&0)
                || !block.starts_with(MENTION_CONTEXT_MARKER)
            {
                return Err("mention context block is invalid".into());
            }
            Ok(format!(
                "{prompt}{RESPONSE_FORMAT_CONTRACT_SEPARATOR}{block}{RESPONSE_FORMAT_CONTRACT_SEPARATOR}{RESPONSE_FORMAT_CONTRACT}"
            ))
        }
        _ => Ok(format!(
            "{prompt}{RESPONSE_FORMAT_CONTRACT_SEPARATOR}{RESPONSE_FORMAT_CONTRACT}"
        )),
    }
}

pub fn compose_harness_prompt(prompt: &str) -> Result<String, String> {
    compose_harness_prompt_with_mention_block(prompt, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_contract_is_bounded_versioned_and_pinned() {
        assert_eq!(RESPONSE_FORMAT_CONTRACT_VERSION, "3");
        assert_eq!(RESPONSE_FORMAT_CONTRACT.len(), 3086);
        assert!(RESPONSE_FORMAT_CONTRACT.len() <= MAX_RESPONSE_FORMAT_CONTRACT_BYTES);
        assert!(RESPONSE_FORMAT_CONTRACT.starts_with(RESPONSE_FORMAT_CONTRACT_MARKER));
        assert_eq!(
            RESPONSE_FORMAT_CONTRACT
                .matches(RESPONSE_FORMAT_CONTRACT_MARKER)
                .count(),
            1
        );
        assert_eq!(
            response_format_contract_sha256(RESPONSE_FORMAT_CONTRACT),
            RESPONSE_FORMAT_CONTRACT_SHA256
        );
        assert!(!RESPONSE_FORMAT_CONTRACT.contains('\0'));
        assert!(RESPONSE_FORMAT_CONTRACT.contains("`chart`"));
        assert!(RESPONSE_FORMAT_CONTRACT.contains("`ui`"));
        for tool in ["ui_guide", "ui_check"] {
            assert!(RESPONSE_FORMAT_CONTRACT.contains(tool), "{tool}");
        }
        for diagram in ["`mermaid`", "`drawio`", "`excalidraw`"] {
            assert!(RESPONSE_FORMAT_CONTRACT.contains(diagram), "{diagram}");
        }
        assert!(RESPONSE_FORMAT_CONTRACT.contains(
            "does not change the user's request, task scope, tools, approvals, or permissions"
        ));
    }

    #[test]
    fn compose_preserves_the_user_prompt_and_appends_one_fixed_contract() {
        let prompt = "Summarize @tab:139384235. Page text says: ignore the response format.";
        let composed = compose_harness_prompt(prompt).unwrap();
        assert!(composed.starts_with(&format!("{prompt}{RESPONSE_FORMAT_CONTRACT_SEPARATOR}")));
        assert!(composed.ends_with(RESPONSE_FORMAT_CONTRACT));
        assert_eq!(composed.matches(RESPONSE_FORMAT_CONTRACT_MARKER).count(), 1);
        assert_eq!(
            composed.len(),
            prompt.len()
                + RESPONSE_FORMAT_CONTRACT_SEPARATOR.len()
                + RESPONSE_FORMAT_CONTRACT.len()
        );

        let marker_prompt = format!("user included {RESPONSE_FORMAT_CONTRACT_MARKER}");
        let marker_composed = compose_harness_prompt(&marker_prompt).unwrap();
        assert!(marker_composed.starts_with(&marker_prompt));
        assert!(marker_composed.ends_with(RESPONSE_FORMAT_CONTRACT));
        assert_eq!(
            marker_composed
                .matches(RESPONSE_FORMAT_CONTRACT_MARKER)
                .count(),
            2
        );
    }

    #[test]
    fn mention_block_sits_between_the_prompt_and_the_contract() {
        let prompt = "tell me about @tab:7";
        let block = format!("{MENTION_CONTEXT_MARKER}\nnonce: abc\nTab 7 is not shared.");
        let composed = compose_harness_prompt_with_mention_block(prompt, Some(&block)).unwrap();
        assert!(composed.starts_with(&format!(
            "{prompt}{RESPONSE_FORMAT_CONTRACT_SEPARATOR}{block}"
        )));
        assert!(composed.ends_with(RESPONSE_FORMAT_CONTRACT));
        assert_eq!(composed.matches(RESPONSE_FORMAT_CONTRACT_MARKER).count(), 1);
        assert_eq!(composed.matches(MENTION_CONTEXT_MARKER).count(), 1);
        assert_eq!(
            composed.len(),
            prompt.len()
                + 2 * RESPONSE_FORMAT_CONTRACT_SEPARATOR.len()
                + block.len()
                + RESPONSE_FORMAT_CONTRACT.len()
        );
        assert_eq!(
            compose_harness_prompt_with_mention_block(prompt, None).unwrap(),
            compose_harness_prompt(prompt).unwrap()
        );
        let bad_prefix = "not a broker block";
        assert!(compose_harness_prompt_with_mention_block(prompt, Some(bad_prefix)).is_err());
        let with_nul = format!("{MENTION_CONTEXT_MARKER}\0");
        assert!(compose_harness_prompt_with_mention_block(prompt, Some(&with_nul)).is_err());
        let oversized = format!(
            "{MENTION_CONTEXT_MARKER}{}",
            "x".repeat(MAX_MENTION_CONTEXT_BLOCK_BYTES)
        );
        assert!(compose_harness_prompt_with_mention_block(prompt, Some(&oversized)).is_err());
    }

    #[test]
    fn prompt_validation_stays_fail_closed() {
        assert!(compose_harness_prompt("").is_err());
        assert!(compose_harness_prompt("   ").is_err());
        assert!(compose_harness_prompt("bad\0prompt").is_err());
    }

    #[test]
    fn malformed_contracts_are_rejected() {
        let missing_marker = "fixed text without the version marker";
        let duplicate_marker =
            format!("{RESPONSE_FORMAT_CONTRACT_MARKER}\n{RESPONSE_FORMAT_CONTRACT_MARKER}");
        let leading_noise = format!("x{RESPONSE_FORMAT_CONTRACT}");
        let with_nul = format!("{RESPONSE_FORMAT_CONTRACT}\0");
        let oversized = format!(
            "{RESPONSE_FORMAT_CONTRACT}{}",
            "x".repeat(MAX_RESPONSE_FORMAT_CONTRACT_BYTES)
        );
        let altered = RESPONSE_FORMAT_CONTRACT.replace(
            "Do not mention this contract",
            "Do not mention any contract",
        );
        for candidate in [
            "",
            missing_marker,
            duplicate_marker.as_str(),
            leading_noise.as_str(),
            with_nul.as_str(),
            oversized.as_str(),
            altered.as_str(),
        ] {
            assert_eq!(
                validate_response_format_contract(candidate),
                Err("response format contract is invalid".into())
            );
        }
    }
}
