use regex::Regex;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::sync::OnceLock;

struct PatternRule {
    regex: Regex,
    replacement: &'static str,
    extendable: bool,
}

fn rules() -> &'static [PatternRule] {
    static RULES: OnceLock<Vec<PatternRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            PatternRule {
                regex: Regex::new(r"sk-ant-[A-Za-z0-9_\-]{16,}").unwrap(),
                replacement: "[REDACTED_API_KEY]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(r"sk-[A-Za-z0-9_\-]{16,}").unwrap(),
                replacement: "[REDACTED_API_KEY]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(r"dtn_[A-Za-z0-9_\-]{12,}").unwrap(),
                replacement: "[REDACTED_DAYTONA_KEY]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(r"ghp_[A-Za-z0-9]{20,}").unwrap(),
                replacement: "[REDACTED_GH_TOKEN]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(r"github_pat_[A-Za-z0-9_]{20,}").unwrap(),
                replacement: "[REDACTED_GH_TOKEN]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(r"xox[baprs]-[A-Za-z0-9\-]{10,}").unwrap(),
                replacement: "[REDACTED_SLACK_TOKEN]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(r"AIza[A-Za-z0-9_\-]{20,}").unwrap(),
                replacement: "[REDACTED_GOOGLE_KEY]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(r"AKIA[0-9A-Z]{16}").unwrap(),
                replacement: "[REDACTED_AWS_KEY]",
                extendable: false,
            },
            PatternRule {
                regex: Regex::new(r"Bearer\s+[A-Za-z0-9_\-\.=]{16,}").unwrap(),
                replacement: "Bearer [REDACTED]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(
                    r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
                )
                .unwrap(),
                replacement: "[REDACTED_JWT]",
                extendable: true,
            },
            PatternRule {
                regex: Regex::new(
                    r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
                )
                .unwrap(),
                replacement: "[REDACTED_PRIVATE_KEY]",
                extendable: false,
            },
        ]
    })
}

fn incomplete_private_key() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*$").unwrap())
}

fn partial_markers() -> &'static [Regex] {
    static PARTIALS: OnceLock<Vec<Regex>> = OnceLock::new();
    PARTIALS.get_or_init(|| {
        vec![
            Regex::new(r"^(?:s|sk|sk-|sk-[A-Za-z0-9_\-]{0,15}|sk-ant-[A-Za-z0-9_\-]{0,15})$")
                .unwrap(),
            Regex::new(r"^(?:d|dt|dtn|dtn_|dtn_[A-Za-z0-9_\-]{0,11})$").unwrap(),
            Regex::new(r"^(?:g|gh|ghp|ghp_|ghp_[A-Za-z0-9]{0,19})$").unwrap(),
            Regex::new(r"^(?:github_pat_|github_pat_[A-Za-z0-9_]{0,19})$").unwrap(),
            Regex::new(r"^(?:x|xo|xox|xox[baprs]|xox[baprs]-[A-Za-z0-9\-]{0,9})$").unwrap(),
            Regex::new(r"^(?:A|AI|AIz|AIza|AIza[A-Za-z0-9_\-]{0,19})$").unwrap(),
            Regex::new(r"^(?:A|AK|AKI|AKIA|AKIA[0-9A-Z]{0,15})$").unwrap(),
            Regex::new(r"^(?:B|Be|Bea|Bear|Beare|Bearer|Bearer\s+[A-Za-z0-9_\-\.=]{0,15})$")
                .unwrap(),
            Regex::new(r"^(?:e|ey|eyJ[A-Za-z0-9_\-\.]*)$").unwrap(),
        ]
    })
}

#[derive(Debug, Default, Clone)]
pub struct Redactor {
    secrets: BTreeSet<String>,
}

impl Redactor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_secret(&mut self, value: &str) {
        if value.len() >= 4 {
            self.secrets.insert(value.to_string());
        }
    }

    pub fn secret_count(&self) -> usize {
        self.secrets.len()
    }

    pub fn redact_text(&self, input: &str) -> String {
        let mut out = input.to_string();
        let mut ordered: Vec<&String> = self.secrets.iter().collect();
        ordered.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        for secret in ordered {
            if out.contains(secret.as_str()) {
                out = out.replace(secret.as_str(), "[REDACTED]");
            }
        }
        for rule in rules() {
            out = rule.regex.replace_all(&out, rule.replacement).into_owned();
        }
        incomplete_private_key()
            .replace_all(&out, "[REDACTED_PRIVATE_KEY]")
            .into_owned()
    }

    pub fn redact_value(&self, value: &Value) -> Value {
        match value {
            Value::String(s) => Value::String(self.redact_text(s)),
            Value::Array(items) => {
                Value::Array(items.iter().map(|v| self.redact_value(v)).collect())
            }
            Value::Object(map) => {
                let mut next = Map::with_capacity(map.len());
                for (k, v) in map {
                    next.insert(k.clone(), self.redact_value(v));
                }
                Value::Object(next)
            }
            other => other.clone(),
        }
    }

    /// Returns a UTF-8 byte boundary prefix length that cannot turn into a secret
    /// when more streaming bytes arrive, and never splits a complete secret.
    pub fn safe_prefix_length(&self, value: &str) -> usize {
        if value.is_empty() {
            return 0;
        }
        let mut cut = value.len();

        for secret in &self.secrets {
            if value.ends_with(secret.as_str()) {
                continue;
            }
            let max_prefix = secret.len().saturating_sub(1).min(value.len());
            for size in (1..=max_prefix).rev() {
                if secret.is_char_boundary(size)
                    && value.is_char_boundary(value.len() - size)
                    && value.ends_with(&secret[..size])
                {
                    cut = cut.min(value.len() - size);
                    break;
                }
            }
        }

        let start_limit = value.len().saturating_sub(512);
        for (idx, _) in value.char_indices() {
            if idx < start_limit {
                continue;
            }
            let tail = &value[idx..];
            if tail.starts_with("-----BEGIN") || "-----BEGIN".starts_with(tail) {
                cut = cut.min(idx);
                break;
            }
            if partial_markers().iter().any(|re| re.is_match(tail)) {
                cut = cut.min(idx);
                break;
            }
        }

        for rule in rules() {
            for m in rule.regex.find_iter(value) {
                if rule.extendable && m.end() == value.len() {
                    cut = cut.min(m.start());
                } else if m.start() < cut && cut < m.end() {
                    cut = m.start();
                }
            }
        }

        while cut > 0 && !value.is_char_boundary(cut) {
            cut -= 1;
        }
        cut
    }

    pub fn is_secret_key_name(key: &str) -> bool {
        let upper = key.to_ascii_uppercase();
        [
            "API_KEY",
            "APIKEY",
            "TOKEN",
            "SECRET",
            "PASSWORD",
            "PASSWD",
            "AUTH",
            "CREDENTIAL",
            "PRIVATE_KEY",
            "COOKIE",
            "SESSION_KEY",
        ]
        .iter()
        .any(|needle| upper.contains(needle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_opaque_and_pattern_secrets() {
        let mut r = Redactor::new();
        r.add_secret("my-opaque-pairing-secret-12345");
        let text = "key=sk-1234567890abcdef1234 pair=my-opaque-pairing-secret-12345 dtn=dtn_abcdef12345678";
        let clean = r.redact_text(text);
        assert!(!clean.contains("sk-1234567890abcdef1234"));
        assert!(!clean.contains("my-opaque-pairing-secret-12345"));
        assert!(!clean.contains("dtn_abcdef12345678"));
        assert!(clean.contains("[REDACTED_API_KEY]"));
        assert!(clean.contains("[REDACTED]"));
        assert!(clean.contains("[REDACTED_DAYTONA_KEY]"));
    }

    #[test]
    fn streaming_prefix_holds_partial_secret() {
        let mut r = Redactor::new();
        r.add_secret("supersecretvalue");
        let chunk = "hello supersec";
        let cut = r.safe_prefix_length(chunk);
        assert_eq!(&chunk[..cut], "hello ");
    }
}
