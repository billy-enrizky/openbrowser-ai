use regex::Regex;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::OnceLock;

pub const PRIVATE_KEY_REMOVED: &str = "[REDACTED_PRIVATE_KEY]";
const SECRET_REMOVED: &str = "[REDACTED]";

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
                replacement: PRIVATE_KEY_REMOVED,
                extendable: false,
            },
        ]
    })
}

fn incomplete_private_key() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*$").unwrap())
}

/// Ends of a text that become a key when the right letters follow.
fn unfinished_keys() -> &'static [Regex] {
    static UNFINISHED: OnceLock<Vec<Regex>> = OnceLock::new();
    UNFINISHED.get_or_init(|| {
        [
            r"(?:s|sk|sk-[A-Za-z0-9_\-]{0,15})$",
            r"(?:d|dt|dtn|dtn_[A-Za-z0-9_\-]{0,11})$",
            r"(?:g|gh|ghp|ghp_[A-Za-z0-9]{0,19})$",
            r"(?:g|gi|git|gith|githu|github|github_|github_p|github_pa|github_pat|github_pat_[A-Za-z0-9_]{0,19})$",
            r"(?:x|xo|xox|xox[baprs]|xox[baprs]-[A-Za-z0-9\-]{0,9})$",
            r"(?:A|AI|AIz|AIza[A-Za-z0-9_\-]{0,19})$",
            r"(?:A|AK|AKI|AKIA[0-9A-Z]{0,15})$",
            r"(?:B|Be|Bea|Bear|Beare|Bearer|Bearer\s+[A-Za-z0-9_\-\.=]{0,15})$",
            r"(?:e|ey|eyJ[A-Za-z0-9_\-\.]*)$",
            r"(?:-{1,5}|-----B(?:E(?:G(?:I)?)?)?|-----BEGIN(?: [A-Z ]*-{0,4})?)$",
        ]
        .iter()
        .map(|pattern| Regex::new(pattern).unwrap())
        .collect()
    })
}

/// A part of a text that is removed.
struct Removed {
    range: Range<usize>,
    /// True when more letters of the same kind would belong to it.
    can_grow: bool,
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
        for secret in self.longest_first() {
            if out.contains(secret.as_str()) {
                out = out.replace(secret.as_str(), SECRET_REMOVED);
            }
        }
        for rule in rules() {
            out = rule.regex.replace_all(&out, rule.replacement).into_owned();
        }
        incomplete_private_key()
            .replace_all(&out, PRIVATE_KEY_REMOVED)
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

    /// Returns how much of the start of `value` can be cleaned now. The rest may still become a
    /// secret when more text follows. A complete secret is never cut in two.
    pub fn safe_prefix_length(&self, value: &str) -> usize {
        let unfinished = |secret: &&String| !value.ends_with(secret.as_str());
        let unfinished_secret = self.secrets.iter().filter(unfinished).filter_map(|secret| {
            let sizes = (1..secret.len().min(value.len() + 1)).rev();
            sizes
                .filter(|size| secret.is_char_boundary(*size))
                .find(|size| value.ends_with(&secret[..*size]))
                .map(|size| value.len() - size)
        });
        let unfinished_key = unfinished_keys()
            .iter()
            .filter_map(|pattern| pattern.find(value).map(|found| found.start()));
        let private_key = self
            .unfinished_private_key(value)
            .map(|header| header.start);
        let mut removed = self.removed(value);
        let growing = removed
            .iter()
            .filter(|part| part.can_grow && part.range.end == value.len())
            .map(|part| part.range.start);
        let mut cut = unfinished_secret
            .chain(unfinished_key)
            .chain(private_key)
            .chain(growing)
            .min()
            .unwrap_or(value.len());
        removed.sort_by_key(|part| std::cmp::Reverse(part.range.start));
        for part in removed {
            if part.range.start < cut && cut < part.range.end {
                cut = part.range.start;
            }
        }
        cut
    }

    /// Finds the first line of a private key whose last line is missing.
    pub fn unfinished_private_key(&self, value: &str) -> Option<Range<usize>> {
        static EDGE: OnceLock<Regex> = OnceLock::new();
        let edge =
            EDGE.get_or_init(|| Regex::new("-----(BEGIN|END) [A-Z ]*PRIVATE KEY-----").unwrap());
        let mut open = None;
        for found in edge.captures_iter(value) {
            match (&found[1], &open) {
                ("BEGIN", None) => open = Some(found.get(0)?.range()),
                ("END", Some(_)) => open = None,
                _ => {}
            }
        }
        open
    }

    /// Lists the parts that `redact_text` removes, as places in `value`.
    fn removed(&self, value: &str) -> Vec<Removed> {
        let mut text = value.to_string();
        // The place in `value` of every byte of `text`.
        let mut places: Vec<usize> = (0..=value.len()).collect();
        let mut all = Vec::new();
        let mut remove = |found: Vec<Range<usize>>, text: &mut String, with: &str, grows: bool| {
            for range in found.into_iter().rev() {
                let place = places[range.start]..places[range.end];
                all.push(Removed {
                    can_grow: grows && range.end == text.len(),
                    range: place.clone(),
                });
                places.splice(range.clone(), std::iter::repeat_n(place.start, with.len()));
                text.replace_range(range, with);
            }
        };
        for secret in self.longest_first() {
            let found = text.match_indices(secret.as_str());
            let found = found.map(|(at, part)| at..at + part.len()).collect();
            remove(found, &mut text, SECRET_REMOVED, false);
        }
        for rule in rules() {
            let found = rule.regex.find_iter(&text).map(|part| part.range());
            let found = found.collect();
            remove(found, &mut text, rule.replacement, rule.extendable);
        }
        all
    }

    fn longest_first(&self) -> Vec<&String> {
        let mut ordered: Vec<&String> = self.secrets.iter().collect();
        ordered.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        ordered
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

    fn stream(redactor: &Redactor, chunks: &[&str]) -> String {
        let mut buffer = String::new();
        let mut output = String::new();
        for chunk in chunks {
            buffer += chunk;
            let safe: String = buffer
                .drain(..redactor.safe_prefix_length(&buffer))
                .collect();
            output += &redactor.redact_text(&safe);
        }
        output + &redactor.redact_text(&buffer)
    }

    #[test]
    fn streaming_redaction_matches_one_shot_at_every_split() {
        let cases: &[(&[&str], &str)] = &[
            (&["topsecret", "secretary"], "xxtopsecretyy"),
            (&["topsecret", "secretary"], "xxtopsecretary"),
            (&["topsecret"], "xx topxxsecret yy topsecret"),
            (&[], "eyJabcdefghijk.eyJabcdefghijk.abcdefghijk"),
            (
                &[],
                "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
            ),
            (&[], "sk-abcdefghijklmnop1234"),
            (&[], "sk-abcdefghijklmnop"),
            (&[], "sk-ant-abcdefghijklmnop1234"),
            (&[], "dtn_abcdefghijklEXTRA"),
            (&[], "ghp_abcdefghijklmnopqrstEXTRA"),
            (&[], "AKIAABCDEFGHIJKLMNOPEXTRA"),
            (&[], "Bearer abcdefghijklmnopEXTRA"),
            (&[], "xoxb-abcdefghijEXTRA"),
            (&[], "AIzaabcdefghijklmnopqrstEXTRA"),
            (&[], "github_pat_abcdefghijklmnopqrstEXTRA"),
            (&[], "Bearer AKIAABCDEFGHIJKLMNOPBearer abcdefghijklmnoe"),
            (
                &[],
                "Bearer AKIAABCDEFGHIJKLMNOPBearer abcdefghijklmnoe trailing",
            ),
            (&[], "-----BEGIN PRIVATE KEY-----\nSECRET MATERIAL"),
            (&["topsecret"], "topsecret"),
            (&["topsecret"], "topsecrettop"),
        ];
        for (secrets, text) in cases {
            let mut redactor = Redactor::new();
            secrets
                .iter()
                .for_each(|secret| redactor.add_secret(secret));
            let expected = redactor.redact_text(text);
            for first in 0..=text.len() {
                for second in first..=text.len() {
                    let chunks = [&text[..first], &text[first..second], &text[second..]];
                    assert_eq!(stream(&redactor, &chunks), expected, "{chunks:?}");
                }
            }
        }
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
