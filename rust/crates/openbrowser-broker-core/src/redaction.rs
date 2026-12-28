use regex::Regex;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::OnceLock;

pub const PRIVATE_KEY_REMOVED: &str = "[REDACTED_PRIVATE_KEY]";
const SECRET_REMOVED: &str = "[REDACTED]";

struct PatternRule {
    pattern: Pattern,
    replacement: &'static str,
    extendable: bool,
}

struct Pattern {
    regex: Regex,
    /// True when the text counts only at the start of a word. "task-scheduler-service" holds the
    /// first letters of a key and is none.
    starts_word: bool,
}

impl Pattern {
    /// Finds every place in `text`. `before` is the end of the text that came earlier.
    fn find(&self, before: &str, text: &str) -> Vec<Range<usize>> {
        let mut found = Vec::new();
        let mut at = 0;
        while let Some(part) = self.regex.find_at(text, at) {
            if self.starts_word && !starts_word(before, &text[..part.start()]) {
                at = part.start() + 1;
                continue;
            }
            found.push(part.range());
            at = part.end().max(part.start() + 1);
            if at > text.len() {
                break;
            }
        }
        found
    }
}

/// True when a word can begin after this text. An escaped line end such as `\n` is no letter.
fn starts_word(before: &str, text: &str) -> bool {
    let mut earlier = before.chars().chain(text.chars()).rev();
    match earlier.next() {
        Some('n' | 'r' | 't') => earlier.next() == Some('\\'),
        Some(letter) => !letter.is_alphanumeric(),
        None => true,
    }
}

fn anywhere(pattern: &str) -> Pattern {
    Pattern {
        regex: Regex::new(pattern).unwrap(),
        starts_word: false,
    }
}

fn word(pattern: &str) -> Pattern {
    Pattern {
        starts_word: true,
        ..anywhere(pattern)
    }
}

fn rules() -> &'static [PatternRule] {
    static RULES: OnceLock<Vec<PatternRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            PatternRule {
                pattern: word(r"sk-ant-[A-Za-z0-9_\-]{16,}"),
                replacement: "[REDACTED_API_KEY]",
                extendable: true,
            },
            PatternRule {
                pattern: word(r"sk-[A-Za-z0-9_\-]{16,}"),
                replacement: "[REDACTED_API_KEY]",
                extendable: true,
            },
            PatternRule {
                pattern: anywhere(r"dtn_[A-Za-z0-9_\-]{12,}"),
                replacement: "[REDACTED_DAYTONA_KEY]",
                extendable: true,
            },
            PatternRule {
                pattern: anywhere(r"ghp_[A-Za-z0-9]{20,}"),
                replacement: "[REDACTED_GH_TOKEN]",
                extendable: true,
            },
            PatternRule {
                pattern: anywhere(r"github_pat_[A-Za-z0-9_]{20,}"),
                replacement: "[REDACTED_GH_TOKEN]",
                extendable: true,
            },
            PatternRule {
                pattern: anywhere(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
                replacement: "[REDACTED_SLACK_TOKEN]",
                extendable: true,
            },
            PatternRule {
                pattern: anywhere(r"AIza[A-Za-z0-9_\-]{20,}"),
                replacement: "[REDACTED_GOOGLE_KEY]",
                extendable: true,
            },
            PatternRule {
                pattern: anywhere(r"AKIA[0-9A-Z]{16}"),
                replacement: "[REDACTED_AWS_KEY]",
                extendable: false,
            },
            PatternRule {
                pattern: anywhere(r"Bearer\s+[A-Za-z0-9_\-\.=]{16,}"),
                replacement: "Bearer [REDACTED]",
                extendable: true,
            },
            PatternRule {
                pattern: anywhere(
                    r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
                ),
                replacement: "[REDACTED_JWT]",
                extendable: true,
            },
            PatternRule {
                pattern: anywhere(
                    r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
                ),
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
fn unfinished_keys() -> &'static [Pattern] {
    static UNFINISHED: OnceLock<Vec<Pattern>> = OnceLock::new();
    UNFINISHED.get_or_init(|| {
        let others = [
            r"(?:d|dt|dtn|dtn_[A-Za-z0-9_\-]{0,11})$",
            r"(?:g|gh|ghp|ghp_[A-Za-z0-9]{0,19})$",
            r"(?:g|gi|git|gith|githu|github|github_|github_p|github_pa|github_pat|github_pat_[A-Za-z0-9_]{0,19})$",
            r"(?:x|xo|xox|xox[baprs]|xox[baprs]-[A-Za-z0-9\-]{0,9})$",
            r"(?:A|AI|AIz|AIza[A-Za-z0-9_\-]{0,19})$",
            r"(?:A|AK|AKI|AKIA[0-9A-Z]{0,15})$",
            r"(?:B|Be|Bea|Bear|Beare|Bearer|Bearer\s+[A-Za-z0-9_\-\.=]{0,15})$",
            r"(?:e|ey|eyJ[A-Za-z0-9_\-\.]*)$",
            r"(?:-{1,5}|-----B(?:E(?:G(?:I)?)?)?|-----BEGIN(?: [A-Z ]*-{0,4})?)$",
            // The first half of an escaped line end.
            r"\\$",
        ];
        let mut all = vec![word(r"(?:s|sk|sk-[A-Za-z0-9_\-]{0,15})$")];
        all.extend(others.map(anywhere));
        all
    })
}

/// Fields that say where something is. A changed folder or id points to another thing or to
/// nothing, so these fields lose only secrets that are known, never text that looks like one.
fn names_a_place(field: &str) -> bool {
    const PLACES: [&str; 9] = [
        "id", "path", "root", "cwd", "project", "worktree", "branch", "slug", "folder",
    ];
    let ends = ["_id", "_path", "_root", "_cwd", "_branch", "_slug"];
    PLACES.contains(&field) || ends.iter().any(|end| field.ends_with(end))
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
        self.redact_text_after("", input)
    }

    /// Cleans a piece of a longer text. `before` is the end of the text that came earlier.
    pub fn redact_text_after(&self, before: &str, input: &str) -> String {
        let mut out = self.redact_known(input);
        for rule in rules() {
            for range in rule.pattern.find(before, &out).into_iter().rev() {
                out.replace_range(range, rule.replacement);
            }
        }
        incomplete_private_key()
            .replace_all(&out, PRIVATE_KEY_REMOVED)
            .into_owned()
    }

    /// Removes only the secrets that were given to this redactor.
    fn redact_known(&self, input: &str) -> String {
        let mut out = input.to_string();
        for secret in self.longest_first() {
            if out.contains(secret.as_str()) {
                out = out.replace(secret.as_str(), SECRET_REMOVED);
            }
        }
        out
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
                    let clean = match v {
                        Value::String(text) if names_a_place(k) => {
                            Value::String(self.redact_known(text))
                        }
                        other => self.redact_value(other),
                    };
                    next.insert(k.clone(), clean);
                }
                Value::Object(next)
            }
            other => other.clone(),
        }
    }

    /// Returns how much of the start of `value` can be cleaned now. The rest may still become a
    /// secret when more text follows. A complete secret is never cut in two.
    pub fn safe_prefix_length(&self, before: &str, value: &str) -> usize {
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
            .filter_map(|pattern| pattern.find(before, value).first().map(|part| part.start));
        let private_key = self
            .unfinished_private_key(value)
            .map(|header| header.start);
        let mut removed = self.removed(before, value);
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
    fn removed(&self, before: &str, value: &str) -> Vec<Removed> {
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
            let found = rule.pattern.find(before, &text);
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
    use serde_json::json;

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
        let mut before = String::new();
        let mut output = String::new();
        for chunk in chunks {
            buffer += chunk;
            let safe: String = buffer
                .drain(..redactor.safe_prefix_length(&before, &buffer))
                .collect();
            output += &redactor.redact_text_after(&before, &safe);
            before += &safe;
        }
        output + &redactor.redact_text_after(&before, &buffer)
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

    const ORDINARY: [&str; 5] = [
        "task-scheduler-service",
        "desk-booking-application",
        "disk-utilization-percent",
        "/Users/ana/Projects/desk-booking-application/src/main.rs",
        "risk-assessment-template and mask-generator-library",
    ];

    #[test]
    fn a_word_that_only_contains_the_start_of_a_key_is_kept() {
        let redactor = Redactor::new();
        for text in ORDINARY {
            assert_eq!(redactor.redact_text(text), text);
        }
        for text in [
            "sk-abcdefghijklmnop1234",
            "key=sk-abcdefghijklmnop1234",
            "KEY_sk-abcdefghijklmnop1234",
            r"line\nsk-abcdefghijklmnop1234",
            "task-sk-abcdefghijklmnop1234",
        ] {
            let clean = redactor.redact_text(text);
            assert!(clean.ends_with("[REDACTED_API_KEY]"), "{clean}");
        }
    }

    #[test]
    fn folders_and_ids_keep_their_exact_text() {
        let mut redactor = Redactor::new();
        redactor.add_secret("known-secret-value");
        let folder = "/Users/ana/sk-learn-tutorial-project";
        let answer = json!({
            "path": folder,
            "project": folder,
            "worktree": folder,
            "branch": "sk-learn-tutorial-branch",
            "thread_id": "sk-1234567890abcdefghij",
            "content": "sk-1234567890abcdefghij",
            "root": "/tmp/known-secret-value",
        });
        let clean = redactor.redact_value(&json!([{"items": [answer]}]));
        let clean = &clean[0]["items"][0];
        for name in ["path", "project", "worktree", "branch", "thread_id"] {
            assert_eq!(clean[name], answer[name], "{name}");
        }
        assert_eq!(clean["content"], "[REDACTED_API_KEY]");
        assert_eq!(clean["root"], "/tmp/[REDACTED]");
    }

    #[test]
    fn streaming_prefix_holds_partial_secret() {
        let mut r = Redactor::new();
        r.add_secret("supersecretvalue");
        let chunk = "hello supersec";
        let cut = r.safe_prefix_length("", chunk);
        assert_eq!(&chunk[..cut], "hello ");
    }
}
