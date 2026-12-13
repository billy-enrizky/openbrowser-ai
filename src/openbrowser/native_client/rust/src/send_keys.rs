//! Pure key parsing and event planning for native `send_keys`.
//!
//! The recognizer and the executor share this module so a recognized key string
//! is always executable. Unsupported strings reject at recognition and fall
//! back to Python before any key event is sent.

/// One executable send_keys plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyPlan {
    Empty,
    Combination {
        modifiers: Vec<String>,
        main: String,
    },
    Special(String),
    Text(String),
}

/// Normalize the whole key string with the same aliases as the Python helper.
pub fn normalize(keys: &str) -> String {
    if keys.contains('+') {
        let mut parts = Vec::new();
        for part in keys.split('+') {
            let lower = part.trim().to_ascii_lowercase();
            parts.push(alias(&lower).unwrap_or(part).to_string());
        }
        parts.join("+")
    } else {
        let lower = keys.trim().to_ascii_lowercase();
        alias(&lower).unwrap_or(keys).to_string()
    }
}

fn alias(lower: &str) -> Option<&'static str> {
    match lower {
        "ctrl" | "control" => Some("Control"),
        "alt" | "option" => Some("Alt"),
        "meta" | "cmd" | "command" => Some("Meta"),
        "shift" => Some("Shift"),
        "enter" | "return" => Some("Enter"),
        "tab" => Some("Tab"),
        "delete" => Some("Delete"),
        "backspace" => Some("Backspace"),
        "escape" | "esc" => Some("Escape"),
        "space" => Some(" "),
        "up" => Some("ArrowUp"),
        "down" => Some("ArrowDown"),
        "left" => Some("ArrowLeft"),
        "right" => Some("ArrowRight"),
        "pageup" => Some("PageUp"),
        "pagedown" => Some("PageDown"),
        "home" => Some("Home"),
        "end" => Some("End"),
        _ => None,
    }
}

const SPECIAL_KEYS: &[&str] = &[
    "Enter",
    "Tab",
    "Delete",
    "Backspace",
    "Escape",
    "ArrowUp",
    "ArrowDown",
    "ArrowLeft",
    "ArrowRight",
    "PageUp",
    "PageDown",
    "Home",
    "End",
    "Insert",
    "Control",
    "Alt",
    "Meta",
    "Shift",
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "F7",
    "F8",
    "F9",
    "F10",
    "F11",
    "F12",
];

const MODIFIERS: &[&str] = &["Alt", "Control", "Meta", "Shift"];

fn supported_text(text: &str) -> bool {
    text.chars().all(|character| {
        character.is_ascii_graphic() || character == ' ' || character == '\n' || character == '\r'
    })
}

/// Return the executable plan, or a typed reason for Python fallback.
pub fn plan(keys: &str) -> Result<KeyPlan, String> {
    let normalized = normalize(keys);
    if normalized.is_empty() {
        return Ok(KeyPlan::Empty);
    }
    if normalized.contains('+') {
        let parts: Vec<&str> = normalized.split('+').collect();
        if parts.len() < 2 || parts.iter().any(|part| part.is_empty()) {
            return Err("send_keys() combination is malformed".to_string());
        }
        let mut modifiers = Vec::new();
        for part in &parts[..parts.len() - 1] {
            if !MODIFIERS.contains(part) {
                return Err(format!(
                    "send_keys() combination modifier is outside the native subset: {part:?}"
                ));
            }
            modifiers.push((*part).to_string());
        }
        let main = parts[parts.len() - 1];
        if main.chars().count() != 1 && !SPECIAL_KEYS.contains(&main) {
            return Err(format!(
                "send_keys() combination key is outside the native subset: {main:?}"
            ));
        }
        if main.chars().count() == 1 && !supported_text(main) {
            return Err(format!(
                "send_keys() combination key is outside the native subset: {main:?}"
            ));
        }
        return Ok(KeyPlan::Combination {
            modifiers,
            main: main.to_string(),
        });
    }
    if SPECIAL_KEYS.contains(&normalized.as_str()) {
        return Ok(KeyPlan::Special(normalized));
    }
    if !supported_text(&normalized) {
        return Err(format!(
            "send_keys() string is outside the native subset: {normalized:?}"
        ));
    }
    Ok(KeyPlan::Text(normalized))
}

/// True when the exact string literal is executable without Python fallback.
pub fn supported(keys: &str) -> bool {
    plan(keys).is_ok()
}

/// Return the CDP `code` and Windows virtual key code for one key name.
pub fn key_info(key: &str) -> (String, Option<i64>) {
    let known = match key {
        "Backspace" => Some(("Backspace", 8)),
        "Tab" => Some(("Tab", 9)),
        "Enter" => Some(("Enter", 13)),
        "Escape" => Some(("Escape", 27)),
        "Space" | " " => Some(("Space", 32)),
        "PageUp" => Some(("PageUp", 33)),
        "PageDown" => Some(("PageDown", 34)),
        "End" => Some(("End", 35)),
        "Home" => Some(("Home", 36)),
        "ArrowLeft" => Some(("ArrowLeft", 37)),
        "ArrowUp" => Some(("ArrowUp", 38)),
        "ArrowRight" => Some(("ArrowRight", 39)),
        "ArrowDown" => Some(("ArrowDown", 40)),
        "Insert" => Some(("Insert", 45)),
        "Delete" => Some(("Delete", 46)),
        "Shift" => Some(("ShiftLeft", 16)),
        "ShiftLeft" => Some(("ShiftLeft", 16)),
        "ShiftRight" => Some(("ShiftRight", 16)),
        "Control" => Some(("ControlLeft", 17)),
        "ControlLeft" => Some(("ControlLeft", 17)),
        "ControlRight" => Some(("ControlRight", 17)),
        "Alt" => Some(("AltLeft", 18)),
        "AltLeft" => Some(("AltLeft", 18)),
        "AltRight" => Some(("AltRight", 18)),
        "Meta" => Some(("MetaLeft", 91)),
        "MetaLeft" => Some(("MetaLeft", 91)),
        "MetaRight" => Some(("MetaRight", 92)),
        "F1" => Some(("F1", 112)),
        "F2" => Some(("F2", 113)),
        "F3" => Some(("F3", 114)),
        "F4" => Some(("F4", 115)),
        "F5" => Some(("F5", 116)),
        "F6" => Some(("F6", 117)),
        "F7" => Some(("F7", 118)),
        "F8" => Some(("F8", 119)),
        "F9" => Some(("F9", 120)),
        "F10" => Some(("F10", 121)),
        "F11" => Some(("F11", 122)),
        "F12" => Some(("F12", 123)),
        ";" => Some(("Semicolon", 186)),
        "=" => Some(("Equal", 187)),
        "," => Some(("Comma", 188)),
        "-" => Some(("Minus", 189)),
        "." => Some(("Period", 190)),
        "/" => Some(("Slash", 191)),
        "`" => Some(("Backquote", 192)),
        "[" => Some(("BracketLeft", 219)),
        "\\" => Some(("Backslash", 220)),
        "]" => Some(("BracketRight", 221)),
        "'" => Some(("Quote", 222)),
        _ => None,
    };
    if let Some((code, virtual_key)) = known {
        return (code.to_string(), Some(virtual_key));
    }
    let mut chars = key.chars();
    if let (Some(character), None) = (chars.next(), chars.next()) {
        if character.is_ascii_alphabetic() {
            return (
                format!("Key{}", character.to_ascii_uppercase()),
                Some(character.to_ascii_uppercase() as i64),
            );
        }
        if character.is_ascii_digit() {
            return (format!("Digit{character}"), Some(character as i64));
        }
    }
    (key.to_string(), None)
}

/// Return `(modifiers, windowsVirtualKeyCode, base key)` for one text character.
pub fn char_info(character: char) -> (u32, i64, String) {
    let shifted = match character {
        '!' => Some(('1', 49)),
        '@' => Some(('2', 50)),
        '#' => Some(('3', 51)),
        '$' => Some(('4', 52)),
        '%' => Some(('5', 53)),
        '^' => Some(('6', 54)),
        '&' => Some(('7', 55)),
        '*' => Some(('8', 56)),
        '(' => Some(('9', 57)),
        ')' => Some(('0', 48)),
        '_' => Some(('-', 189)),
        '+' => Some(('=', 187)),
        '{' => Some(('[', 219)),
        '}' => Some((']', 221)),
        '|' => Some(('\\', 220)),
        ':' => Some((';', 186)),
        '"' => Some(('\'', 222)),
        '<' => Some((',', 188)),
        '>' => Some(('.', 190)),
        '?' => Some(('/', 191)),
        '~' => Some(('`', 192)),
        _ => None,
    };
    if let Some((base, virtual_key)) = shifted {
        return (8, virtual_key, base.to_string());
    }
    if character.is_ascii_uppercase() {
        return (
            8,
            character as i64,
            character.to_ascii_lowercase().to_string(),
        );
    }
    if character.is_ascii_lowercase() {
        return (
            0,
            character.to_ascii_uppercase() as i64,
            character.to_string(),
        );
    }
    if character.is_ascii_digit() {
        return (0, character as i64, character.to_string());
    }
    let virtual_key = match character {
        ' ' => 32,
        '-' => 189,
        '=' => 187,
        '[' => 219,
        ']' => 221,
        '\\' => 220,
        ';' => 186,
        '\'' => 222,
        ',' => 188,
        '.' => 190,
        '/' => 191,
        '`' => 192,
        _ => character as i64,
    };
    (0, virtual_key, character.to_string())
}

/// Return the CDP `code` for a text character base key.
pub fn char_code(base: &str) -> String {
    let mut chars = base.chars();
    if let (Some(character), None) = (chars.next(), chars.next()) {
        if character.is_ascii_digit() {
            return format!("Digit{character}");
        }
        if character.is_ascii_alphabetic() {
            return format!("Key{}", character.to_ascii_uppercase());
        }
        let code = match character {
            ' ' => "Space",
            '.' => "Period",
            ',' => "Comma",
            '-' => "Minus",
            '_' => "Minus",
            '@' => "Digit2",
            '!' => "Digit1",
            '?' => "Slash",
            ':' => "Semicolon",
            ';' => "Semicolon",
            '(' => "Digit9",
            ')' => "Digit0",
            '[' => "BracketLeft",
            ']' => "BracketRight",
            '{' => "BracketLeft",
            '}' => "BracketRight",
            '/' => "Slash",
            '\\' => "Backslash",
            '=' => "Equal",
            '+' => "Equal",
            '*' => "Digit8",
            '&' => "Digit7",
            '%' => "Digit5",
            '$' => "Digit4",
            '#' => "Digit3",
            '^' => "Digit6",
            '~' => "Backquote",
            '`' => "Backquote",
            '\'' => "Quote",
            '"' => "Quote",
            _ => return format!("Key{}", character.to_ascii_uppercase()),
        };
        return code.to_string();
    }
    format!("Key{}", base.to_ascii_uppercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_special_aliases() {
        assert_eq!(plan("Tab"), Ok(KeyPlan::Special("Tab".to_string())));
        assert_eq!(plan("tab"), Ok(KeyPlan::Special("Tab".to_string())));
        assert_eq!(plan("ENTER"), Ok(KeyPlan::Special("Enter".to_string())));
        assert_eq!(plan("esc"), Ok(KeyPlan::Special("Escape".to_string())));
        assert_eq!(plan("space"), Ok(KeyPlan::Text(" ".to_string())));
    }

    #[test]
    fn plans_combinations() {
        assert_eq!(
            plan("Control+a"),
            Ok(KeyPlan::Combination {
                modifiers: vec!["Control".to_string()],
                main: "a".to_string(),
            })
        );
        assert_eq!(
            plan("ctrl+shift+Tab"),
            Ok(KeyPlan::Combination {
                modifiers: vec!["Control".to_string(), "Shift".to_string()],
                main: "Tab".to_string(),
            })
        );
    }

    #[test]
    fn plans_text_and_empty() {
        assert_eq!(plan("abc"), Ok(KeyPlan::Text("abc".to_string())));
        assert_eq!(plan("A1!"), Ok(KeyPlan::Text("A1!".to_string())));
        assert_eq!(
            plan("line\nnext"),
            Ok(KeyPlan::Text("line\nnext".to_string()))
        );
        assert_eq!(plan(""), Ok(KeyPlan::Empty));
    }

    #[test]
    fn rejects_outside_the_native_subset() {
        assert!(plan("Control+").is_err());
        assert!(plan("Hyper+a").is_err());
        assert!(plan("Control+Unknown").is_err());
        assert!(plan("café").is_err());
        assert!(plan("\u{7}").is_err());
        assert!(plan("line\tnext").is_err());
    }

    #[test]
    fn key_info_matches_python_codes() {
        assert_eq!(key_info("Enter"), ("Enter".to_string(), Some(13)));
        assert_eq!(key_info("Tab"), ("Tab".to_string(), Some(9)));
        assert_eq!(key_info("Escape"), ("Escape".to_string(), Some(27)));
        assert_eq!(key_info("a"), ("KeyA".to_string(), Some(65)));
        assert_eq!(key_info("7"), ("Digit7".to_string(), Some(55)));
        assert_eq!(key_info(";"), ("Semicolon".to_string(), Some(186)));
        assert_eq!(key_info("Unknown"), ("Unknown".to_string(), None));
    }

    #[test]
    fn char_info_matches_python_codes() {
        assert_eq!(char_info('a'), (0, 65, "a".to_string()));
        assert_eq!(char_info('A'), (8, 65, "a".to_string()));
        assert_eq!(char_info('7'), (0, 55, "7".to_string()));
        assert_eq!(char_info('!'), (8, 49, "1".to_string()));
        assert_eq!(char_info(' '), (0, 32, " ".to_string()));
        assert_eq!(char_code("a"), "KeyA");
        assert_eq!(char_code("A"), "KeyA");
        assert_eq!(char_code("7"), "Digit7");
        assert_eq!(char_code("!"), "Digit1");
        assert_eq!(char_code(" "), "Space");
    }
}
