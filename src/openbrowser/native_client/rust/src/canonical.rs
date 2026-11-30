//! Canonical JSON matching Python's `json.dumps(value, sort_keys=True,
//! separators=(",", ":"), ensure_ascii=True)` used by the provenance gate.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

pub fn canonical_sha256(value: &Value) -> String {
    hex::encode(Sha256::digest(canonical_json(value).as_bytes()))
}

fn write_value(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => {
            if number.is_f64() {
                let value = number.as_f64().unwrap_or(0.0);
                out.push_str(&python_float_repr(value));
            } else {
                out.push_str(&number.to_string());
            }
        }
        Value::String(text) => write_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => write_object(map, out),
    }
}

/// Python `repr(float)` formatting: shortest round-trip digits, integral
/// floats keep `.0`, and scientific notation uses a lowercase `e`, an explicit
/// sign, and at least two exponent digits (`1e+20`, `1e-05`).
pub fn python_float_repr(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_string();
    }
    let negative = value.is_sign_negative();
    let magnitude = value.abs();
    let mut buffer = ryu::Buffer::new();
    let debug = buffer.format_finite(magnitude).to_string();
    let (mantissa, exponent) = match debug.find(['e', 'E']) {
        Some(index) => (
            debug[..index].to_string(),
            debug[index + 1..].parse::<i32>().unwrap_or(0),
        ),
        None => (debug.clone(), 0),
    };
    let (int_part, frac_part) = match mantissa.find('.') {
        Some(index) => (
            mantissa[..index].to_string(),
            mantissa[index + 1..].to_string(),
        ),
        None => (mantissa.clone(), String::new()),
    };
    let mut digits = format!("{int_part}{frac_part}");
    let fraction_length = frac_part.len() as i32;
    digits = digits.trim_start_matches('0').to_string();
    let mut power = exponent - fraction_length;
    let trailing = digits.len() - digits.trim_end_matches('0').len();
    if trailing > 0 && digits.len() > trailing {
        digits.truncate(digits.len() - trailing);
        power += trailing as i32;
    }
    let digit_count = digits.len() as i32;
    let scientific = power + digit_count - 1;
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if !(-4..16).contains(&scientific) {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if scientific >= 0 {
            out.push('+');
        } else {
            out.push('-');
        }
        let magnitude = scientific.abs();
        if magnitude < 10 {
            out.push('0');
        }
        out.push_str(&magnitude.to_string());
    } else if scientific >= 0 {
        let integer_len = (scientific + 1) as usize;
        if digits.len() <= integer_len {
            out.push_str(&digits);
            for _ in digits.len()..integer_len {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..integer_len]);
            out.push('.');
            out.push_str(&digits[integer_len..]);
        }
    } else {
        out.push_str("0.");
        for _ in 0..(-scientific - 1) {
            out.push('0');
        }
        out.push_str(&digits);
    }
    out
}

fn write_object(map: &Map<String, Value>, out: &mut String) {
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    out.push('{');
    for (index, key) in keys.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_string(key, out);
        out.push(':');
        write_value(&map[*key], out);
    }
    out.push('}');
}

fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ch if (ch as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch if (ch as u32) >= 0x7f => {
                let mut buffer = [0u16; 2];
                for unit in ch.encode_utf16(&mut buffer) {
                    out.push_str(&format!("\\u{:04x}", unit));
                }
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sorts_keys_and_keeps_compact_separators() {
        let value = json!({"b": 1, "a": [true, null, "x"]});
        assert_eq!(canonical_json(&value), r#"{"a":[true,null,"x"],"b":1}"#);
    }

    #[test]
    fn escapes_non_ascii_and_controls() {
        let value = json!({"k": "é\n\u{1}"});
        assert_eq!(canonical_json(&value), r#"{"k":"\u00e9\n\u0001"}"#);
    }

    #[test]
    fn python_float_vectors() {
        for (value, expected) in [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (100.0, "100.0"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1e20, "1e+20"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (2.675, "2.675"),
            (0.1 + 0.2, "0.30000000000000004"),
        ] {
            assert_eq!(python_float_repr(value), expected, "value {value:?}");
        }
    }

    #[test]
    fn canonicalizes_floats_like_python() {
        let value = json!({"e": 1e20, "s": 1e-5, "f": 0.30000000000000004});
        assert_eq!(
            canonical_json(&value),
            r#"{"e":1e+20,"f":0.30000000000000004,"s":1e-05}"#
        );
    }

    #[test]
    fn surrogate_pair_for_astral() {
        let value = json!("😀");
        assert_eq!(canonical_json(&value), "\"\\ud83d\\ude00\"");
    }
}
