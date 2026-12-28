use super::*;

fn redactor(secrets: &[&str]) -> Redactor {
    let mut redactor = Redactor::new();
    secrets
        .iter()
        .for_each(|secret| redactor.add_secret(secret));
    redactor
}

/// What the reader has seen after each piece, and at the end.
fn seen(secrets: &[&str], pieces: &[&str]) -> Vec<String> {
    let mut output = OutputRedactor::new(redactor(secrets), Format::Text);
    let mut text = String::new();
    let mut steps = Vec::new();
    for piece in pieces {
        text += &output.push(piece.as_bytes());
        steps.push(text.clone());
    }
    text += &output.finish();
    steps.push(text);
    steps
}

fn whole(secrets: &[&str], pieces: &[&str]) -> String {
    seen(secrets, pieces).pop().unwrap()
}

const KEY: &str = "-----BEGIN PRIVATE KEY-----\nSECRET\n-----END PRIVATE KEY-----\n";

#[test]
fn a_private_key_is_removed_when_its_lines_arrive_one_by_one() {
    let lines: Vec<String> = KEY
        .split_inclusive('\n')
        .map(str::to_string)
        .chain(["after\n".to_string()])
        .collect();
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    assert_eq!(whole(&[], &lines), "[REDACTED_PRIVATE_KEY]\nafter\n");
}

#[test]
fn a_long_private_key_uses_little_memory_and_shows_what_follows() {
    let mut output = OutputRedactor::new(redactor(&[]), Format::Text);
    let mut text = output.push(b"-----BEGIN RSA PRIVATE KEY-----\n");
    for _ in 0..20 {
        text += &output.push("A".repeat(100_000).as_bytes());
        text += &output.push(b"\n-----END");
        assert!(output.held_bytes() <= 256, "{}", output.held_bytes());
    }
    text += &output.push(b" RSA PRIVATE KEY-----\nAFTER");
    text += &output.finish();
    assert_eq!(text, "[REDACTED_PRIVATE_KEY]\nAFTER");
}

#[test]
fn a_private_key_without_an_end_is_removed() {
    let pieces = ["-----BEGIN PRIVATE KEY-----", "SECRET MATERIAL"];
    assert_eq!(whole(&[], &pieces), "[REDACTED_PRIVATE_KEY]");
}

#[test]
fn a_private_key_marker_in_two_pieces_is_removed() {
    let pieces = [
        "--",
        "---BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----\n",
    ];
    assert_eq!(whole(&[], &pieces), "[REDACTED_PRIVATE_KEY]\n");
    let pieces = [
        "B",
        "-----BEGIN PRIVATE KEY-----",
        "SECRET",
        "-----END PRIVATE KEY-----",
    ];
    assert_eq!(whole(&[], &pieces), "B[REDACTED_PRIVATE_KEY]");
}

#[test]
fn a_private_key_after_another_header_is_removed() {
    let header = "-----BEGIN CERTIFICATE-----";
    let body = "PRIVATE KEY-----\nSECRET MATERIAL\n-----END PRIVATE KEY-----\n";
    for pieces in [
        vec![header.to_string(), format!("BEGIN {body}")],
        vec![header.to_string(), "B".into(), format!("EGIN {body}")],
        vec![format!("{header}B"), format!("EGIN {body}")],
        vec![header.to_string(), format!("-----BEGIN {body}")],
    ] {
        let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let steps = seen(&[], &pieces);
        assert_eq!(steps[0], pieces[0], "the first header is shown at once");
        let text = steps.last().unwrap();
        assert!(text.starts_with(header), "{text}");
        assert!(text.ends_with("[REDACTED_PRIVATE_KEY]\n"), "{text}");
        assert!(!text.contains("SECRET MATERIAL"), "{text}");
    }
}

#[test]
fn text_after_a_private_key_is_shown_at_once() {
    let steps = seen(
        &[],
        &[
            "-----BEGIN CERTIFICATE-----",
            "-----BEGIN PRIVATE KEY-----",
            "SECRET",
            &format!("-----END PRIVATE KEY-----\n{}AFTER", "A".repeat(1000)),
        ],
    );
    assert!(steps[3].ends_with(&format!("{}AFTER", "A".repeat(1000))));
    assert!(steps[3].contains("[REDACTED_PRIVATE_KEY]"));
    assert!(!steps[3].contains("SECRET"));
}

#[test]
fn harmless_output_is_shown_before_the_program_ends() {
    for (text, shown) in [
        ("hello", "hello"),
        ("Password: ", "Password: "),
        ("three files", "three files"),
        ("hello [REDACTED]", "hello [REDACTED]"),
        ("-----BEGIN CERTIFICATE-----", "-----BEGIN CERTIFICATE-----"),
        ("-----BEGIN X509 CRL-----", "-----BEGIN X509 CRL-----"),
        ("key AKIAABCDEFGHIJKLMNOP", "key [REDACTED_AWS_KEY]"),
    ] {
        assert_eq!(seen(&[], &[text])[0], shown);
    }
    let steps = seen(&["topsecret"], &["my topsecret"]);
    assert_eq!(
        steps[0], "my [REDACTED]",
        "its last letter is also its first"
    );
}

#[test]
fn a_secret_in_two_pieces_is_removed() {
    for (secrets, pieces, expected) in [
        (vec!["topsecret"], vec!["top", "secret"], "[REDACTED]"),
        (
            vec!["topsecret", "secretary"],
            vec!["xxtopsecret", "yy"],
            "xx[REDACTED]yy",
        ),
        (vec!["ksecret"], vec!["k", "secret"], "k[REDACTED]"),
        (vec!["abXD", "bCDE"], vec!["ab", "CDE"], "ab[REDACTED]"),
        (vec!["secret"], vec!["s", "xxsec", "ret"], "sxx[REDACTED]"),
        (
            vec!["sAXYZ"],
            vec!["sA", "KIAABCDEFGHIJKLMNOP"],
            "sA[REDACTED_AWS_KEY]",
        ),
        (
            vec![],
            vec!["sk-abcdefghijklmnop", "1234"],
            "[REDACTED_API_KEY]",
        ),
        (
            vec![],
            vec!["s", "k-abcdefghijklmnop"],
            "s[REDACTED_API_KEY]",
        ),
        (
            vec![],
            vec!["s", "xx sk-abcdefghij", "klmnop"],
            "sxx [REDACTED_API_KEY]",
        ),
        (
            vec![],
            vec!["e", "yJabcdefghijk.eyJabcdefghijk.abcdefghijk"],
            "e[REDACTED_JWT]",
        ),
        (
            vec![],
            vec!["ey", "J", "abcdefghijk.eyJabcdefghijk.abcdefghijk"],
            "ey[REDACTED_JWT]",
        ),
        (
            vec![],
            vec!["Bearer AKIAABCDEFGHIJKLMNOPBearer abcdefghijklmnoe"],
            "Bearer [REDACTED_AWS_KEY]Bearer [REDACTED]",
        ),
        (
            vec![],
            vec!["Bearer AKIAABCDEFGHIJKLMNOPBearer abcdefghijklmnoo", "X"],
            "Bearer [REDACTED_AWS_KEY]Bearer [REDACTED]",
        ),
    ] {
        assert_eq!(whole(&secrets, &pieces), expected, "{pieces:?}");
    }
}

#[test]
fn a_token_longer_than_one_read_is_removed() {
    let part = "a".repeat(700);
    let token = format!("eyJ{part}.{part}.{part}");
    for size in [1, 100, 600, 900] {
        let pieces: Vec<&str> = (0..token.len())
            .step_by(size)
            .map(|at| &token[at..token.len().min(at + size)])
            .collect();
        let text = whole(&[], &pieces);
        assert!(text.ends_with("[REDACTED_JWT]"), "{size}: {text}");
        assert!(!text.contains("aaaa"), "{size}: {text}");
    }
}

#[test]
fn bytes_that_are_no_text_do_not_end_the_output() {
    let mut output = OutputRedactor::new(redactor(&[]), Format::Text);
    let mut text = output.push(b"caf\xe9 ok\n");
    text += &output.push("\u{20ac}".as_bytes()[..2].as_ref());
    text += &output.push("\u{20ac}".as_bytes()[2..].as_ref());
    text += &output.push(b" end\xe2");
    text += &output.finish();
    assert_eq!(text, "caf\u{fffd} ok\n\u{20ac} end\u{fffd}");
}

#[test]
fn a_json_line_is_cleaned_alone_so_a_marker_does_not_hide_the_next_lines() {
    let mut output = OutputRedactor::new(redactor(&["topsecret"]), Format::JsonLines);
    let first = r#"{"text":"look for -----BEGIN PRIVATE KEY----- here"}"#;
    let mut text = output.push(format!("{first}\n{{\"text\":\"top").as_bytes());
    assert_eq!(text, "{\"text\":\"look for [REDACTED_PRIVATE_KEY]\"}\n");
    text += &output.push(b"secret\"}\n");
    assert!(text.ends_with("{\"text\":\"[REDACTED]\"}\n"), "{text}");
}

#[test]
fn text_between_json_lines_is_cleaned_as_one_text() {
    let mut output = OutputRedactor::new(redactor(&[]), Format::JsonLines);
    let mut text = output.push(b"{\"a\":1}\nplain");
    assert_eq!(text, "{\"a\":1}\nplain");
    text += &output.push(b" text\n-----BEGIN PRIVATE KEY-----\nSECRET\n");
    text += &output.push(b"-----END PRIVATE KEY-----\n{\"b\":2}");
    text += &output.finish();
    assert_eq!(
        text,
        "{\"a\":1}\nplain text\n[REDACTED_PRIVATE_KEY]\n{\"b\":2}"
    );
}

#[test]
fn names_that_contain_the_start_of_a_key_are_kept_wherever_the_output_is_cut() {
    for text in [
        "open task-scheduler-service now",
        "cd ~/Projects/desk-booking-application",
        "disk-utilization-percent: 40",
    ] {
        for at in 0..=text.len() {
            assert_eq!(whole(&[], &[&text[..at], &text[at..]]), text, "{at}");
        }
    }
    let text = r"answer\nsk-abcdefghijklmnop1234";
    for at in 0..=text.len() {
        let clean = whole(&[], &[&text[..at], &text[at..]]);
        // One or two letters may already be shown.
        assert!(clean.starts_with(r"answer\n"), "{at}: {clean}");
        assert!(clean.ends_with("[REDACTED_API_KEY]"), "{at}: {clean}");
        assert!(!clean.contains("sk-"), "{at}: {clean}");
    }
}
