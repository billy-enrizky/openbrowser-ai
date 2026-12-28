use super::*;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

const REDIRECT: &str = "https://extension.chromiumapp.org/callback";
const KEY: &str = "demo-key-not-real-97531";

#[derive(Default)]
struct MemoryStore(Mutex<BTreeMap<String, String>>);

impl SecretStore for MemoryStore {
    fn set(&self, account: &str, value: &str) -> Result<(), String> {
        self.0.lock().unwrap().insert(account.into(), value.into());
        Ok(())
    }
    fn get(&self, account: &str) -> Result<Option<String>, String> {
        Ok(self.0.lock().unwrap().get(account).cloned())
    }
    fn delete(&self, account: &str) -> Result<bool, String> {
        Ok(self.0.lock().unwrap().remove(account).is_some())
    }
}

/// A web server that gives these answers one after another and keeps the requests.
struct Service {
    address: String,
    requests: Arc<Mutex<Vec<String>>>,
}

impl Service {
    fn new(answers: Vec<(&'static str, String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = requests.clone();
        std::thread::spawn(move || {
            for (head, body) in answers {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = String::new();
                let mut part = [0u8; 8192];
                while !is_complete(&request) {
                    let read = stream.read(&mut part).unwrap();
                    request.push_str(&String::from_utf8_lossy(&part[..read]));
                }
                seen.lock().unwrap().push(request);
                let size = body.len();
                let answer = format!(
                    "HTTP/1.1 {head}\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n{body}"
                );
                stream.write_all(answer.as_bytes()).unwrap();
            }
        });
        Self { address, requests }
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

fn is_complete(request: &str) -> bool {
    let Some((head, body)) = request.split_once("\r\n\r\n") else {
        return false;
    };
    let head = head.to_lowercase();
    let size = head.split("content-length: ").nth(1);
    let size = size.and_then(|rest| rest.lines().next()?.parse().ok());
    body.len() >= size.unwrap_or(0)
}

fn provider(service: &Service) -> Value {
    let address = &service.address;
    json!({"auth": {
        "api_key": {"supported": true, "validation_url": format!("{address}/models")},
        "oauth": {
            "supported": true, "configured": true, "client_id": "public-client",
            "authorization_endpoint": format!("{address}/authorize"),
            "token_endpoint": format!("{address}/token"),
            "redirect_uri": REDIRECT, "scopes": ["openid"], "issuer": "https://issuer.test",
        },
    }})
}

fn query(url: &str) -> BTreeMap<String, String> {
    Url::parse(url)
        .unwrap()
        .query_pairs()
        .into_owned()
        .collect()
}

fn id_token(claims: Value) -> String {
    let part = |value: Value| URL_SAFE_NO_PAD.encode(value.to_string());
    format!(
        "{}.{}.signature",
        part(json!({"alg": "RS256"})),
        part(claims)
    )
}

fn claims(nonce: &str) -> Value {
    let now = now_ms() / 1000;
    json!({"iss": "https://issuer.test", "aud": "public-client", "iat": now, "exp": now + 600, "nonce": nonce})
}

#[tokio::test]
async fn a_key_is_saved_only_after_the_provider_accepts_it() {
    let service = Service::new(vec![
        ("401 Unauthorized", String::new()),
        ("429 Too Many Requests", String::new()),
        ("500 Error", String::new()),
        ("200 OK", "{}".into()),
    ]);
    let store = MemoryStore::default();
    let wanted = [
        (false, Value::Null),
        (false, json!(true)),
        (false, json!(true)),
        (true, Value::Null),
    ];
    for (valid, retryable) in wanted {
        assert!(!store.has("api-key:anthropic"));
        let answer = check_api_key("anthropic", KEY, &provider(&service))
            .await
            .unwrap();
        assert_eq!(
            (&answer["valid"], &answer["retryable"]),
            (&json!(valid), &retryable)
        );
        assert!(!answer.to_string().contains(KEY));
        if valid {
            save_api_key("anthropic", KEY, &store).unwrap();
        }
    }
    assert_eq!(
        store.get("api-key:anthropic").unwrap().as_deref(),
        Some(KEY)
    );
    let asked = service.requests()[3].to_lowercase();
    assert!(asked.contains(&format!("x-api-key: {KEY}")) && !asked.contains("authorization"));
}

#[tokio::test]
async fn a_key_is_not_sent_on_to_another_address() {
    let other = Service::new(vec![("200 OK", "{}".into())]);
    let moved: &'static str =
        Box::leak(format!("302 Found\r\nLocation: {}/models", other.address).into_boxed_str());
    let service = Service::new(vec![(moved, String::new())]);
    let answer = check_api_key("google", KEY, &provider(&service))
        .await
        .unwrap();
    assert_eq!(answer["valid"], false);
    assert!(other.requests().is_empty());
    for address in ["http://example.com/models", "ftp://127.0.0.1/models"] {
        let descriptor =
            json!({"auth": {"api_key": {"supported": true, "validation_url": address}}});
        assert!(check_api_key("openai", KEY, &descriptor)
            .await
            .unwrap_err()
            .contains("HTTPS"));
    }
}

#[tokio::test]
async fn signing_in_works_once_with_a_proof_that_only_the_broker_knows() {
    let tokens = json!({"access_token": "access-demo-13579", "refresh_token": "refresh-demo-13579", "expires_in": 3600});
    let service = Service::new(vec![("200 OK", tokens.to_string())]);
    let descriptor = provider(&service);
    let (mut auth, store) = (AuthManager::new(), MemoryStore::default());
    let started = auth.oauth_start("openai", &descriptor).unwrap();
    let asked = query(started["authorization_url"].as_str().unwrap());
    assert_eq!(asked["code_challenge_method"], "S256");
    assert_eq!(asked["state"], started["state"].as_str().unwrap());
    let callback = format!("{REDIRECT}?code=demo-code&state={}", asked["state"]);

    let refused = auth.take_exchange("google", &callback, &descriptor);
    assert!(refused.err().unwrap().contains("provider"));
    let exchange = auth
        .take_exchange("openai", &callback, &descriptor)
        .unwrap();
    let received = exchange.run().await.unwrap();
    let mut redactor = Redactor::new();
    let status = save_tokens("openai", received, &store, &mut redactor).unwrap();
    assert_eq!(
        (&status["authenticated"], &status["has_refresh_token"]),
        (&json!(true), &json!(true))
    );
    assert!(!redactor
        .redact_text("access-demo-13579 refresh-demo-13579")
        .contains("demo"));

    let sent = service.requests()[0].clone();
    let form = query(&format!(
        "http://form/?{}",
        sent.split_once("\r\n\r\n").unwrap().1
    ));
    let proof = URL_SAFE_NO_PAD.encode(Sha256::digest(form["code_verifier"].as_bytes()));
    assert_eq!(proof, asked["code_challenge"]);
    assert_eq!(
        (form["code"].as_str(), form.contains_key("client_secret")),
        ("demo-code", false)
    );
    let again = auth.take_exchange("openai", &callback, &descriptor);
    assert!(again.err().unwrap().contains("reused"));
}

#[tokio::test]
async fn an_identity_token_for_someone_else_is_refused() {
    let now = now_ms() / 1000;
    let changes: Vec<(&str, Value, Option<&str>)> = vec![
        ("iat", json!(now), None),
        ("aud", json!(["public-client", "partner"]), None),
        ("nonce", json!("another"), Some("nonce")),
        ("nonce", Value::Null, Some("nonce")),
        ("iss", json!("https://evil.test"), Some("issuer")),
        ("aud", json!("another-client"), Some("audience")),
        ("aud", Value::Null, Some("audience")),
        ("azp", json!("partner"), Some("audience")),
        ("exp", json!(now - 3600), Some("expired")),
        ("exp", Value::Null, Some("expired")),
    ];
    for (name, value, reason) in changes {
        let service = Service::new(vec![]);
        let mut auth = AuthManager::new();
        let started = auth.oauth_start("openai", &provider(&service)).unwrap();
        let nonce = query(started["authorization_url"].as_str().unwrap())["nonce"].clone();
        let mut token = claims(&nonce);
        token[name] = value.clone();
        let tokens =
            json!({"access_token": "access-demo", "id_token": id_token(token)}).to_string();
        let service = Service::new(vec![("200 OK", tokens)]);
        let callback = format!(
            "{REDIRECT}?code=c&state={}",
            started["state"].as_str().unwrap()
        );
        let exchange = auth
            .take_exchange("openai", &callback, &provider(&service))
            .unwrap();
        let result = exchange.run().await;
        match reason {
            None => assert!(result.is_ok(), "{name} {value}: {result:?}"),
            Some(reason) => {
                let error = result.expect_err(name);
                assert!(error.contains(reason), "{name} {value}: {error}");
            }
        }
    }
    for broken in ["", "a.b", "a.b.c", "a.!!.c"] {
        assert!(check_id_token(broken, "https://issuer.test", "public-client", "n").is_err());
    }
}

#[test]
fn only_the_expected_callback_address_is_accepted() {
    let redirect = "https://extension.chromiumapp.org/callback?tenant=alpha";
    let check = |url: &str| AuthManager::validate_callback_url(url, redirect);
    let params = check(&format!("{redirect}&code=c&state=s")).unwrap();
    let wanted = [("code", "c"), ("state", "s"), ("tenant", "alpha")];
    assert_eq!(
        params,
        wanted
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .into()
    );
    for (url, reason) in [
        (
            format!("{redirect}&code=c&state=s&state=again"),
            "duplicate",
        ),
        (format!("{redirect}&code=c&state=s&extra=1"), "mismatch"),
        (
            "https://extension.chromiumapp.org/callback?tenant=beta&code=c&state=s".into(),
            "mismatch",
        ),
        (
            "https://extension.chromiumapp.org/evil?tenant=alpha&code=c&state=s".into(),
            "mismatch",
        ),
        (
            "https://evil.test/callback?tenant=alpha&code=c&state=s".into(),
            "mismatch",
        ),
        (
            "http://extension.chromiumapp.org/callback?tenant=alpha&code=c&state=s".into(),
            "mismatch",
        ),
    ] {
        assert!(check(&url).unwrap_err().contains(reason), "{url}");
    }
}

#[tokio::test]
async fn a_renewed_token_keeps_what_the_answer_leaves_out() {
    let renewed = json!({"access_token": "access-second", "expires_in": 60}).to_string();
    let service = Service::new(vec![
        ("200 OK", renewed),
        ("400 Bad Request", String::new()),
    ]);
    let store = MemoryStore::default();
    assert!(saved_tokens("openai", &store)
        .unwrap_err()
        .contains("not connected"));
    let first = json!({"access_token": "access-first", "refresh_token": "refresh-first"});
    save_tokens("openai", first, &store, &mut Redactor::new()).unwrap();
    let saved = saved_tokens("openai", &store).unwrap();
    let tokens = renew_tokens(&provider(&service), saved.clone())
        .await
        .unwrap();
    assert_eq!(
        (&tokens["access_token"], &tokens["refresh_token"]),
        (&json!("access-second"), &json!("refresh-first"))
    );
    assert!(renew_tokens(&provider(&service), saved).await.is_err());
}
