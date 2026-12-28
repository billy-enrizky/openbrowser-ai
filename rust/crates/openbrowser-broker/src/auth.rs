//! Sign-in and keys for the model providers. Nothing here waits for the network while the
//! broker is locked: the caller takes what it needs, waits, and saves the result.

use crate::secrets::SecretStore;
use crate::store::{now_ms, token_urlsafe};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use openbrowser_broker_core::redaction::Redactor;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use url::Url;

const SIGN_IN_MS: i64 = 600_000;
/// How far the clock of a provider may differ from ours.
const CLOCK_DIFFERENCE_S: i64 = 60;

struct OAuthTransaction {
    provider: String,
    verifier: String,
    nonce: String,
    redirect_uri: String,
    created_at_ms: i64,
}

#[derive(Default)]
pub struct AuthManager {
    transactions: HashMap<String, OAuthTransaction>,
    renewals: HashMap<String, Arc<Mutex<()>>>,
}

/// A sign-in that the user approved. It still has to be exchanged for tokens.
pub struct Exchange {
    provider: String,
    token_endpoint: Url,
    client_id: String,
    issuer: String,
    code: String,
    transaction: OAuthTransaction,
}

fn oauth_account(provider: &str) -> String {
    format!("oauth:{provider}:tokens")
}

fn api_key_account(provider: &str) -> String {
    format!("api-key:{provider}")
}

/// The sign-in settings of a provider.
fn oauth_settings(descriptor: &Value) -> Result<&Value, String> {
    let oauth = &descriptor["auth"]["oauth"];
    if oauth["supported"] != true {
        return Err("provider does not support OAuth".into());
    }
    if oauth["configured"] != true {
        return Err("permission_denied: OAuth client metadata is not configured".into());
    }
    Ok(oauth)
}

fn text(settings: &Value, name: &str) -> Result<String, String> {
    let value = settings[name].as_str().map(str::to_string);
    value.ok_or_else(|| format!("{name} is missing"))
}

/// Keys and sign-in codes only travel encrypted, or stay on this computer.
fn safe_address(address: &str) -> Result<Url, String> {
    let url = Url::parse(address).map_err(|_| "the address is invalid".to_string())?;
    let local = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    match url.scheme() {
        "https" => Ok(url),
        "http" if local => Ok(url),
        _ => Err("the address must use HTTPS".into()),
    }
}

/// Never follows a redirect, which would carry the key to another address.
fn client(seconds: u64) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(seconds))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())
}

impl AuthManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn oauth_start(&mut self, provider: &str, descriptor: &Value) -> Result<Value, String> {
        let oauth = oauth_settings(descriptor)?;
        let redirect_uri = text(oauth, "redirect_uri")?;
        safe_address(&redirect_uri)?;
        let mut url = safe_address(&text(oauth, "authorization_endpoint")?)?;
        let verifier = token_urlsafe(48);
        let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
        let state = token_urlsafe(24);
        let nonce = token_urlsafe(24);
        let scopes = oauth["scopes"].as_array().into_iter().flatten();
        let scopes: Vec<&str> = scopes.filter_map(Value::as_str).collect();
        url.query_pairs_mut()
            .append_pair("response_type", "code")
            .append_pair("client_id", &text(oauth, "client_id")?)
            .append_pair("redirect_uri", &redirect_uri)
            .append_pair("scope", &scopes.join(" "))
            .append_pair("state", &state)
            .append_pair("nonce", &nonce)
            .append_pair("code_challenge", &challenge)
            .append_pair("code_challenge_method", "S256");
        let now = now_ms();
        self.transactions
            .retain(|_, started| now - started.created_at_ms <= SIGN_IN_MS);
        let transaction = OAuthTransaction {
            provider: provider.to_string(),
            verifier,
            nonce,
            redirect_uri: redirect_uri.clone(),
            created_at_ms: now,
        };
        self.transactions.insert(state.clone(), transaction);
        Ok(json!({
            "authorization_url": url.to_string(),
            "state": state,
            "redirect_uri": redirect_uri,
            "expires_in": SIGN_IN_MS / 1000,
        }))
    }

    pub fn validate_callback_url(
        callback_url: &str,
        expected_redirect: &str,
    ) -> Result<BTreeMap<String, String>, String> {
        let parsed = Url::parse(callback_url).map_err(|_| "invalid callback_url".to_string())?;
        let expected =
            Url::parse(expected_redirect).map_err(|_| "invalid expected redirect".to_string())?;
        if (
            parsed.scheme(),
            parsed.host_str(),
            parsed.port_or_known_default(),
            parsed.path(),
        ) != (
            expected.scheme(),
            expected.host_str(),
            expected.port_or_known_default(),
            expected.path(),
        ) {
            return Err("redirect URI mismatch".into());
        }
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut params = BTreeMap::new();
        let expected_pairs: Vec<(String, String)> = expected
            .query_pairs()
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        let callback_pairs: Vec<(String, String)> = parsed
            .query_pairs()
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        for (k, v) in &callback_pairs {
            *counts.entry(k.clone()).or_insert(0) += 1;
            if !v.is_empty() {
                params.insert(k.clone(), v.clone());
            }
        }
        if counts.get("state").copied().unwrap_or(0) > 1
            || counts.get("code").copied().unwrap_or(0) > 1
        {
            return Err("duplicate OAuth callback parameter".into());
        }
        for pair in &expected_pairs {
            if !callback_pairs.contains(pair) {
                return Err("redirect URI mismatch".into());
            }
        }
        for (k, _) in &callback_pairs {
            let is_expected = expected_pairs.iter().any(|(ek, _)| ek == k);
            if !is_expected
                && !matches!(k.as_str(), "code" | "state" | "error" | "error_description")
            {
                return Err("redirect URI mismatch".into());
            }
        }
        Ok(params)
    }

    /// Checks the answer of the sign-in page. Each sign-in can be exchanged once.
    pub fn take_exchange(
        &mut self,
        provider: &str,
        callback_url: &str,
        descriptor: &Value,
    ) -> Result<Exchange, String> {
        let oauth = oauth_settings(descriptor)?;
        let params = Self::validate_callback_url(callback_url, &text(oauth, "redirect_uri")?)?;
        if params.contains_key("error") {
            return Err("permission_denied: OAuth authorization was denied".into());
        }
        let (Some(state), Some(code)) = (params.get("state"), params.get("code")) else {
            return Err("OAuth callback is missing state or code".into());
        };
        let started = self.transactions.get(state);
        if started.is_some_and(|started| started.provider != provider) {
            return Err("OAuth provider mismatch".into());
        }
        let transaction = self
            .transactions
            .remove(state)
            .ok_or("unknown or reused OAuth state")?;
        if now_ms() - transaction.created_at_ms > SIGN_IN_MS {
            return Err("OAuth transaction expired".into());
        }
        Ok(Exchange {
            provider: provider.to_string(),
            token_endpoint: safe_address(&text(oauth, "token_endpoint")?)?,
            client_id: text(oauth, "client_id")?,
            issuer: oauth["issuer"].as_str().unwrap_or("").to_string(),
            code: code.clone(),
            transaction,
        })
    }

    /// Two renewals at once would both use the old token, and many providers accept it once.
    pub fn renewal(&mut self, provider: &str) -> Arc<Mutex<()>> {
        self.renewals
            .entry(provider.to_string())
            .or_default()
            .clone()
    }
}

impl Exchange {
    pub async fn run(self) -> Result<Value, String> {
        let form = [
            ("grant_type", "authorization_code"),
            ("code", self.code.as_str()),
            ("client_id", self.client_id.as_str()),
            ("redirect_uri", self.transaction.redirect_uri.as_str()),
            ("code_verifier", self.transaction.verifier.as_str()),
        ];
        let tokens = ask_for_tokens(self.token_endpoint, &form, "token exchange").await?;
        if let Some(token) = tokens["id_token"].as_str() {
            let nonce = &self.transaction.nonce;
            check_id_token(token, &self.issuer, &self.client_id, nonce)
                .map_err(|e| format!("the identity token of {} is wrong: {e}", self.provider))?;
        }
        Ok(tokens)
    }
}

async fn ask_for_tokens(address: Url, form: &[(&str, &str)], step: &str) -> Result<Value, String> {
    let failed = || format!("permission_denied: OAuth {step} failed");
    let request = client(20)?.post(address).form(form);
    let response = request
        .header("Accept", "application/json")
        .send()
        .await
        .map_err(|_| failed())?;
    if !response.status().is_success() {
        return Err(failed());
    }
    let tokens: Value = response.json().await.map_err(|_| failed())?;
    match tokens["access_token"].as_str() {
        Some(_) => Ok(tokens),
        None => Err(failed()),
    }
}

/// Checks whom an identity token is for. It came straight from the provider over HTTPS, so the
/// connection proves its origin (OpenID Connect Core 1.0, section 3.1.3.7, item 6).
fn check_id_token(token: &str, issuer: &str, client_id: &str, nonce: &str) -> Result<(), String> {
    if issuer.is_empty() {
        return Err("the issuer is not configured".into());
    }
    let parts: Vec<&str> = token.split('.').collect();
    let claims = match parts[..] {
        [_, claims, _] => URL_SAFE_NO_PAD.decode(claims.trim_end_matches('=')).ok(),
        _ => None,
    };
    let claims: Value = claims
        .and_then(|claims| serde_json::from_slice(&claims).ok())
        .ok_or("it cannot be read")?;
    let audience = match &claims["aud"] {
        Value::Array(all) => all.iter().any(|one| one == client_id),
        one => one == client_id,
    };
    let party = &claims["azp"];
    if claims["iss"] != issuer {
        Err("the issuer does not match".into())
    } else if !audience || !(party.is_null() || party == client_id) {
        Err("the audience does not match".into())
    } else if claims["exp"].as_i64().unwrap_or(0) + CLOCK_DIFFERENCE_S < now_ms() / 1000 {
        Err("it has expired".into())
    } else if claims["nonce"] != nonce {
        Err("the nonce does not match".into())
    } else {
        Ok(())
    }
}

pub fn save_tokens(
    provider: &str,
    mut tokens: Value,
    secrets: &dyn SecretStore,
    redactor: &mut Redactor,
) -> Result<Value, String> {
    tokens["obtained_at"] = json!(now_ms() / 1000);
    tokens["provider"] = json!(provider);
    for name in ["access_token", "refresh_token", "id_token"] {
        if let Some(token) = tokens[name].as_str() {
            redactor.add_secret(token);
        }
    }
    secrets.set(&oauth_account(provider), &tokens.to_string())?;
    Ok(oauth_status(provider, secrets))
}

pub fn saved_tokens(provider: &str, secrets: &dyn SecretStore) -> Result<Value, String> {
    let saved = secrets.get(&oauth_account(provider))?;
    let saved = saved.ok_or("permission_denied: OAuth is not connected")?;
    serde_json::from_str(&saved).map_err(|_| "the saved sign-in cannot be read".into())
}

/// Asks for new tokens. What the answer leaves out, such as the refresh token, stays.
pub async fn renew_tokens(descriptor: &Value, mut saved: Value) -> Result<Value, String> {
    let oauth = oauth_settings(descriptor)?;
    let Some(refresh_token) = saved["refresh_token"].as_str() else {
        return Err("permission_denied: OAuth refresh token is unavailable".into());
    };
    let form = [
        ("grant_type", "refresh_token"),
        ("refresh_token", refresh_token),
        ("client_id", &text(oauth, "client_id")?),
    ];
    let address = safe_address(&text(oauth, "token_endpoint")?)?;
    let renewed = ask_for_tokens(address, &form, "token refresh").await?;
    for (name, value) in renewed.as_object().into_iter().flatten() {
        saved[name] = value.clone();
    }
    Ok(saved)
}

/// Tells the provider to end a sign-in. The saved tokens are removed in any case.
pub async fn revoke_tokens(descriptor: &Value, saved: &Value) {
    let oauth = &descriptor["auth"]["oauth"];
    let address = oauth["revocation_endpoint"].as_str().map(safe_address);
    let (Some(Ok(address)), Some(token), Ok(client)) =
        (address, saved["access_token"].as_str(), client(10))
    else {
        return;
    };
    let client_id = oauth["client_id"].as_str().unwrap_or("");
    let form = [("token", token), ("client_id", client_id)];
    let _ = client.post(address).form(&form).send().await;
}

pub fn clear_tokens(provider: &str, secrets: &dyn SecretStore) -> Result<Value, String> {
    secrets.delete(&oauth_account(provider))?;
    Ok(json!({"provider": provider, "authenticated": false, "method": "oauth", "revoked": true}))
}

pub fn oauth_status(provider: &str, secrets: &dyn SecretStore) -> Value {
    let Ok(Some(raw)) = secrets.get(&oauth_account(provider)) else {
        return json!({"provider": provider, "authenticated": false, "method": "oauth"});
    };
    let Ok(token) = serde_json::from_str::<Value>(&raw) else {
        return json!({"provider": provider, "authenticated": false, "method": "oauth", "error": "stored token is invalid"});
    };
    let now_sec = now_ms() / 1000;
    let (expired, expires_at) = match (
        token.get("expires_in").and_then(Value::as_i64),
        token.get("obtained_at").and_then(Value::as_i64),
    ) {
        (Some(exp_in), Some(obt)) => {
            let exp_at = obt + exp_in;
            (now_sec >= exp_at - 30, Some(exp_at))
        }
        _ => (false, None),
    };
    json!({
        "provider": provider,
        "authenticated": !expired,
        "method": "oauth",
        "expired": expired,
        "expires_at": expires_at,
        "has_refresh_token": token.get("refresh_token").and_then(Value::as_str).is_some(),
        "scope": token.get("scope").cloned().unwrap_or(Value::Null),
    })
}

/// Asks the provider whether it accepts a key.
pub async fn check_api_key(
    provider: &str,
    api_key: &str,
    descriptor: &Value,
) -> Result<Value, String> {
    let settings = &descriptor["auth"]["api_key"];
    let address = settings["validation_url"].as_str();
    let (true, Some(address)) = (settings["supported"] == true, address) else {
        return Err("API key validation is not configured".into());
    };
    let request = client(15)?
        .get(safe_address(address)?)
        .header("Accept", "application/json");
    let request = match provider {
        "anthropic" => request
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01"),
        "google" => request.header("x-goog-api-key", api_key),
        _ => request.header("Authorization", format!("Bearer {api_key}")),
    };
    let (error, retryable) = match request.send().await.map(|answer| answer.status().as_u16()) {
        Ok(200) => {
            return Ok(json!({"provider": provider, "valid": true, "method": "api_key"}));
        }
        Ok(401 | 403) => ("provider rejected the key".to_string(), false),
        Ok(429) => ("provider rate limited validation".to_string(), true),
        Ok(status) => (format!("provider returned {status}"), true),
        Err(_) => ("provider validation unavailable".to_string(), true),
    };
    let mut answer = json!({"provider": provider, "valid": false, "error": error});
    if retryable {
        answer["retryable"] = json!(true);
    } else {
        answer["method"] = json!("api_key");
    }
    Ok(answer)
}

pub fn save_api_key(
    provider: &str,
    api_key: &str,
    secrets: &dyn SecretStore,
) -> Result<(), String> {
    secrets.set(&api_key_account(provider), api_key)
}

pub fn api_key_status(
    provider: &str,
    secrets: &dyn SecretStore,
    shell_env: Option<&openbrowser_broker_core::shell_env::ShellEnvSnapshot>,
) -> Value {
    let stored = secrets.has(&api_key_account(provider));
    let detected = shell_env.and_then(|s| s.provider_api_key(provider));
    if stored {
        return match detected {
            Some((env_var, _, source)) => json!({
                "provider": provider,
                "authenticated": true,
                "stored": true,
                "method": "api_key",
                "source": "os-keychain",
                "env_detected": true,
                "env_var": env_var,
                "env_source": source,
            }),
            None => json!({
                "provider": provider,
                "authenticated": true,
                "stored": true,
                "method": "api_key",
                "source": "os-keychain",
                "env_detected": false,
            }),
        };
    }
    if let Some((env_var, _, source)) = detected {
        return json!({
            "provider": provider,
            "authenticated": true,
            "stored": false,
            "method": "env",
            "env_detected": true,
            "env_var": env_var,
            "source": source,
            "env_source": source,
        });
    }
    json!({
        "provider": provider,
        "authenticated": false,
        "stored": false,
        "method": "api_key",
        "env_detected": false,
    })
}

pub fn clear_api_key(provider: &str, secrets: &dyn SecretStore) -> Result<Value, String> {
    secrets.delete(&api_key_account(provider))?;
    Ok(json!({"provider": provider, "authenticated": false, "method": "api_key", "cleared": true}))
}

#[cfg(test)]
#[path = "auth_tests.rs"]
mod tests;
