use crate::secrets::SecretStore;
use crate::store::{now_ms, token_urlsafe};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use openbrowser_broker_core::redaction::Redactor;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use tokio::sync::Mutex;
use url::Url;

#[derive(Debug, Clone)]
pub struct OAuthTransaction {
    pub provider: String,
    pub verifier: String,
    pub redirect_uri: String,
    pub created_at_ms: i64,
}

pub struct AuthManager {
    transactions: HashMap<String, OAuthTransaction>,
    refresh_locks: HashMap<String, Arc<Mutex<()>>>,
}

impl AuthManager {
    pub fn new() -> Self {
        Self {
            transactions: HashMap::new(),
            refresh_locks: HashMap::new(),
        }
    }

    fn oauth_account(provider: &str) -> String {
        format!("oauth:{provider}:tokens")
    }

    fn api_key_account(provider: &str) -> String {
        format!("api-key:{provider}")
    }

    pub fn oauth_start(&mut self, provider: &str, descriptor: &Value) -> Result<Value, String> {
        let oauth = descriptor
            .get("auth")
            .and_then(|a| a.get("oauth"))
            .ok_or_else(|| "provider does not support OAuth".to_string())?;
        if !oauth
            .get("supported")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err("provider does not support OAuth".into());
        }
        if !oauth
            .get("configured")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err("permission_denied: OAuth client metadata is not configured".into());
        }
        let redirect_uri = oauth
            .get("redirect_uri")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing redirect_uri".to_string())?;
        let parsed =
            Url::parse(redirect_uri).map_err(|_| "unsupported redirect URI".to_string())?;
        match parsed.scheme() {
            "https" => {}
            "http" if matches!(parsed.host_str(), Some("127.0.0.1" | "localhost")) => {}
            _ => return Err("HTTP redirect is allowed only for loopback".into()),
        }
        let client_id = oauth
            .get("client_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing client_id".to_string())?;
        let auth_endpoint = oauth
            .get("authorization_endpoint")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing authorization_endpoint".to_string())?;

        let verifier = token_urlsafe(48);
        let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
        let state = token_urlsafe(24);
        let nonce = token_urlsafe(24);
        let scopes = oauth
            .get("scopes")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();

        self.transactions.insert(
            state.clone(),
            OAuthTransaction {
                provider: provider.to_string(),
                verifier,
                redirect_uri: redirect_uri.to_string(),
                created_at_ms: now_ms(),
            },
        );

        let mut url =
            Url::parse(auth_endpoint).map_err(|_| "invalid authorization_endpoint".to_string())?;
        url.query_pairs_mut()
            .append_pair("response_type", "code")
            .append_pair("client_id", client_id)
            .append_pair("redirect_uri", redirect_uri)
            .append_pair("scope", &scopes)
            .append_pair("state", &state)
            .append_pair("nonce", &nonce)
            .append_pair("code_challenge", &challenge)
            .append_pair("code_challenge_method", "S256");

        Ok(json!({
            "authorization_url": url.to_string(),
            "state": state,
            "redirect_uri": redirect_uri,
            "expires_in": 600,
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

    pub async fn oauth_complete(
        &mut self,
        provider: &str,
        callback_url: &str,
        descriptor: &Value,
        secrets: &dyn SecretStore,
        redactor: &mut Redactor,
    ) -> Result<Value, String> {
        let oauth = descriptor
            .get("auth")
            .and_then(|a| a.get("oauth"))
            .ok_or_else(|| "OAuth client metadata is not configured".to_string())?;
        if !oauth
            .get("configured")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err("permission_denied: OAuth client metadata is not configured".into());
        }
        let redirect_uri = oauth["redirect_uri"].as_str().unwrap_or("");
        let params = Self::validate_callback_url(callback_url, redirect_uri)?;
        if params.contains_key("error") {
            return Err("permission_denied: OAuth authorization was denied".into());
        }
        let state = params
            .get("state")
            .ok_or_else(|| "OAuth callback is missing state or code".to_string())?;
        let code = params
            .get("code")
            .ok_or_else(|| "OAuth callback is missing state or code".to_string())?;
        let tx = self
            .transactions
            .remove(state)
            .ok_or_else(|| "unknown or reused OAuth state".to_string())?;
        if now_ms() - tx.created_at_ms > 600_000 {
            return Err("OAuth transaction expired".into());
        }
        if tx.provider != provider {
            return Err("OAuth provider mismatch".into());
        }
        let token_endpoint = oauth["token_endpoint"]
            .as_str()
            .ok_or_else(|| "missing token_endpoint".to_string())?;
        let client_id = oauth["client_id"].as_str().unwrap_or("");

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(20))
            .build()
            .map_err(|e| e.to_string())?;
        let resp = client
            .post(token_endpoint)
            .header("Accept", "application/json")
            .form(&[
                ("grant_type", "authorization_code"),
                ("code", code.as_str()),
                ("client_id", client_id),
                ("redirect_uri", tx.redirect_uri.as_str()),
                ("code_verifier", tx.verifier.as_str()),
            ])
            .send()
            .await
            .map_err(|_| "permission_denied: OAuth token exchange failed".to_string())?;
        if !resp.status().is_success() {
            return Err("permission_denied: OAuth token exchange failed".into());
        }
        let mut token: Value = resp
            .json()
            .await
            .map_err(|_| "OAuth token response is invalid".to_string())?;
        if !token.get("access_token").and_then(Value::as_str).is_some() {
            return Err("OAuth token response is invalid".into());
        }
        if let Some(obj) = token.as_object_mut() {
            obj.insert("obtained_at".into(), json!(now_ms() / 1000));
            obj.insert("provider".into(), json!(provider));
        }
        if let Some(at) = token.get("access_token").and_then(Value::as_str) {
            redactor.add_secret(at);
        }
        if let Some(rt) = token.get("refresh_token").and_then(Value::as_str) {
            redactor.add_secret(rt);
        }
        secrets.set(&Self::oauth_account(provider), &token.to_string())?;
        Ok(self.oauth_status(provider, secrets))
    }

    pub fn oauth_status(&self, provider: &str, secrets: &dyn SecretStore) -> Value {
        let Ok(Some(raw)) = secrets.get(&Self::oauth_account(provider)) else {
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

    pub async fn oauth_refresh(
        &mut self,
        provider: &str,
        descriptor: &Value,
        secrets: &dyn SecretStore,
        redactor: &mut Redactor,
    ) -> Result<Value, String> {
        let oauth = descriptor
            .get("auth")
            .and_then(|a| a.get("oauth"))
            .ok_or_else(|| "OAuth client metadata is not configured".to_string())?;
        if !oauth
            .get("configured")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err("permission_denied: OAuth client metadata is not configured".into());
        }
        let lock = self
            .refresh_locks
            .entry(provider.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;

        let raw = secrets
            .get(&Self::oauth_account(provider))?
            .ok_or_else(|| "permission_denied: OAuth is not connected".to_string())?;
        let mut token: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let refresh_token = token
            .get("refresh_token")
            .and_then(Value::as_str)
            .ok_or_else(|| "permission_denied: OAuth refresh token is unavailable".to_string())?
            .to_string();
        let token_endpoint = oauth["token_endpoint"].as_str().unwrap_or("");
        let client_id = oauth["client_id"].as_str().unwrap_or("");

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(20))
            .build()
            .map_err(|e| e.to_string())?;
        let resp = client
            .post(token_endpoint)
            .header("Accept", "application/json")
            .form(&[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh_token.as_str()),
                ("client_id", client_id),
            ])
            .send()
            .await
            .map_err(|_| "permission_denied: OAuth token refresh failed".to_string())?;
        if !resp.status().is_success() {
            return Err("permission_denied: OAuth token refresh failed".into());
        }
        let refreshed: Value = resp
            .json()
            .await
            .map_err(|_| "OAuth refresh response is invalid".to_string())?;
        if refreshed
            .get("access_token")
            .and_then(Value::as_str)
            .is_none()
        {
            return Err("OAuth refresh response is invalid".into());
        }
        if let (Some(dst), Some(src)) = (token.as_object_mut(), refreshed.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
            dst.insert("obtained_at".into(), json!(now_ms() / 1000));
            dst.insert("provider".into(), json!(provider));
        }
        if let Some(at) = token.get("access_token").and_then(Value::as_str) {
            redactor.add_secret(at);
        }
        if let Some(rt) = token.get("refresh_token").and_then(Value::as_str) {
            redactor.add_secret(rt);
        }
        secrets.set(&Self::oauth_account(provider), &token.to_string())?;
        Ok(self.oauth_status(provider, secrets))
    }

    pub async fn oauth_revoke(
        &self,
        provider: &str,
        descriptor: &Value,
        secrets: &dyn SecretStore,
    ) -> Result<Value, String> {
        if let Ok(Some(raw)) = secrets.get(&Self::oauth_account(provider)) {
            if let Ok(token) = serde_json::from_str::<Value>(&raw) {
                let oauth = descriptor.get("auth").and_then(|a| a.get("oauth"));
                if let (Some(endpoint), Some(at)) = (
                    oauth
                        .and_then(|o| o.get("revocation_endpoint"))
                        .and_then(Value::as_str),
                    token.get("access_token").and_then(Value::as_str),
                ) {
                    let client_id = oauth
                        .and_then(|o| o.get("client_id"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if let Ok(client) = reqwest::Client::builder()
                        .timeout(std::time::Duration::from_secs(10))
                        .build()
                    {
                        let _ = client
                            .post(endpoint)
                            .form(&[("token", at), ("client_id", client_id)])
                            .send()
                            .await;
                    }
                }
            }
        }
        let _ = secrets.delete(&Self::oauth_account(provider));
        Ok(
            json!({"provider": provider, "authenticated": false, "method": "oauth", "revoked": true}),
        )
    }

    pub async fn api_key_validate(
        &self,
        provider: &str,
        api_key: &str,
        descriptor: &Value,
        secrets: &dyn SecretStore,
        redactor: &mut Redactor,
    ) -> Result<Value, String> {
        let clean = api_key.trim();
        if clean.is_empty() {
            return Err("API key is required".into());
        }
        let api = descriptor
            .get("auth")
            .and_then(|a| a.get("api_key"))
            .ok_or_else(|| "API key validation is not configured".to_string())?;
        if !api
            .get("supported")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err("API key validation is not configured".into());
        }
        let url = api
            .get("validation_url")
            .and_then(Value::as_str)
            .ok_or_else(|| "API key validation is not configured".to_string())?;
        redactor.add_secret(clean);

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .map_err(|e| e.to_string())?;
        let mut req = client.get(url).header("Accept", "application/json");
        req = match provider {
            "anthropic" => req
                .header("x-api-key", clean)
                .header("anthropic-version", "2023-06-01"),
            "google" => req.header("x-goog-api-key", clean),
            _ => req.header("Authorization", format!("Bearer {clean}")),
        };
        let resp = match req.send().await {
            Ok(r) => r,
            Err(_) => {
                return Ok(json!({
                    "provider": provider,
                    "valid": false,
                    "retryable": true,
                    "error": "provider validation unavailable"
                }))
            }
        };
        let status = resp.status().as_u16();
        if status == 200 {
            secrets.set(&Self::api_key_account(provider), clean)?;
            Ok(json!({"provider": provider, "valid": true, "method": "api_key", "stored": true}))
        } else if status == 401 || status == 403 {
            Ok(
                json!({"provider": provider, "valid": false, "method": "api_key", "error": "provider rejected the key"}),
            )
        } else if status == 429 {
            Ok(
                json!({"provider": provider, "valid": false, "retryable": true, "error": "provider rate limited validation"}),
            )
        } else {
            Ok(
                json!({"provider": provider, "valid": false, "retryable": true, "error": format!("provider returned {status}")}),
            )
        }
    }

    pub fn api_key_status(
        &self,
        provider: &str,
        secrets: &dyn SecretStore,
        shell_env: Option<&openbrowser_broker_core::shell_env::ShellEnvSnapshot>,
    ) -> Value {
        let stored = secrets.has(&Self::api_key_account(provider));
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

    pub fn api_key_clear(&self, provider: &str, secrets: &dyn SecretStore) -> Value {
        let _ = secrets.delete(&Self::api_key_account(provider));
        json!({"provider": provider, "authenticated": false, "method": "api_key", "cleared": true})
    }
}
