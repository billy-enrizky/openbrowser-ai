use openbrowser_broker_core::remote_policy::normalize_tls_pin_sha256;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{
    verify_tls12_signature, verify_tls13_signature, CryptoProvider, WebPkiSupportedAlgorithms,
};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::server::ParsedCertificate;
use rustls::{
    ClientConfig, DigitallySignedStruct, Error as RustlsError, ServerConfig, SignatureScheme,
};
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use subtle::ConstantTimeEq;
use tokio_rustls::TlsConnector;

pub const TLS_SPKI_PIN_MISMATCH_CODE: &str = "openbrowser_tls_spki_pin_mismatch";

#[derive(Clone)]
pub struct TlsServerMaterial {
    pub config: Arc<ServerConfig>,
    pub pin_sha256: String,
}

struct SpkiPinVerifier {
    expected_pin: [u8; 32],
    signature_algorithms: WebPkiSupportedAlgorithms,
}

impl fmt::Debug for SpkiPinVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpkiPinVerifier").finish_non_exhaustive()
    }
}

fn decode_normalized_pin(pin_hex: &str) -> Result<[u8; 32], String> {
    let normalized = normalize_tls_pin_sha256(Some(pin_hex))?.ok_or_else(|| {
        "tls_pin_required: a 64-character hex SHA-256 SPKI pin is required".to_string()
    })?;
    let decoded = hex::decode(normalized)
        .map_err(|_| "tls_pin_invalid: SHA-256 SPKI pin must be hexadecimal".to_string())?;
    decoded
        .try_into()
        .map_err(|_| "tls_pin_invalid: SHA-256 SPKI pin must be 32 bytes".to_string())
}

fn spki_sha256_bytes(cert_der: &CertificateDer<'_>) -> Result<[u8; 32], RustlsError> {
    let owned = CertificateDer::from(cert_der.as_ref().to_vec());
    let parsed = ParsedCertificate::try_from(&owned)
        .map_err(|_| RustlsError::InvalidCertificate(rustls::CertificateError::BadEncoding))?;
    let spki = parsed.subject_public_key_info();
    Ok(Sha256::digest(spki.as_ref()).into())
}

fn spki_pin_sha256_hex(cert_der: &CertificateDer<'_>) -> Result<String, String> {
    spki_sha256_bytes(cert_der)
        .map(hex::encode)
        .map_err(|_| "invalid TLS certificate DER".to_string())
}

#[allow(deprecated)]
fn crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

impl ServerCertVerifier for SpkiPinVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, RustlsError> {
        let actual_pin = spki_sha256_bytes(end_entity)?;
        if bool::from(actual_pin.ct_eq(&self.expected_pin)) {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(RustlsError::General(TLS_SPKI_PIN_MISMATCH_CODE.to_string()))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls12_signature(message, cert, dss, &self.signature_algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls13_signature(message, cert, dss, &self.signature_algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.signature_algorithms.supported_schemes()
    }
}

pub fn pinned_tls_connector(pin_hex: &str) -> Result<TlsConnector, String> {
    let expected_pin = decode_normalized_pin(pin_hex)?;
    let provider = crypto_provider();
    let signature_algorithms = provider.signature_verification_algorithms;
    let verifier = Arc::new(SpkiPinVerifier {
        expected_pin,
        signature_algorithms,
    });
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("tls client config failed: {e}"))?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    Ok(TlsConnector::from(Arc::new(config)))
}

fn load_cert_chain(path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let certs = CertificateDer::pem_file_iter(path)
        .map_err(|e| format!("read TLS certificate {}: {e}", path.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("parse TLS certificate {}: {e}", path.display()))?;
    if certs.is_empty() {
        return Err(format!(
            "TLS certificate {} contains no certificates",
            path.display()
        ));
    }
    Ok(certs)
}

pub fn pin_from_cert_file(path: &Path) -> Result<String, String> {
    let certs = load_cert_chain(path)?;
    spki_pin_sha256_hex(&certs[0])
}

pub fn load_server_material(
    cert_path: &Path,
    key_path: &Path,
) -> Result<TlsServerMaterial, String> {
    let certs = load_cert_chain(cert_path)?;
    let pin_sha256 = spki_pin_sha256_hex(&certs[0])?;
    let key = PrivateKeyDer::from_pem_file(key_path)
        .map_err(|_| format!("parse TLS private key {}", key_path.display()))?;
    let provider = crypto_provider();
    let config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("tls server config failed: {e}"))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|_| "TLS certificate and private key do not match or are invalid".to_string())?;
    Ok(TlsServerMaterial {
        config: Arc::new(config),
        pin_sha256,
    })
}
