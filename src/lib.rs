//! Built-in CA and short-lived certificates: issuing, rotation, rustls mutual-auth configs.
//!
//! Every function that depends on time takes `now` from the caller, so this crate never reads
//! the system clock. Only the rustls configs check expiry against the real clock at handshake
//! time, which is rustls' own behavior.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    Issuer, KeyPair, KeyUsagePurpose,
};
use rustls::client::danger::ServerCertVerifier;
use rustls::client::WebPkiServerVerifier;
use rustls::crypto::{aws_lc_rs, CryptoProvider};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::server::WebPkiClientVerifier;
use rustls::{ClientConfig, RootCertStore, ServerConfig};

/// Certificates start this long before `now`, so peers whose clocks lag slightly accept them.
const BACKDATE: Duration = Duration::from_secs(60);

#[derive(Debug)]
pub enum Error {
    Cert(rcgen::Error),
    Tls(rustls::Error),
    /// The requested validity is zero or does not fit in a certificate.
    BadValidity,
    /// The CA's own validity has ended, so it can no longer issue.
    CaExpired,
    /// The PEM text is not a CA certificate with the matching signing key.
    BadPem,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Cert(e) => write!(f, "certificate generation failed: {e}"),
            Error::Tls(e) => write!(f, "tls: {e}"),
            Error::BadValidity => write!(f, "invalid certificate validity"),
            Error::CaExpired => write!(f, "the CA certificate has expired"),
            Error::BadPem => write!(f, "not a CA certificate with its matching signing key"),
        }
    }
}

impl std::error::Error for Error {}

impl From<rcgen::Error> for Error {
    fn from(e: rcgen::Error) -> Self {
        Error::Cert(e)
    }
}

impl From<rustls::Error> for Error {
    fn from(e: rustls::Error) -> Self {
        Error::Tls(e)
    }
}

/// A certificate authority: a self-signed CA certificate and its signing key.
// shortcut: the CA key is persisted unencrypted (`to_pem`); encrypt at rest when the key leaves a trusted host.
pub struct Ca {
    issuer: Issuer<'static, KeyPair>,
    cert: CertificateDer<'static>,
    not_after: SystemTime,
}

/// A leaf certificate for one identity, with its private key.
#[derive(Debug)]
pub struct Leaf {
    pub identity: String,
    pub cert: CertificateDer<'static>,
    pub key: PrivatePkcs8KeyDer<'static>,
    pub not_after: SystemTime,
}

fn validity_params(
    params: &mut CertificateParams,
    now: SystemTime,
    validity: Duration,
) -> Result<SystemTime, Error> {
    if validity.is_zero() {
        return Err(Error::BadValidity);
    }
    let not_after = now.checked_add(validity).ok_or(Error::BadValidity)?;
    let not_before = now.checked_sub(BACKDATE).unwrap_or(now);
    params.not_before = not_before.into();
    params.not_after = not_after.into();
    Ok(not_after)
}

impl Ca {
    /// Generates a new CA valid from `now` for `validity`.
    pub fn generate(name: &str, now: SystemTime, validity: Duration) -> Result<Ca, Error> {
        let mut params = CertificateParams::default();
        params.distinguished_name = DistinguishedName::new();
        params.distinguished_name.push(DnType::CommonName, name);
        params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        let not_after = validity_params(&mut params, now, validity)?;
        let key = KeyPair::generate()?;
        let cert = params.self_signed(&key)?.der().clone();
        Ok(Ca {
            issuer: Issuer::new(params, key),
            cert,
            not_after,
        })
    }

    /// Serializes the CA as PEM text: the certificate followed by its PKCS#8 signing key.
    /// The output contains the private key, so callers must store it with restricted access.
    /// This crate does no file I/O; the caller writes the bytes.
    pub fn to_pem(&self) -> String {
        let cert = pem::encode(&pem::Pem::new("CERTIFICATE", self.cert.as_ref().to_vec()));
        format!("{}{}", cert, self.issuer.key().serialize_pem())
    }

    /// Loads a CA written by [`Ca::to_pem`]. Fails with `Error::BadPem` when the text has no
    /// certificate or no key, when the certificate is not a CA (basicConstraints CA:TRUE and
    /// keyCertSign), or when the key does not match the certificate.
    pub fn from_pem(text: &str) -> Result<Ca, Error> {
        let mut cert = None;
        let mut key = None;
        for block in pem::parse_many(text).map_err(|_| Error::BadPem)? {
            match block.tag() {
                "CERTIFICATE" if cert.is_none() => {
                    cert = Some(CertificateDer::from(block.contents().to_vec()))
                }
                "PRIVATE KEY" if key.is_none() => key = Some(KeyPair::try_from(block.contents())?),
                _ => {}
            }
        }
        let (cert, key) = cert.zip(key).ok_or(Error::BadPem)?;
        let (_, parsed) = x509_parser::parse_x509_certificate(&cert).map_err(|_| Error::BadPem)?;
        if !parsed.is_ca()
            || parsed
                .key_usage()
                .ok()
                .flatten()
                .is_none_or(|u| !u.value.key_cert_sign())
        {
            return Err(Error::BadPem);
        }
        // The signing key must be the certificate's own key, or issued leaves would not chain.
        if parsed.public_key().subject_public_key.data.as_ref() != key.public_key_raw() {
            return Err(Error::BadPem);
        }
        let secs =
            u64::try_from(parsed.validity().not_after.timestamp()).map_err(|_| Error::BadPem)?;
        let not_after = SystemTime::UNIX_EPOCH + Duration::from_secs(secs);
        let issuer = Issuer::from_ca_cert_der(&cert, key)?;
        Ok(Ca {
            issuer,
            cert,
            not_after,
        })
    }

    /// When the CA certificate expires. webpki does not check trust-anchor expiry, so
    /// `issue` enforces it instead.
    pub fn not_after(&self) -> SystemTime {
        self.not_after
    }

    /// The CA certificate, the trust anchor every peer needs.
    pub fn cert(&self) -> &CertificateDer<'static> {
        &self.cert
    }

    /// Issues a leaf certificate for `identity` (subject CN and DNS SAN), valid for both
    /// server and client authentication, from `now` for `validity`. The leaf's `not_after` is
    /// clamped to the CA's; once `now` reaches the CA's `not_after` this returns
    /// `Error::CaExpired`.
    pub fn issue(
        &self,
        identity: &str,
        now: SystemTime,
        validity: Duration,
    ) -> Result<Leaf, Error> {
        if now >= self.not_after {
            return Err(Error::CaExpired);
        }
        let mut params = CertificateParams::new(vec![identity.to_string()])?;
        params.distinguished_name = DistinguishedName::new();
        params.distinguished_name.push(DnType::CommonName, identity);
        params.is_ca = IsCa::ExplicitNoCa;
        params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = vec![
            ExtendedKeyUsagePurpose::ServerAuth,
            ExtendedKeyUsagePurpose::ClientAuth,
        ];
        let not_after = validity_params(&mut params, now, validity)?.min(self.not_after);
        params.not_after = not_after.into();
        let key = KeyPair::generate()?;
        let cert = params.signed_by(&key, &self.issuer)?.der().clone();
        Ok(Leaf {
            identity: identity.to_string(),
            cert,
            key: PrivatePkcs8KeyDer::from(key.serialize_der()),
            not_after,
        })
    }

    /// Rotation helper: returns a fresh certificate for the same identity once `leaf` is within
    /// `renew_before` of expiry, otherwise `None`.
    pub fn renew(
        &self,
        leaf: &Leaf,
        now: SystemTime,
        validity: Duration,
        renew_before: Duration,
    ) -> Result<Option<Leaf>, Error> {
        if !leaf.needs_renewal(now, renew_before) {
            return Ok(None);
        }
        self.issue(&leaf.identity, now, validity).map(Some)
    }
}

impl Leaf {
    /// True once `now` is within `renew_before` of `not_after` (or past it).
    pub fn needs_renewal(&self, now: SystemTime, renew_before: Duration) -> bool {
        now.checked_add(renew_before)
            .is_none_or(|deadline| deadline >= self.not_after)
    }

    fn private_key(&self) -> PrivateKeyDer<'static> {
        PrivateKeyDer::Pkcs8(self.key.clone_key())
    }
}

fn provider() -> Arc<CryptoProvider> {
    Arc::new(aws_lc_rs::default_provider())
}

fn roots(ca: &CertificateDer<'static>) -> Result<Arc<RootCertStore>, Error> {
    let mut roots = RootCertStore::empty();
    roots.add(ca.clone())?;
    Ok(Arc::new(roots))
}

fn client_verifier(
    ca: &CertificateDer<'static>,
) -> Result<Arc<dyn rustls::server::danger::ClientCertVerifier>, Error> {
    WebPkiClientVerifier::builder_with_provider(roots(ca)?, provider())
        .build()
        .map_err(|e| Error::Tls(rustls::Error::General(e.to_string())))
}

/// Server config that presents `leaf` and requires a client certificate signed by `ca`.
// shortcut: a rotated leaf needs a rebuilt config (no hot-swapping resolver), upgrade when long-lived listeners rotate certs.
pub fn server_config(ca: &CertificateDer<'static>, leaf: &Leaf) -> Result<ServerConfig, Error> {
    Ok(ServerConfig::builder_with_provider(provider())
        .with_safe_default_protocol_versions()?
        .with_client_cert_verifier(client_verifier(ca)?)
        .with_single_cert(vec![leaf.cert.clone()], leaf.private_key())?)
}

/// Client config that trusts only `ca` and presents `leaf` as its client certificate.
pub fn client_config(ca: &CertificateDer<'static>, leaf: &Leaf) -> Result<ClientConfig, Error> {
    Ok(ClientConfig::builder_with_provider(provider())
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots(ca)?)
        .with_client_auth_cert(vec![leaf.cert.clone()], leaf.private_key())?)
}

/// Checks that `cert` chains to `ca` and is valid at `now` for client authentication.
pub fn verify_client(
    ca: &CertificateDer<'static>,
    cert: &CertificateDer<'_>,
    now: SystemTime,
) -> Result<(), Error> {
    client_verifier(ca)?.verify_client_cert(cert, &[], unix(now))?;
    Ok(())
}

/// Checks that `cert` chains to `ca`, is valid at `now` and names `identity`, for server
/// authentication.
pub fn verify_server(
    ca: &CertificateDer<'static>,
    cert: &CertificateDer<'_>,
    identity: &str,
    now: SystemTime,
) -> Result<(), Error> {
    let verifier = WebPkiServerVerifier::builder_with_provider(roots(ca)?, provider())
        .build()
        .map_err(|e| Error::Tls(rustls::Error::General(e.to_string())))?;
    let name = ServerName::try_from(identity.to_string())
        .map_err(|e| Error::Tls(rustls::Error::General(e.to_string())))?;
    verifier.verify_server_cert(cert, &[], &name, &[], unix(now))?;
    Ok(())
}

fn unix(now: SystemTime) -> UnixTime {
    UnixTime::since_unix_epoch(
        now.duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::{CertificateError, ClientConnection, ServerConnection};

    const HOUR: Duration = Duration::from_secs(3600);
    const DAY: Duration = Duration::from_secs(86400);

    fn t0() -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000)
    }

    fn is_expired(r: Result<(), Error>) -> bool {
        matches!(
            r,
            Err(Error::Tls(rustls::Error::InvalidCertificate(
                CertificateError::Expired | CertificateError::ExpiredContext { .. }
            )))
        )
    }

    #[test]
    fn issued_leaf_verifies_as_client_and_server() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let leaf = ca.issue("node-1", t0(), HOUR).unwrap();
        verify_client(ca.cert(), &leaf.cert, t0()).unwrap();
        verify_server(ca.cert(), &leaf.cert, "node-1", t0()).unwrap();
        assert!(verify_server(ca.cert(), &leaf.cert, "node-2", t0()).is_err());
    }

    #[test]
    fn leaf_expires_after_validity() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let leaf = ca.issue("node-1", t0(), HOUR).unwrap();
        assert_eq!(leaf.not_after, t0() + HOUR);
        verify_client(ca.cert(), &leaf.cert, t0() + HOUR - Duration::from_secs(1)).unwrap();
        assert!(is_expired(verify_client(
            ca.cert(),
            &leaf.cert,
            t0() + HOUR + Duration::from_secs(1)
        )));
        assert!(is_expired(verify_server(
            ca.cert(),
            &leaf.cert,
            "node-1",
            t0() + 2 * HOUR
        )));
    }

    #[test]
    fn leaf_never_outlives_ca() {
        let ca = Ca::generate("fleetr-ca", t0(), 2 * HOUR).unwrap();
        assert_eq!(ca.not_after(), t0() + 2 * HOUR);
        let leaf = ca.issue("node-1", t0() + HOUR, 4 * HOUR).unwrap();
        assert_eq!(leaf.not_after, ca.not_after());
        verify_client(
            ca.cert(),
            &leaf.cert,
            t0() + 2 * HOUR - Duration::from_secs(1),
        )
        .unwrap();
        assert!(is_expired(verify_client(
            ca.cert(),
            &leaf.cert,
            t0() + 3 * HOUR
        )));
        // Near CA expiry the clamped leaf is due for renewal.
        assert!(leaf.needs_renewal(
            t0() + 2 * HOUR - Duration::from_secs(60),
            Duration::from_secs(600)
        ));
        // A leaf that already fits inside the CA is not clamped.
        let short = ca.issue("node-2", t0(), HOUR).unwrap();
        assert_eq!(short.not_after, t0() + HOUR);
    }

    #[test]
    fn expired_ca_refuses_to_issue() {
        let ca = Ca::generate("fleetr-ca", t0(), 2 * HOUR).unwrap();
        assert!(ca
            .issue("node-1", t0() + 2 * HOUR - Duration::from_secs(1), HOUR)
            .is_ok());
        assert!(matches!(
            ca.issue("node-1", t0() + 2 * HOUR, HOUR),
            Err(Error::CaExpired)
        ));
        assert!(matches!(
            ca.issue("node-1", t0() + 3 * HOUR, HOUR),
            Err(Error::CaExpired)
        ));
    }

    #[test]
    fn rotation_renews_only_near_expiry() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let renew_before = Duration::from_secs(600);
        let leaf = ca.issue("node-1", t0(), HOUR).unwrap();
        let early = t0() + HOUR - renew_before - Duration::from_secs(1);
        assert!(ca
            .renew(&leaf, early, HOUR, renew_before)
            .unwrap()
            .is_none());

        let late = t0() + HOUR - renew_before;
        let next = ca.renew(&leaf, late, HOUR, renew_before).unwrap().unwrap();
        assert_eq!(next.identity, "node-1");
        assert_eq!(next.not_after, late + HOUR);
        assert_ne!(next.cert, leaf.cert);
        let after_old_expiry = t0() + HOUR + Duration::from_secs(1);
        assert!(is_expired(verify_client(
            ca.cert(),
            &leaf.cert,
            after_old_expiry
        )));
        verify_client(ca.cert(), &next.cert, after_old_expiry).unwrap();
        // A leaf past expiry is always renewed.
        assert!(leaf.needs_renewal(after_old_expiry, Duration::ZERO));
    }

    #[test]
    fn cert_from_another_ca_is_rejected() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let other = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let foreign = other.issue("node-1", t0(), HOUR).unwrap();
        assert!(matches!(
            verify_client(ca.cert(), &foreign.cert, t0()),
            Err(Error::Tls(rustls::Error::InvalidCertificate(_)))
        ));
        assert!(verify_server(ca.cert(), &foreign.cert, "node-1", t0()).is_err());
    }

    #[test]
    fn zero_validity_is_rejected() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        assert!(matches!(
            ca.issue("node-1", t0(), Duration::ZERO),
            Err(Error::BadValidity)
        ));
    }

    /// Runs an in-memory TLS handshake; returns the first error from either side.
    fn handshake(client: ClientConfig, server: ServerConfig) -> Result<(), rustls::Error> {
        let mut c = ClientConnection::new(Arc::new(client), "node-1".try_into().unwrap())?;
        let mut s = ServerConnection::new(Arc::new(server))?;
        for _ in 0..20 {
            let mut buf = Vec::new();
            while c.wants_write() {
                c.write_tls(&mut buf).unwrap();
            }
            s.read_tls(&mut buf.as_slice()).unwrap();
            s.process_new_packets()?;
            let mut buf = Vec::new();
            while s.wants_write() {
                s.write_tls(&mut buf).unwrap();
            }
            c.read_tls(&mut buf.as_slice()).unwrap();
            c.process_new_packets()?;
            if !c.is_handshaking() && !s.is_handshaking() && !c.wants_write() {
                return Ok(());
            }
        }
        panic!("handshake did not finish");
    }

    #[test]
    fn reloaded_ca_issues_leaves_trusted_by_the_original() {
        let ca = Ca::generate("fleetr-ca", t0(), Duration::from_secs(3600)).unwrap();
        let reloaded = Ca::from_pem(&ca.to_pem()).unwrap();
        assert_eq!(reloaded.cert(), ca.cert());
        assert_eq!(reloaded.not_after(), ca.not_after());
        let leaf = reloaded
            .issue("node-1", t0(), Duration::from_secs(600))
            .unwrap();
        // The leaf verifies against the ORIGINAL CA certificate.
        assert!(verify_server(ca.cert(), &leaf.cert, "node-1", t0()).is_ok());
        assert!(verify_client(ca.cert(), &leaf.cert, t0()).is_ok());
    }

    #[test]
    fn reloaded_ca_still_refuses_after_expiry() {
        let ca = Ca::generate("fleetr-ca", t0(), Duration::from_secs(100)).unwrap();
        let reloaded = Ca::from_pem(&ca.to_pem()).unwrap();
        let late = t0() + Duration::from_secs(200);
        assert!(matches!(
            reloaded.issue("n", late, Duration::from_secs(10)),
            Err(Error::CaExpired)
        ));
    }

    #[test]
    fn from_pem_rejects_bad_input() {
        let a = Ca::generate("a", t0(), Duration::from_secs(3600)).unwrap();
        let b = Ca::generate("b", t0(), Duration::from_secs(3600)).unwrap();
        let pem_a = a.to_pem();
        let pem_b = b.to_pem();
        let cert_of = |p: &str| p[..p.find("-----BEGIN PRIVATE KEY").unwrap()].to_string();
        let key_of = |p: &str| p[p.find("-----BEGIN PRIVATE KEY").unwrap()..].to_string();
        assert!(matches!(Ca::from_pem(""), Err(Error::BadPem)));
        assert!(matches!(Ca::from_pem(&cert_of(&pem_a)), Err(Error::BadPem)));
        assert!(matches!(Ca::from_pem(&key_of(&pem_a)), Err(Error::BadPem)));
        // Certificate of A with the key of B must not load.
        let mixed = format!("{}{}", cert_of(&pem_a), key_of(&pem_b));
        assert!(matches!(Ca::from_pem(&mixed), Err(Error::BadPem)));
        // A leaf certificate with its own key is not a CA.
        let leaf = a.issue("node-1", t0(), Duration::from_secs(60)).unwrap();
        let leaf_pem = format!(
            "{}{}",
            pem::encode(&pem::Pem::new("CERTIFICATE", leaf.cert.as_ref().to_vec())),
            pem::encode(&pem::Pem::new(
                "PRIVATE KEY",
                leaf.key.secret_pkcs8_der().to_vec()
            ))
        );
        assert!(matches!(Ca::from_pem(&leaf_pem), Err(Error::BadPem)));
    }

    // Handshakes check expiry against the real clock, so these certs are issued at the real now.
    #[test]
    fn mutual_tls_handshake() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let server = ca.issue("node-1", now, HOUR).unwrap();
        let client = ca.issue("node-2", now, HOUR).unwrap();
        handshake(
            client_config(ca.cert(), &client).unwrap(),
            server_config(ca.cert(), &server).unwrap(),
        )
        .unwrap();

        // A client from another CA is refused by the server.
        let other = Ca::generate("other-ca", now, DAY).unwrap();
        let foreign = other.issue("node-2", now, HOUR).unwrap();
        let cfg = client_config(ca.cert(), &foreign).unwrap();
        assert!(handshake(cfg, server_config(ca.cert(), &server).unwrap()).is_err());

        // A client without a certificate is refused: mutual auth is mandatory.
        let anon = ClientConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots(ca.cert()).unwrap())
            .with_no_client_auth();
        assert!(handshake(anon, server_config(ca.cert(), &server).unwrap()).is_err());
    }
}
