//! Built-in CA and short-lived certificates: issuing, rotation, rustls mutual-auth configs.
//!
//! Every function that depends on time takes `now` from the caller, so this crate never reads
//! the system clock. Only the rustls configs check expiry against the real clock at handshake
//! time, which is rustls' own behavior.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime};

use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    Issuer, KeyPair, KeyUsagePurpose, PublicKeyData, SerialNumber, SignatureAlgorithm,
};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::{ResolvesClientCert, WebPkiServerVerifier};
use rustls::crypto::{aws_lc_rs, CryptoProvider};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::server::{ClientHello, ResolvesServerCert, WebPkiClientVerifier};
use rustls::sign::CertifiedKey;
use rustls::{
    CertificateError, ClientConfig, DigitallySignedStruct, DistinguishedName as RootHint,
    RootCertStore, ServerConfig, SignatureScheme,
};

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
    /// The CA key is passphrase-encrypted but no passphrase was supplied.
    PassphraseRequired,
    /// The supplied passphrase does not decrypt the CA key (or the encrypted
    /// key bytes are corrupted; the two are indistinguishable). Also returned
    /// when encrypting with an empty passphrase.
    BadPassphrase,
    /// Encrypting the CA key failed (for example the system RNG was unavailable).
    EncryptionFailed,
    /// The revocation list text, or a revocation entry, is malformed.
    BadRevocationList,
    /// A Pod identity, or a certificate presented as a Pod leaf, is malformed: wrong name,
    /// wrong incarnation, or missing the Pod usage marker. See `docs/pod-mtls.md`.
    BadPodIdentity,
    /// A Service identity, or a certificate presented as a Service leaf, is malformed:
    /// wrong name or missing the Service usage marker. See `docs/pod-mtls.md`.
    BadServiceIdentity,
    /// A certificate signing request is malformed or truncated, has trailing bytes,
    /// or is larger than any CSR this crate accepts.
    BadCsr,
    /// A certificate signing request's self-signature does not verify against the
    /// public key it carries, so the requester has not proved it holds that key.
    BadCsrSignature,
    /// A certificate signing request carries a public key algorithm this crate does
    /// not issue for (only ECDSA P-384, the key [`Ca::issue_pod`] generates).
    UnsupportedCsrKey,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Cert(e) => write!(f, "certificate generation failed: {e}"),
            Error::Tls(e) => write!(f, "tls: {e}"),
            Error::BadValidity => write!(f, "invalid certificate validity"),
            Error::CaExpired => write!(f, "the CA certificate has expired"),
            Error::BadPem => write!(f, "not a CA certificate with its matching signing key"),
            Error::PassphraseRequired => {
                write!(
                    f,
                    "the CA key is passphrase-encrypted; a passphrase is required"
                )
            }
            Error::BadPassphrase => write!(f, "the passphrase does not decrypt the CA key"),
            Error::EncryptionFailed => write!(f, "encrypting the CA key failed"),
            Error::BadRevocationList => write!(f, "malformed revocation list"),
            Error::BadPodIdentity => write!(f, "malformed Pod identity"),
            Error::BadServiceIdentity => write!(f, "malformed Service identity"),
            Error::BadCsr => write!(f, "malformed certificate signing request"),
            Error::BadCsrSignature => {
                write!(f, "certificate signing request signature does not verify")
            }
            Error::UnsupportedCsrKey => {
                write!(f, "unsupported public key algorithm in signing request")
            }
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
///
/// At-rest story for the CA key: `to_pem` writes it unencrypted (store with mode 0600 on a
/// trusted host only), while `to_pem_encrypted` writes it as passphrase-encrypted PKCS#8 so a
/// leaked credentials directory alone does not expose the CA. This crate does no file I/O and
/// never logs or persists the passphrase; sourcing it is the caller's job. This crate only
/// provides the encrypted write/load form; the fleetr binary sources the passphrase from
/// the environment or a file (fleetr-project/fleetr#238).
pub struct Ca {
    issuer: Issuer<'static, KeyPair>,
    cert: CertificateDer<'static>,
    not_after: SystemTime,
}

/// What a leaf certificate may be used for, reflected in its extended key usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Usage {
    /// TLS server authentication only.
    Server,
    /// TLS client authentication only.
    Client,
    /// Both; for peers that dial and accept (Raft, API, agent traffic).
    Peer,
    /// Pod-to-Pod traffic only. The extended key usages are the same as [`Usage::Peer`]
    /// (a Pod both dials and accepts), so separation from node/agent/admin leaves comes
    /// from the Pod identity and the usage marker the verifiers in this crate check;
    /// see `docs/pod-mtls.md`. A Pod leaf is rejected by [`Trust::verify_client`] and
    /// [`Trust::verify_server`], and a non-Pod leaf is rejected by
    /// [`Trust::verify_pod_client`] and [`Trust::verify_pod_server`].
    Pod,
    /// Service traffic only: a leaf naming a Service (`svc.<name>`), held by whatever
    /// terminates traffic for that Service. Like [`Usage::Pod`] the extended key usages
    /// are the same as [`Usage::Peer`] (the holder accepts connections for the Service
    /// and may dial as it), so separation comes from the Service identity and its own
    /// usage marker; see `docs/pod-mtls.md`. A Service leaf is rejected by
    /// [`Trust::verify_client`], [`Trust::verify_server`],
    /// [`Trust::verify_pod_client`] and [`Trust::verify_pod_server`], and every
    /// non-Service leaf is rejected by [`Trust::verify_service_client`] and
    /// [`Trust::verify_service_server`]. Which Pods may hold a Service leaf, and for
    /// how long, is issuance policy decided outside this crate; this variant is the
    /// primitive only.
    Service,
}

impl Usage {
    fn ekus(self) -> Vec<ExtendedKeyUsagePurpose> {
        match self {
            Usage::Server => vec![ExtendedKeyUsagePurpose::ServerAuth],
            Usage::Client => vec![ExtendedKeyUsagePurpose::ClientAuth],
            Usage::Peer | Usage::Pod | Usage::Service => vec![
                ExtendedKeyUsagePurpose::ServerAuth,
                ExtendedKeyUsagePurpose::ClientAuth,
            ],
        }
    }
}

/// Subject organizational unit that marks a leaf as a Pod leaf. This is a marker for the
/// verifiers in this crate, not a secret: only the CA can mint a certificate carrying it
/// that chains to a trusted anchor.
const POD_OU: &str = "fleetr-pod";

/// Subject organizational unit that marks a leaf as a Service leaf, the counterpart
/// of [`POD_OU`]: a distinct marker, so a Service leaf and a Pod leaf are never
/// interchangeable even though their extended key usages match.
const SVC_OU: &str = "fleetr-svc";

/// 1-63 chars of `[a-z0-9-]`, starting and ending with an alphanumeric: the same rule
/// fleetr-api applies to resource names.
fn is_dns_label(s: &str) -> bool {
    let ok = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    !s.is_empty()
        && s.len() <= 63
        && s.bytes().all(|b| ok(b) || b == b'-')
        && ok(s.as_bytes()[0])
        && ok(s.as_bytes()[s.len() - 1])
}

/// The identity a Pod leaf is issued to: the Pod's name plus the store revision at which
/// this incarnation of the Pod was created (`ObjectMeta.create_revision` in fleetr-api,
/// which is server-owned and grows across a delete/re-create under the same name). The
/// incarnation keeps a recreated Pod from inheriting its predecessor's identity, so a
/// leaf minted for the old incarnation never verifies as the new one.
///
/// The canonical text form is `pod.<name>.r<create_revision>` (the `r` keeps the last
/// label non-numeric, so the identity is usable as a TLS server name), which is also the leaf's
/// subject CN and its single DNS SAN, so a peer can map a verified identity back to the
/// Pod incarnation without a lookup. The `pod.` prefix is a reserved namespace:
/// [`Ca::issue_with`] refuses it for non-Pod usages. There is no namespace component
/// because fleetr resources have no namespace today; if one is added, the form gains a
/// label and old leaves stop parsing, which is the safe direction.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PodIdentity {
    name: String,
    create_revision: u64,
}

impl PodIdentity {
    /// Fails with [`Error::BadPodIdentity`] when `name` is not a DNS label or
    /// `create_revision` is 0 (0 means "not stored yet", so no incarnation exists).
    pub fn new(name: impl Into<String>, create_revision: u64) -> Result<PodIdentity, Error> {
        let name = name.into();
        if !is_dns_label(&name) || create_revision == 0 {
            return Err(Error::BadPodIdentity);
        }
        Ok(PodIdentity {
            name,
            create_revision,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn create_revision(&self) -> u64 {
        self.create_revision
    }
}

impl fmt::Display for PodIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pod.{}.r{}", self.name, self.create_revision)
    }
}

impl std::str::FromStr for PodIdentity {
    type Err = Error;

    /// Parses the canonical `pod.<name>.r<create_revision>` form. Anything else —
    /// extra labels, a leading zero or sign on the revision, revision 0 — is rejected,
    /// so two different strings never name the same Pod incarnation.
    fn from_str(s: &str) -> Result<PodIdentity, Error> {
        let mut parts = s.split('.');
        let (Some("pod"), Some(name), Some(rev), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(Error::BadPodIdentity);
        };
        let Some(rev) = rev.strip_prefix('r') else {
            return Err(Error::BadPodIdentity);
        };
        if rev.is_empty()
            || !rev.bytes().all(|b| b.is_ascii_digit())
            || (rev.len() > 1 && rev.starts_with('0'))
        {
            return Err(Error::BadPodIdentity);
        }
        let create_revision: u64 = rev.parse().map_err(|_| Error::BadPodIdentity)?;
        PodIdentity::new(name, create_revision)
    }
}

/// The identity a Service leaf is issued to: the Service's name. Unlike a
/// [`PodIdentity`] it carries no create revision — a Service name is stable across
/// Pod incarnations, so the leaf names the Service itself, not whichever Pod
/// currently terminates its traffic. Which Pods may hold such a leaf, and for how
/// long, is issuance policy outside this crate (see `docs/pod-mtls.md`); this type
/// is the naming primitive only.
///
/// The canonical text form is `svc.<name>`, also the leaf's subject CN and its single
/// DNS SAN, so a peer maps a verified identity back to the Service name without a
/// lookup and can dial the Service by that name. The `svc.` prefix is a reserved
/// namespace: [`Ca::issue_with`] refuses it for non-Service usages.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ServiceIdentity {
    name: String,
}

impl ServiceIdentity {
    /// Fails with [`Error::BadServiceIdentity`] when `name` is not a DNS label
    /// (the rule fleetr-api enforces for resource names).
    pub fn new(name: impl Into<String>) -> Result<ServiceIdentity, Error> {
        let name = name.into();
        if !is_dns_label(&name) {
            return Err(Error::BadServiceIdentity);
        }
        Ok(ServiceIdentity { name })
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for ServiceIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "svc.{}", self.name)
    }
}

impl std::str::FromStr for ServiceIdentity {
    type Err = Error;

    /// Parses the canonical `svc.<name>` form. Anything else — extra labels, a
    /// non-DNS-label name, different case — is rejected, so two different strings
    /// never name the same Service.
    fn from_str(s: &str) -> Result<ServiceIdentity, Error> {
        let mut parts = s.split('.');
        let (Some("svc"), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(Error::BadServiceIdentity);
        };
        ServiceIdentity::new(name)
    }
}

/// Extracts the [`PodIdentity`] from a presented certificate. This checks only the
/// identity shape and the Pod usage marker (subject OU, CN and the single DNS SAN all
/// agreeing); it does not check the chain, expiry or revocation. Use
/// [`Trust::verify_pod_client`] / [`Trust::verify_pod_server`] for a presented leaf.
pub fn pod_identity_of(cert: &CertificateDer<'_>) -> Result<PodIdentity, Error> {
    marked_identity_of(cert, POD_OU, || Error::BadPodIdentity)
}

/// Extracts the [`ServiceIdentity`] from a presented certificate, the Service
/// counterpart of [`pod_identity_of`]: identity shape and the Service usage marker
/// only, no chain, expiry or revocation check. Use
/// [`Trust::verify_service_client`] / [`Trust::verify_service_server`] for a
/// presented leaf.
pub fn service_identity_of(cert: &CertificateDer<'_>) -> Result<ServiceIdentity, Error> {
    marked_identity_of(cert, SVC_OU, || Error::BadServiceIdentity)
}

/// The shared shape check behind [`pod_identity_of`] and [`service_identity_of`]:
/// the subject carries exactly the one usage marker `ou`, and the CN and the single
/// DNS SAN agree on an identity that parses strictly as `T`.
fn marked_identity_of<T>(
    cert: &CertificateDer<'_>,
    ou: &str,
    bad: fn() -> Error,
) -> Result<T, Error>
where
    T: std::str::FromStr<Err = Error>,
{
    let (_, parsed) = x509_parser::parse_x509_certificate(cert).map_err(|_| bad())?;
    let mut ous = parsed.subject().iter_organizational_unit();
    let marked =
        matches!(ous.next(), Some(found) if found.as_str() == Ok(ou)) && ous.next().is_none();
    if !marked {
        return Err(bad());
    }
    let cn = parsed
        .subject()
        .iter_common_name()
        .next()
        .and_then(|cn| cn.as_str().ok())
        .ok_or_else(bad)?;
    let identity: T = cn.parse()?;
    let san = parsed
        .subject_alternative_name()
        .map_err(|_| bad())?
        .ok_or_else(bad)?;
    let mut names = san.value.general_names.iter();
    let only = match (names.next(), names.next()) {
        (Some(x509_parser::extensions::GeneralName::DNSName(name)), None) => *name,
        _ => return Err(bad()),
    };
    if only != cn {
        return Err(bad());
    }
    Ok(identity)
}

/// True when `cert` carries the Pod usage marker, whatever its identity shape. The
/// node/agent/admin verifiers reject such leaves outright.
fn is_pod_leaf(cert: &CertificateDer<'_>) -> bool {
    has_ou(cert, POD_OU)
}

/// True when `cert` carries the Service usage marker, whatever its identity shape.
fn is_service_leaf(cert: &CertificateDer<'_>) -> bool {
    has_ou(cert, SVC_OU)
}

fn has_ou(cert: &CertificateDer<'_>, ou: &str) -> bool {
    let Ok((_, parsed)) = x509_parser::parse_x509_certificate(cert) else {
        return false;
    };
    let found = parsed
        .subject()
        .iter_organizational_unit()
        .any(|found| found.as_str() == Ok(ou));
    found
}

/// True when `identity` is in a reserved namespace: `pod.` for Pod incarnations and
/// `svc.` for Services. DNS names are case-insensitive, so the prefix check is too.
fn is_reserved_identity(identity: &str) -> bool {
    identity
        .get(..4)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("pod."))
        || identity
            .get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("svc."))
}

/// True when the certificate's CN or any DNS SAN is in a reserved namespace. The
/// non-Pod verifiers reject such leaves even without the Pod usage marker: another
/// issuance path sharing the CA key (the CSR-signing child issue) must not be able to
/// mint a Pod- or Service-looking leaf that node/agent/admin endpoints accept by
/// forgetting the marker. An unparseable certificate counts as reserved (fail closed).
fn has_reserved_identity(cert: &CertificateDer<'_>) -> bool {
    let Ok((_, parsed)) = x509_parser::parse_x509_certificate(cert) else {
        return true;
    };
    if parsed
        .subject()
        .iter_common_name()
        .any(|cn| cn.as_str().is_ok_and(is_reserved_identity))
    {
        return true;
    }
    match parsed.subject_alternative_name() {
        Ok(Some(san)) => san.value.general_names.iter().any(|name| {
            matches!(name, x509_parser::extensions::GeneralName::DNSName(name) if is_reserved_identity(name))
        }),
        // A SAN extension that does not parse must not slip a reserved name past.
        Err(_) => true,
        Ok(None) => false,
    }
}

/// Largest CSR [`Ca::sign_pod_csr`] / [`Ca::sign_service_csr`] accepts. A P-384 CSR is well under a kilobyte
/// even with requested extensions; the cap bounds the untrusted input before any
/// parsing, so a claimed length inside it can never drive an allocation.
const MAX_CSR_DER: usize = 16 * 1024;

// id-ecPublicKey, secp384r1 and ecdsa-with-SHA384: the one key/signature pair this
// crate issues for (`KeyPair::generate`, hence `Ca::issue_pod`, is ECDSA P-384).
const OID_EC_PUBLIC_KEY: &[u64] = &[1, 2, 840, 10045, 2, 1];
const OID_SECP384R1: &[u64] = &[1, 3, 132, 0, 34];
const OID_ECDSA_WITH_SHA384: &[u64] = &[1, 2, 840, 10045, 4, 3, 3];

/// The public key extracted from a verified CSR, in the form rcgen signs a leaf
/// for. Only the raw point is kept: everything else the CSR asked for is dropped.
struct CsrPublicKey {
    raw: Vec<u8>,
}

impl PublicKeyData for CsrPublicKey {
    fn der_bytes(&self) -> &[u8] {
        &self.raw
    }

    fn algorithm(&self) -> &'static SignatureAlgorithm {
        &rcgen::PKCS_ECDSA_P384_SHA384
    }
}

/// Parses and verifies an untrusted DER CSR and returns its public key. Nothing
/// else in the request — subject, SANs, requested extensions — is even read, so
/// none of it can leak into the leaf; the `sign_*_csr` methods stamp the authorized
/// identity itself. The parser only slices the input (no allocation from claimed
/// lengths) and the input is size-capped before it runs.
fn verify_csr(csr_der: &[u8]) -> Result<CsrPublicKey, Error> {
    use x509_parser::prelude::FromDer as _;
    if csr_der.is_empty() || csr_der.len() > MAX_CSR_DER {
        return Err(Error::BadCsr);
    }
    let (rest, csr) =
        x509_parser::certification_request::X509CertificationRequest::from_der(csr_der)
            .map_err(|_| Error::BadCsr)?;
    if !rest.is_empty() {
        return Err(Error::BadCsr);
    }
    let info = &csr.certification_request_info;
    // PKCS#10 v1 is the only version; anything else is not a request we understand.
    if info.version.0 != 0 {
        return Err(Error::BadCsr);
    }
    let oid_is = |oid: &x509_parser::der_parser::oid::Oid<'_>, want: &[u64]| {
        oid.iter()
            .is_some_and(|parts| parts.eq(want.iter().copied()))
    };
    let spki = &info.subject_pki;
    let curve_ok = spki
        .algorithm
        .parameters
        .as_ref()
        .and_then(|params| params.as_oid().ok())
        .is_some_and(|curve| oid_is(&curve, OID_SECP384R1));
    if !oid_is(&spki.algorithm.algorithm, OID_EC_PUBLIC_KEY)
        || !curve_ok
        || !oid_is(&csr.signature_algorithm.algorithm, OID_ECDSA_WITH_SHA384)
    {
        return Err(Error::UnsupportedCsrKey);
    }
    // Proof of possession: the self-signature must verify against the carried key.
    // The algorithm was pinned above, so a failure here is a bad signature, not an
    // unsupported one.
    csr.verify_signature().map_err(|_| Error::BadCsrSignature)?;
    let raw = spki.subject_public_key.data.as_ref();
    // An uncompressed P-384 point; a verified signature over a malformed point
    // must still not reach the leaf.
    if raw.len() != 97 || raw[0] != 0x04 {
        return Err(Error::BadCsr);
    }
    Ok(CsrPublicKey { raw: raw.to_vec() })
}

/// A leaf certificate for one identity, with its private key.
#[derive(Debug)]
pub struct Leaf {
    pub identity: String,
    /// Unique serial of this certificate; the name used to revoke it.
    pub serial: u128,
    pub usage: Usage,
    pub cert: CertificateDer<'static>,
    pub key: PrivatePkcs8KeyDer<'static>,
    pub not_after: SystemTime,
}

/// A Pod leaf certificate signed from a CSR by [`Ca::sign_pod_csr`]: the certificate
/// only, never a private key — the key was generated by the requester and never
/// reached the CA, so there is no key here to return or leak.
#[derive(Debug)]
pub struct PodLeafCert {
    pub identity: PodIdentity,
    /// Unique serial of this certificate; the name used to revoke it.
    pub serial: u128,
    pub cert: CertificateDer<'static>,
    pub not_after: SystemTime,
}

impl PodLeafCert {
    /// The leaf certificate as PEM text (no key; see the type docs).
    pub fn to_pem(&self) -> String {
        pem::encode(&pem::Pem::new("CERTIFICATE", self.cert.as_ref().to_vec()))
    }
}

/// A Service leaf certificate signed from a CSR by [`Ca::sign_service_csr`]: the
/// Service counterpart of [`PodLeafCert`] — the certificate only, never a private
/// key, because the key was generated by the requester and never reached the CA.
#[derive(Debug)]
pub struct ServiceLeafCert {
    pub identity: ServiceIdentity,
    /// Unique serial of this certificate; the name used to revoke it.
    pub serial: u128,
    pub cert: CertificateDer<'static>,
    pub not_after: SystemTime,
}

impl ServiceLeafCert {
    /// The leaf certificate as PEM text (no key; see the type docs).
    pub fn to_pem(&self) -> String {
        pem::encode(&pem::Pem::new("CERTIFICATE", self.cert.as_ref().to_vec()))
    }
}

/// A fresh Pod key pair and the certificate signing request for it, as generated
/// by [`generate_pod_csr`] on the Node the Pod is bound to.
///
/// `key_pem` is the private key in PEM form, for the agent's owner-only file
/// delivery into the Pod (mode 0400 on tmpfs; see `docs/pod-mtls.md`). The key
/// must never leave the Node: only `csr_der` is sent to the API server, which
/// signs it via [`Ca::sign_pod_csr`] and returns the leaf certificate. Nothing
/// secret is stored in an API object, and the key is deleted with the Pod's
/// runtime state.
pub struct PodCsrRequest {
    /// The private key as PEM text. Secret: deliver mode 0400 on tmpfs, never
    /// send it off the Node, and never log it.
    pub key_pem: String,
    /// The PKCS#10 certificate signing request in DER form, the form the API
    /// endpoint takes. Carries no identity (see [`generate_pod_csr`]).
    pub csr_der: Vec<u8>,
}

// Hand-written so the private key can never end up in a log line through a
// stray `{:?}` on the request.
impl fmt::Debug for PodCsrRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PodCsrRequest")
            .field("key_pem", &"<redacted>")
            .field("csr_der", &format_args!("{} bytes", self.csr_der.len()))
            .finish()
    }
}

/// Generates a fresh Pod key pair and a CSR for it: the agent-side half of the
/// issuance flow in `docs/pod-mtls.md`, run on the Node the Pod is bound to so
/// the private key never leaves that Node. The key is ECDSA P-384, the same
/// algorithm [`Ca::sign_pod_csr`] accepts for Pod leaves (and the one
/// [`Ca::issue_pod`] generates), so the CSR it returns signs unchanged.
///
/// The CSR asserts no identity at all: no subject CN or OU, no SANs, no
/// requested extensions — in particular no reserved-namespace (`pod.`/`svc.`)
/// name, so a generated CSR can never look pre-authorized. That is deliberate:
/// `sign_pod_csr` ignores requested identity and stamps the authorized
/// [`PodIdentity`] itself, so there is nothing for the requester to claim, and
/// this function takes no identity argument that could be mistaken for one.
/// Which Pod the leaf is for is decided by the API server's authorization of
/// the request, not by anything in the CSR.
///
/// The returned private key ([`PodCsrRequest::key_pem`]) must never leave the
/// Node; the agent delivers it into the Pod mode 0400 on tmpfs and deletes it
/// with the Pod's runtime state (see `docs/pod-mtls.md`). Only the CSR
/// ([`PodCsrRequest::csr_der`]) is sent for signing.
pub fn generate_pod_csr() -> Result<PodCsrRequest, Error> {
    let (key_pem, csr_der) = generate_identityless_csr()?;
    Ok(PodCsrRequest { key_pem, csr_der })
}

/// A fresh Service key pair and the certificate signing request for it, as
/// generated by [`generate_service_csr`] on the Node hosting an endpoint Pod
/// of the Service: the Service counterpart of [`PodCsrRequest`].
///
/// `key_pem` is the private key in PEM form, for the agent's owner-only file
/// delivery into the endpoint Pod. The key must never leave the Node: only
/// `csr_der` is sent to the API server, which signs it via
/// [`Ca::sign_service_csr`] and returns the leaf certificate. Nothing secret
/// is stored in an API object, and the key is deleted with the Pod's runtime
/// state.
pub struct ServiceCsrRequest {
    /// The private key as PEM text. Secret: deliver mode 0400 on tmpfs, never
    /// send it off the Node, and never log it.
    pub key_pem: String,
    /// The PKCS#10 certificate signing request in DER form, the form the API
    /// endpoint takes. Carries no identity (see [`generate_service_csr`]).
    pub csr_der: Vec<u8>,
}

// Hand-written so the private key can never end up in a log line through a
// stray `{:?}` on the request.
impl fmt::Debug for ServiceCsrRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServiceCsrRequest")
            .field("key_pem", &"<redacted>")
            .field("csr_der", &format_args!("{} bytes", self.csr_der.len()))
            .finish()
    }
}

/// Generates a fresh Service key pair and a CSR for it: the agent-side half of
/// the Service issuance flow, run on the Node hosting an endpoint Pod of the
/// Service so the private key never leaves that Node. The key is ECDSA P-384,
/// the same algorithm [`Ca::sign_service_csr`] accepts for Service leaves
/// (and the one [`Ca::issue_service`] generates), so the CSR it returns signs
/// unchanged.
///
/// The CSR asserts no identity at all: no subject CN or OU, no SANs, no
/// requested extensions — in particular no reserved-namespace (`pod.`/`svc.`)
/// name, so a generated CSR can never look pre-authorized. That is deliberate:
/// `sign_service_csr` ignores requested identity and stamps the authorized
/// `svc.<name>` [`ServiceIdentity`] itself, so there is nothing for the
/// requester to claim, and this function takes no identity argument that could
/// be mistaken for one. Which Service the leaf is for is decided by the API
/// server's authorization of the request, not by anything in the CSR.
///
/// The returned private key ([`ServiceCsrRequest::key_pem`]) must never leave
/// the Node; the agent delivers it into the endpoint Pod mode 0400 on tmpfs
/// and deletes it with the Pod's runtime state. Only the CSR
/// ([`ServiceCsrRequest::csr_der`]) is sent for signing.
pub fn generate_service_csr() -> Result<ServiceCsrRequest, Error> {
    let (key_pem, csr_der) = generate_identityless_csr()?;
    Ok(ServiceCsrRequest { key_pem, csr_der })
}

/// The shared key/CSR construction behind [`generate_pod_csr`] and
/// [`generate_service_csr`]: a fresh key pair and a CSR claiming no identity,
/// returned as `(key_pem, csr_der)`.
fn generate_identityless_csr() -> Result<(String, Vec<u8>), Error> {
    let key = KeyPair::generate()?;
    // Empty subject and no SANs/extensions: the CSR proves possession of the
    // key and claims nothing else. `CertificateParams::new` would otherwise
    // default the CN to rcgen's placeholder, so clear the name explicitly.
    let mut params = CertificateParams::new(Vec::<String>::new())?;
    params.distinguished_name = DistinguishedName::new();
    let csr = params.serialize_request(&key)?;
    Ok((key.serialize_pem(), csr.der().as_ref().to_vec()))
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

    /// Serializes the CA as PEM text with the signing key passphrase-encrypted:
    /// the certificate followed by an `ENCRYPTED PRIVATE KEY` block holding
    /// PBES2-encrypted PKCS#8 (scrypt + AES-256-CBC, via the `pkcs8` crate).
    /// The passphrase is supplied by the caller and is never logged or
    /// persisted here. An empty passphrase is rejected with
    /// [`Error::BadPassphrase`] rather than silently producing a key anyone
    /// can open. Load the result with [`Ca::from_pem_with_passphrase`].
    pub fn to_pem_encrypted(&self, passphrase: &[u8]) -> Result<String, Error> {
        use pkcs8::der::Decode as _;
        if passphrase.is_empty() {
            return Err(Error::BadPassphrase);
        }
        let der = self.issuer.key().serialize_der();
        let info = pkcs8::PrivateKeyInfoRef::from_der(&der).map_err(|_| Error::EncryptionFailed)?;
        let encrypted = info
            .encrypt(passphrase)
            .map_err(|_| Error::EncryptionFailed)?;
        let cert = pem::encode(&pem::Pem::new("CERTIFICATE", self.cert.as_ref().to_vec()));
        let key = pem::encode(&pem::Pem::new(
            "ENCRYPTED PRIVATE KEY",
            encrypted.as_bytes().to_vec(),
        ));
        Ok(format!("{cert}{key}"))
    }

    /// Loads a CA written by [`Ca::to_pem`]. Fails with `Error::BadPem` when the text has no
    /// certificate or no key, when the certificate is not a CA (basicConstraints CA:TRUE and
    /// keyCertSign), or when the key does not match the certificate. A passphrase-encrypted
    /// key (see [`Ca::to_pem_encrypted`]) fails with [`Error::PassphraseRequired`] here; it
    /// never falls back to a freshly generated CA.
    pub fn from_pem(text: &str) -> Result<Ca, Error> {
        Self::from_pem_with_passphrase(text, None)
    }

    /// Loads a CA written by [`Ca::to_pem`] or [`Ca::to_pem_encrypted`],
    /// auto-detecting the key form: a plaintext `PRIVATE KEY` block loads
    /// unchanged (existing deployments keep working, `passphrase` is ignored),
    /// while an `ENCRYPTED PRIVATE KEY` block is decrypted with `passphrase`.
    /// An encrypted key with no passphrase fails with
    /// [`Error::PassphraseRequired`] and a wrong passphrase with
    /// [`Error::BadPassphrase`]; neither falls back to a freshly generated CA.
    /// Other failures are `Error::BadPem`, as in [`Ca::from_pem`].
    pub fn from_pem_with_passphrase(text: &str, passphrase: Option<&[u8]>) -> Result<Ca, Error> {
        use pkcs8::der::Decode as _;
        let mut cert = None;
        let mut key = None;
        for block in pem::parse_many(text).map_err(|_| Error::BadPem)? {
            match block.tag() {
                "CERTIFICATE" if cert.is_none() => {
                    cert = Some(CertificateDer::from(block.contents().to_vec()))
                }
                "PRIVATE KEY" if key.is_none() => key = Some(KeyPair::try_from(block.contents())?),
                "ENCRYPTED PRIVATE KEY" if key.is_none() => {
                    let passphrase = passphrase.ok_or(Error::PassphraseRequired)?;
                    let encrypted = pkcs8::EncryptedPrivateKeyInfoRef::from_der(block.contents())
                        .map_err(|_| Error::BadPem)?;
                    let der = encrypted
                        .decrypt(passphrase)
                        .map_err(|_| Error::BadPassphrase)?;
                    key = Some(KeyPair::try_from(der.as_bytes())?);
                }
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

    /// Issues a [`Usage::Peer`] leaf; see [`Ca::issue_with`].
    pub fn issue(
        &self,
        identity: &str,
        now: SystemTime,
        validity: Duration,
    ) -> Result<Leaf, Error> {
        self.issue_with(identity, Usage::Peer, now, validity)
    }

    /// Issues a [`Usage::Pod`] leaf for a Pod incarnation; see `docs/pod-mtls.md`.
    pub fn issue_pod(
        &self,
        identity: &PodIdentity,
        now: SystemTime,
        validity: Duration,
    ) -> Result<Leaf, Error> {
        self.issue_with(&identity.to_string(), Usage::Pod, now, validity)
    }

    /// Issues a [`Usage::Service`] leaf for a Service; see `docs/pod-mtls.md`.
    /// Primitives only: authorizing which caller may hold a leaf for `identity`,
    /// and delivering it, is issuance policy outside this crate. Use
    /// [`Ca::sign_service_csr`] when the holder must generate its own key.
    pub fn issue_service(
        &self,
        identity: &ServiceIdentity,
        now: SystemTime,
        validity: Duration,
    ) -> Result<Leaf, Error> {
        self.issue_with(&identity.to_string(), Usage::Service, now, validity)
    }

    /// Issues a leaf certificate for `identity` (subject CN and DNS SAN) for `usage`, from
    /// `now` for `validity`. The leaf gets a random serial. The leaf's `not_after` is
    /// clamped to the CA's; once `now` reaches the CA's `not_after` this returns
    /// `Error::CaExpired`.
    ///
    /// The `pod.` and `svc.` identity namespaces are reserved (see
    /// `docs/pod-mtls.md`): [`Usage::Pod`] requires an identity that parses as a
    /// [`PodIdentity`] and stamps the Pod usage marker into the subject,
    /// [`Usage::Service`] likewise with a [`ServiceIdentity`] and the Service
    /// marker, and every other usage refuses a `pod.` or `svc.` identity, so this
    /// crate cannot mint a Pod- or Service-looking node/agent/admin leaf or a
    /// marker-less Pod/Service leaf. The verifiers enforce the same reservation on
    /// presented leaves, marker or not.
    pub fn issue_with(
        &self,
        identity: &str,
        usage: Usage,
        now: SystemTime,
        validity: Duration,
    ) -> Result<Leaf, Error> {
        let (params, serial, not_after) = self.leaf_params(identity, usage, now, validity)?;
        let key = KeyPair::generate()?;
        let cert = params.signed_by(&key, &self.issuer)?.der().clone();
        Ok(Leaf {
            identity: identity.to_string(),
            serial,
            usage,
            cert,
            key: PrivatePkcs8KeyDer::from(key.serialize_der()),
            not_after,
        })
    }

    /// Signs a Pod leaf from a DER-encoded PKCS#10 certificate signing request,
    /// without ever holding the Pod's private key: the target issuance flow in
    /// `docs/pod-mtls.md`, where the agent generates the key on the bound node.
    /// Returns only the leaf certificate ([`PodLeafCert`]).
    ///
    /// The CSR is untrusted input. Its self-signature must verify against the
    /// public key it carries ([`Error::BadCsrSignature`] otherwise), the key must
    /// be ECDSA P-384 — the only key this crate issues for, matching
    /// [`Ca::issue_pod`] ([`Error::UnsupportedCsrKey`] otherwise) — and malformed,
    /// truncated, oversized or trailing-byte input is [`Error::BadCsr`]; none of
    /// these panic or allocate from a length the input merely claims. Every
    /// identity the CSR requests is ignored — subject CN and OUs, SANs, requested
    /// extensions and EKUs, even a requested CA basic constraint: CN, the single
    /// DNS SAN, the `fleetr-pod` OU marker and the EKUs are stamped from the
    /// authorized `identity` exactly as [`Ca::issue_pod`] stamps them, so a CSR
    /// asking for another Pod, a node identity or extra SANs still yields a leaf
    /// for exactly `identity`. Authorizing that the requester may hold a leaf for
    /// `identity` is the caller's job; this primitive only binds the key to it.
    ///
    /// Validity clamping and serial allocation behave as in [`Ca::issue_pod`]:
    /// the leaf never outlives the CA, and a rejected CSR is refused before any
    /// serial is drawn.
    pub fn sign_pod_csr(
        &self,
        csr_der: &[u8],
        identity: &PodIdentity,
        now: SystemTime,
        validity: Duration,
    ) -> Result<PodLeafCert, Error> {
        let (serial, cert, not_after) =
            self.sign_csr(csr_der, &identity.to_string(), Usage::Pod, now, validity)?;
        Ok(PodLeafCert {
            identity: identity.clone(),
            serial,
            cert,
            not_after,
        })
    }

    /// Signs a Service leaf from a DER-encoded PKCS#10 certificate signing
    /// request, without ever holding the Service holder's private key: the
    /// Service counterpart of [`Ca::sign_pod_csr`], with the same untrusted-CSR
    /// handling (size bound, proof-of-possession verification, requested
    /// identity/SANs/extensions ignored) and the same validity clamping and
    /// serial allocation as [`Ca::issue_service`]. CN, the single DNS SAN, the
    /// Service OU marker and the EKUs are stamped from the authorized
    /// `identity`, so a CSR asking for another Service, a Pod or a node
    /// identity still yields a leaf for exactly `identity`. Returns only the
    /// leaf certificate ([`ServiceLeafCert`]). Authorizing that the requester
    /// may hold a leaf for `identity`, and delivering it, is the caller's job;
    /// this primitive only binds the key to it.
    pub fn sign_service_csr(
        &self,
        csr_der: &[u8],
        identity: &ServiceIdentity,
        now: SystemTime,
        validity: Duration,
    ) -> Result<ServiceLeafCert, Error> {
        let (serial, cert, not_after) = self.sign_csr(
            csr_der,
            &identity.to_string(),
            Usage::Service,
            now,
            validity,
        )?;
        Ok(ServiceLeafCert {
            identity: identity.clone(),
            serial,
            cert,
            not_after,
        })
    }

    /// The shared CSR-signing core behind [`Ca::sign_pod_csr`] and
    /// [`Ca::sign_service_csr`]: verify the untrusted CSR (a rejected CSR is
    /// refused before any serial is drawn), stamp the authorized identity via
    /// [`Ca::leaf_params`], and sign for the CSR's public key only.
    fn sign_csr(
        &self,
        csr_der: &[u8],
        identity: &str,
        usage: Usage,
        now: SystemTime,
        validity: Duration,
    ) -> Result<(u128, CertificateDer<'static>, SystemTime), Error> {
        let public_key = verify_csr(csr_der)?;
        let (params, serial, not_after) = self.leaf_params(identity, usage, now, validity)?;
        let cert = params.signed_by(&public_key, &self.issuer)?.der().clone();
        Ok((serial, cert, not_after))
    }

    /// The stamped leaf parameters shared by [`Ca::issue_with`] and the
    /// `sign_*_csr` methods, so both paths mint identical leaves apart from whose
    /// key pair it is: reserved-namespace guards, CN/SAN/OU/EKU stamping, serial
    /// allocation and validity clamping to the CA. Returns the params, the serial
    /// drawn for them, and the clamped `not_after`.
    fn leaf_params(
        &self,
        identity: &str,
        usage: Usage,
        now: SystemTime,
        validity: Duration,
    ) -> Result<(CertificateParams, u128, SystemTime), Error> {
        if now >= self.not_after {
            return Err(Error::CaExpired);
        }
        match usage {
            Usage::Pod => {
                identity.parse::<PodIdentity>()?;
            }
            Usage::Service => {
                identity.parse::<ServiceIdentity>()?;
            }
            _ if is_reserved_identity(identity) => return Err(Error::BadPodIdentity),
            _ => {}
        }
        let mut params = CertificateParams::new(vec![identity.to_string()])?;
        params.distinguished_name = DistinguishedName::new();
        params.distinguished_name.push(DnType::CommonName, identity);
        match usage {
            Usage::Pod => params
                .distinguished_name
                .push(DnType::OrganizationalUnitName, POD_OU),
            Usage::Service => params
                .distinguished_name
                .push(DnType::OrganizationalUnitName, SVC_OU),
            _ => {}
        }
        params.is_ca = IsCa::ExplicitNoCa;
        params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = usage.ekus();
        // Serial choice: random 128 bits (top bits fixed so it is a positive 16-byte integer,
        // 126 bits of entropy) instead of a persisted counter. This keeps the CA stateless, so a
        // reloaded CA never reuses a serial; a collision needs ~2^63 certificates (birthday bound).
        let mut raw = [0u8; 16];
        provider()
            .secure_random
            .fill(&mut raw)
            .map_err(|_| Error::Tls(rustls::Error::General("no randomness".into())))?;
        raw[0] = (raw[0] & 0x3f) | 0x40;
        params.serial_number = Some(SerialNumber::from_slice(&raw));
        let not_after = validity_params(&mut params, now, validity)?.min(self.not_after);
        params.not_after = not_after.into();
        Ok((params, u128::from_be_bytes(raw), not_after))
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
        self.issue_with(&leaf.identity, leaf.usage, now, validity)
            .map(Some)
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

    /// Serializes the leaf as PEM text: the certificate followed by its PKCS#8 key. Contains the
    /// private key, so callers must store it with restricted access (this crate does no file I/O).
    pub fn to_pem(&self) -> String {
        let cert = pem::encode(&pem::Pem::new("CERTIFICATE", self.cert.as_ref().to_vec()));
        let key = pem::encode(&pem::Pem::new(
            "PRIVATE KEY",
            self.key.secret_pkcs8_der().to_vec(),
        ));
        format!("{cert}{key}")
    }

    /// Loads a leaf written by [`Leaf::to_pem`]. Identity (CN), serial, usage and expiry are
    /// read back from the certificate. Fails with `Error::BadPem` when the certificate or key is
    /// missing, the certificate is a CA, or the key does not match the certificate.
    pub fn from_pem(text: &str) -> Result<Leaf, Error> {
        let mut cert = None;
        let mut key = None;
        for block in pem::parse_many(text).map_err(|_| Error::BadPem)? {
            match block.tag() {
                "CERTIFICATE" if cert.is_none() => {
                    cert = Some(CertificateDer::from(block.contents().to_vec()))
                }
                "PRIVATE KEY" if key.is_none() => key = Some(block.contents().to_vec()),
                _ => {}
            }
        }
        let (cert, key) = cert.zip(key).ok_or(Error::BadPem)?;
        let pair = KeyPair::try_from(key.as_slice())?;
        let (_, parsed) = x509_parser::parse_x509_certificate(&cert).map_err(|_| Error::BadPem)?;
        if parsed.is_ca() {
            return Err(Error::BadPem);
        }
        if parsed.public_key().subject_public_key.data.as_ref() != pair.public_key_raw() {
            return Err(Error::BadPem);
        }
        let identity = parsed
            .subject()
            .iter_common_name()
            .next()
            .and_then(|cn| cn.as_str().ok())
            .ok_or(Error::BadPem)?
            .to_string();
        let eku = parsed
            .extended_key_usage()
            .ok()
            .flatten()
            .ok_or(Error::BadPem)?
            .value;
        // A reserved-namespace identity (or a Pod/Service marker) reloads only as a
        // well-formed Pod or Service leaf; a marker-less `pod.`/`svc.` leaf minted
        // by another issuance path must not come back as
        // `Usage::Peer`/`Server`/`Client`.
        let marked =
            eku.server_auth && eku.client_auth && (is_pod_leaf(&cert) || is_service_leaf(&cert));
        if (has_reserved_identity(&cert) || is_pod_leaf(&cert) || is_service_leaf(&cert)) && !marked
        {
            return Err(Error::BadPem);
        }
        let usage = match (eku.server_auth, eku.client_auth) {
            (true, true) if is_pod_leaf(&cert) => {
                // A marked Pod leaf must also carry a well-formed Pod identity,
                // or a reload would resurrect it as something it is not. A leaf
                // carrying both markers fails here: the shape check allows
                // exactly one OU.
                pod_identity_of(&cert).map_err(|_| Error::BadPem)?;
                Usage::Pod
            }
            (true, true) if is_service_leaf(&cert) => {
                service_identity_of(&cert).map_err(|_| Error::BadPem)?;
                Usage::Service
            }
            (true, true) => Usage::Peer,
            (true, false) => Usage::Server,
            (false, true) => Usage::Client,
            _ => return Err(Error::BadPem),
        };
        let serial = serial_of(&cert).map_err(|_| Error::BadPem)?;
        let secs =
            u64::try_from(parsed.validity().not_after.timestamp()).map_err(|_| Error::BadPem)?;
        Ok(Leaf {
            identity,
            serial,
            usage,
            cert,
            key: PrivatePkcs8KeyDer::from(key),
            not_after: SystemTime::UNIX_EPOCH + Duration::from_secs(secs),
        })
    }
}

/// The serial number of a certificate as an integer (at most 16 significant bytes).
fn serial_of(cert: &CertificateDer<'_>) -> Result<u128, rustls::Error> {
    let bad = || rustls::Error::InvalidCertificate(CertificateError::BadEncoding);
    let (_, parsed) = x509_parser::parse_x509_certificate(cert).map_err(|_| bad())?;
    let raw = parsed.raw_serial();
    let raw = &raw[raw.iter().take_while(|b| **b == 0).count()..];
    if raw.len() > 16 {
        return Err(bad());
    }
    Ok(raw.iter().fold(0u128, |acc, b| (acc << 8) | u128::from(*b)))
}

/// Maximum number of entries [`RevocationList::merge_serials`] will grow a list to.
///
/// Reasoning: Pod/Service leaves live at most one hour and the issuers cap unexpired leaves at
/// 8 per Pod incarnation / Service holder, so a fetched revoked set names at most 8 serials per
/// holder whose leaf could still be presented. 65,536 entries therefore cover every unexpired
/// revoked leaf of 8,192 holders at once, while bounding a buggy or hostile server response to a
/// few megabytes of map entries (merged entries carry no identity string). Merging never prunes,
/// so a long-lived list can still reach the cap through accumulated churn; refusals are reported
/// in [`MergeSerials::refused`] rather than dropped silently, so the caller can log it and the
/// one-hour leaf expiry remains the backstop for any serial that could not be recorded.
pub const MAX_REVOCATION_ENTRIES: usize = 65_536;

/// Outcome of [`RevocationList::merge_serials`]: how many serials were newly recorded, and how
/// many were refused because the list was already at [`MAX_REVOCATION_ENTRIES`]. Serials that
/// were already present count as neither, so re-merging the same set reports `added == 0` and
/// `refused == 0` even at the cap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MergeSerials {
    pub added: usize,
    pub refused: usize,
}

/// Serials of revoked leaves, each with the identity it was issued to (for operators reading the
/// list). Serials are random 128-bit values, so a serial alone names one certificate across CAs.
/// Entries merged from a fetched serial set have an empty identity: the serial is known, the
/// holder is not.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RevocationList {
    entries: BTreeMap<u128, String>,
}

impl RevocationList {
    pub fn new() -> Self {
        Self::default()
    }

    /// Revokes `serial`. `identity` is informational and must be a single line.
    pub fn revoke(&mut self, serial: u128, identity: &str) -> Result<(), Error> {
        if identity.contains(['\n', '\r']) {
            return Err(Error::BadRevocationList);
        }
        self.entries.insert(serial, identity.to_string());
        Ok(())
    }

    pub fn revoke_leaf(&mut self, leaf: &Leaf) -> Result<(), Error> {
        self.revoke(leaf.serial, &leaf.identity)
    }

    /// Merges fetched revoked `serials` into the list, without identities. The merge is
    /// monotonic and idempotent: it only adds entries, never removes one, and a serial already
    /// present keeps its known identity, so a stale or partial fetch can never un-revoke a
    /// serial an earlier fetch (or a local [`RevocationList::revoke_leaf`]) recorded. Growth is
    /// bounded by [`MAX_REVOCATION_ENTRIES`]: once the list holds that many entries, further
    /// new serials are refused and counted in [`MergeSerials::refused`]; serials already
    /// present are unaffected by the cap. The cap bounds merging only — [`RevocationList::revoke`]
    /// and [`SharedRevocations::replace`] semantics are unchanged.
    pub fn merge_serials(&mut self, serials: impl IntoIterator<Item = u128>) -> MergeSerials {
        let mut outcome = MergeSerials::default();
        for serial in serials {
            if self.entries.contains_key(&serial) {
                continue;
            }
            if self.entries.len() >= MAX_REVOCATION_ENTRIES {
                outcome.refused += 1;
                continue;
            }
            self.entries.insert(serial, String::new());
            outcome.added += 1;
        }
        outcome
    }

    pub fn is_revoked(&self, serial: u128) -> bool {
        self.entries.contains_key(&serial)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// One line per entry: 32 hex digits, a space, the identity. Sorted by serial.
    pub fn to_text(&self) -> String {
        self.entries
            .iter()
            .map(|(serial, id)| format!("{serial:032x} {id}\n"))
            .collect()
    }

    /// Parses [`RevocationList::to_text`] output. Blank lines are skipped.
    pub fn from_text(text: &str) -> Result<Self, Error> {
        let mut list = Self::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let (serial, id) = line.split_once(' ').ok_or(Error::BadRevocationList)?;
            if serial.len() != 32 {
                return Err(Error::BadRevocationList);
            }
            let serial = u128::from_str_radix(serial, 16).map_err(|_| Error::BadRevocationList)?;
            list.revoke(serial, id)?;
        }
        Ok(list)
    }
}

/// A revocation list shared between the caller and live verifiers: revoking through any clone
/// takes effect on the next handshake without rebuilding configs.
#[derive(Debug, Clone, Default)]
pub struct SharedRevocations(Arc<RwLock<RevocationList>>);

impl SharedRevocations {
    pub fn new(list: RevocationList) -> Self {
        Self(Arc::new(RwLock::new(list)))
    }

    pub fn revoke_leaf(&self, leaf: &Leaf) -> Result<(), Error> {
        self.0
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .revoke_leaf(leaf)
    }

    /// Merges fetched revoked `serials` into the shared list under one write lock, so live
    /// verifiers see the whole fetch at once. Monotonic, idempotent and capped exactly as
    /// [`RevocationList::merge_serials`]; a non-zero [`MergeSerials::refused`] means the cap
    /// was hit and those serials are not recorded.
    pub fn merge_serials(&self, serials: impl IntoIterator<Item = u128>) -> MergeSerials {
        self.0
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .merge_serials(serials)
    }

    /// Replaces the whole list, e.g. after reloading it from disk.
    pub fn replace(&self, list: RevocationList) {
        *self.0.write().unwrap_or_else(|e| e.into_inner()) = list;
    }

    pub fn snapshot(&self) -> RevocationList {
        self.0.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn is_revoked(&self, serial: u128) -> bool {
        self.0
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_revoked(serial)
    }

    fn check(&self, cert: &CertificateDer<'_>) -> Result<(), rustls::Error> {
        if self.is_revoked(serial_of(cert)?) {
            return Err(rustls::Error::InvalidCertificate(CertificateError::Revoked));
        }
        Ok(())
    }
}

fn provider() -> Arc<CryptoProvider> {
    Arc::new(aws_lc_rs::default_provider())
}

fn general(e: impl ToString) -> Error {
    Error::Tls(rustls::Error::General(e.to_string()))
}

/// Holds the current leaf behind interior mutability, so [`LeafResolver::swap`] installs a
/// renewed leaf into live server and client configs without rebuilding them or dropping the
/// listener. In-flight handshakes keep the leaf they started with.
pub struct LeafResolver {
    current: RwLock<Arc<CertifiedKey>>,
}

impl fmt::Debug for LeafResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LeafResolver")
    }
}

impl LeafResolver {
    pub fn new(leaf: &Leaf) -> Result<Arc<LeafResolver>, Error> {
        Ok(Arc::new(LeafResolver {
            current: RwLock::new(certified(leaf)?),
        }))
    }

    /// Makes `leaf` the certificate presented from the next handshake on.
    pub fn swap(&self, leaf: &Leaf) -> Result<(), Error> {
        let next = certified(leaf)?;
        *self.current.write().unwrap_or_else(|e| e.into_inner()) = next;
        Ok(())
    }

    fn get(&self) -> Arc<CertifiedKey> {
        self.current
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

fn certified(leaf: &Leaf) -> Result<Arc<CertifiedKey>, Error> {
    let key = provider()
        .key_provider
        .load_private_key(leaf.private_key())?;
    Ok(Arc::new(CertifiedKey::new(vec![leaf.cert.clone()], key)))
}

impl ResolvesServerCert for LeafResolver {
    fn resolve(&self, _: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.get())
    }
}

impl ResolvesClientCert for LeafResolver {
    fn resolve(&self, _: &[&[u8]], _: &[SignatureScheme]) -> Option<Arc<CertifiedKey>> {
        Some(self.get())
    }

    fn has_certs(&self) -> bool {
        true
    }
}

/// The Pod counterpart of [`LeafResolver`]: holds the current leaf of one Pod
/// incarnation for [`Trust::pod_server_config`] / [`Trust::pod_client_config`], so a
/// Pod endpoint cannot accidentally present a node, Service or CA leaf. Construction
/// and [`PodLeafResolver::swap`] refuse any leaf that is not a well-formed Pod leaf
/// for the same incarnation (see [`pod_identity_of`]); a renewal keeps the identity
/// and swaps in, a leaf for another Pod or another incarnation does not. The
/// resolvers re-check the leaf before presenting it, so even a leaf that somehow
/// bypassed those checks is never presented.
pub struct PodLeafResolver {
    inner: Arc<LeafResolver>,
    identity: PodIdentity,
}

impl fmt::Debug for PodLeafResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PodLeafResolver")
    }
}

impl PodLeafResolver {
    /// Fails with [`Error::BadPodIdentity`] when `leaf` is not a well-formed Pod
    /// leaf. The incarnation it names is pinned for the resolver's lifetime.
    pub fn new(leaf: &Leaf) -> Result<Arc<PodLeafResolver>, Error> {
        Ok(Arc::new(PodLeafResolver {
            identity: pod_identity_of(&leaf.cert)?,
            inner: LeafResolver::new(leaf)?,
        }))
    }

    /// Makes `leaf` — a renewal of the same Pod incarnation — the certificate
    /// presented from the next handshake on. A non-Pod leaf, or a Pod leaf for a
    /// different incarnation, is refused with [`Error::BadPodIdentity`] and the
    /// current leaf stays in place.
    pub fn swap(&self, leaf: &Leaf) -> Result<(), Error> {
        if pod_identity_of(&leaf.cert)? != self.identity {
            return Err(Error::BadPodIdentity);
        }
        self.inner.swap(leaf)
    }

    /// The Pod incarnation this resolver presents.
    pub fn identity(&self) -> &PodIdentity {
        &self.identity
    }

    fn get(&self) -> Option<Arc<CertifiedKey>> {
        let key = self.inner.get();
        // Defense in depth: `new`/`swap` already refuse non-Pod leaves, but the
        // leaf is checked again here so presenting one is impossible even if a
        // future change lets one in.
        match key.cert.first() {
            Some(cert) if pod_identity_of(cert).ok().as_ref() == Some(&self.identity) => Some(key),
            _ => None,
        }
    }
}

impl ResolvesServerCert for PodLeafResolver {
    fn resolve(&self, _: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        self.get()
    }
}

impl ResolvesClientCert for PodLeafResolver {
    fn resolve(&self, _: &[&[u8]], _: &[SignatureScheme]) -> Option<Arc<CertifiedKey>> {
        self.get()
    }

    fn has_certs(&self) -> bool {
        self.get().is_some()
    }
}

/// The Service counterpart of [`LeafResolver`]: holds the current leaf of one
/// Service for [`Trust::service_server_config`] / [`Trust::service_client_config`],
/// so a Service endpoint cannot accidentally present a Pod, node or CA leaf.
/// Construction and [`ServiceLeafResolver::swap`] refuse any leaf that is not a
/// well-formed Service leaf for the same Service (see [`service_identity_of`]); a
/// renewal keeps the identity and swaps in, a leaf for another Service does not.
/// The resolvers re-check the leaf before presenting it, so even a leaf that
/// somehow bypassed those checks is never presented.
pub struct ServiceLeafResolver {
    inner: Arc<LeafResolver>,
    identity: ServiceIdentity,
}

impl fmt::Debug for ServiceLeafResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ServiceLeafResolver")
    }
}

impl ServiceLeafResolver {
    /// Fails with [`Error::BadServiceIdentity`] when `leaf` is not a well-formed
    /// Service leaf. The Service it names is pinned for the resolver's lifetime.
    pub fn new(leaf: &Leaf) -> Result<Arc<ServiceLeafResolver>, Error> {
        Ok(Arc::new(ServiceLeafResolver {
            identity: service_identity_of(&leaf.cert)?,
            inner: LeafResolver::new(leaf)?,
        }))
    }

    /// Makes `leaf` — a renewal for the same Service — the certificate presented
    /// from the next handshake on. A non-Service leaf, or a Service leaf for a
    /// different Service, is refused with [`Error::BadServiceIdentity`] and the
    /// current leaf stays in place.
    pub fn swap(&self, leaf: &Leaf) -> Result<(), Error> {
        if service_identity_of(&leaf.cert)? != self.identity {
            return Err(Error::BadServiceIdentity);
        }
        self.inner.swap(leaf)
    }

    /// The Service this resolver presents.
    pub fn identity(&self) -> &ServiceIdentity {
        &self.identity
    }

    fn get(&self) -> Option<Arc<CertifiedKey>> {
        let key = self.inner.get();
        // Defense in depth: `new`/`swap` already refuse non-Service leaves, but
        // the leaf is checked again here so presenting one is impossible even if
        // a future change lets one in.
        match key.cert.first() {
            Some(cert) if service_identity_of(cert).ok().as_ref() == Some(&self.identity) => {
                Some(key)
            }
            _ => None,
        }
    }
}

impl ResolvesServerCert for ServiceLeafResolver {
    fn resolve(&self, _: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        self.get()
    }
}

impl ResolvesClientCert for ServiceLeafResolver {
    fn resolve(&self, _: &[&[u8]], _: &[SignatureScheme]) -> Option<Arc<CertifiedKey>> {
        self.get()
    }

    fn has_certs(&self) -> bool {
        self.get().is_some()
    }
}

/// What a peer trusts: one or more CA certificates (several during a CA rotation window) and a
/// shared revocation list. Verification here and in the rustls configs it builds use the same
/// rules: chain to any anchor, extended key usage matching the direction, not expired, not
/// revoked.
#[derive(Debug, Clone)]
pub struct Trust {
    roots: Arc<RootCertStore>,
    revoked: SharedRevocations,
}

impl Trust {
    /// Trusts exactly `anchors`. For a rotation, pass old and new CA certificates for the
    /// overlap window and only the new one afterwards.
    pub fn new(anchors: &[CertificateDer<'static>]) -> Result<Trust, Error> {
        if anchors.is_empty() {
            return Err(general("empty trust bundle"));
        }
        let mut roots = RootCertStore::empty();
        for anchor in anchors {
            roots.add(anchor.clone())?;
        }
        Ok(Trust {
            roots: Arc::new(roots),
            revoked: SharedRevocations::default(),
        })
    }

    /// Uses `revoked` (shared with the caller) as this trust's revocation list.
    pub fn with_revocations(mut self, revoked: SharedRevocations) -> Trust {
        self.revoked = revoked;
        self
    }

    pub fn revocations(&self) -> &SharedRevocations {
        &self.revoked
    }

    fn client_verifier(&self) -> Result<Arc<RevokingClientVerifier>, Error> {
        self.client_verifier_for(Endpoint::Node)
    }

    fn client_verifier_for(
        &self,
        endpoint: Endpoint,
    ) -> Result<Arc<RevokingClientVerifier>, Error> {
        let inner = WebPkiClientVerifier::builder_with_provider(self.roots.clone(), provider())
            .build()
            .map_err(general)?;
        Ok(Arc::new(RevokingClientVerifier {
            inner,
            revoked: self.revoked.clone(),
            endpoint,
        }))
    }

    fn server_verifier(&self) -> Result<Arc<RevokingServerVerifier>, Error> {
        self.server_verifier_for(Endpoint::Node)
    }

    fn server_verifier_for(
        &self,
        endpoint: Endpoint,
    ) -> Result<Arc<RevokingServerVerifier>, Error> {
        let inner = WebPkiServerVerifier::builder_with_provider(self.roots.clone(), provider())
            .build()
            .map_err(general)?;
        Ok(Arc::new(RevokingServerVerifier {
            inner,
            revoked: self.revoked.clone(),
            endpoint,
        }))
    }

    /// Checks that `cert` chains to a trusted CA, is valid at `now` for client authentication
    /// and is not revoked.
    pub fn verify_client(&self, cert: &CertificateDer<'_>, now: SystemTime) -> Result<(), Error> {
        self.client_verifier()?
            .verify_client_cert(cert, &[], unix(now))?;
        Ok(())
    }

    /// Checks that `cert` chains to a trusted CA, is valid at `now`, names `identity`, allows
    /// server authentication and is not revoked.
    pub fn verify_server(
        &self,
        cert: &CertificateDer<'_>,
        identity: &str,
        now: SystemTime,
    ) -> Result<(), Error> {
        let name = ServerName::try_from(identity.to_string()).map_err(general)?;
        self.server_verifier()?
            .verify_server_cert(cert, &[], &name, &[], unix(now))?;
        Ok(())
    }

    /// Checks that `cert` is a Pod leaf chaining to a trusted CA, valid at `now` for
    /// client authentication and not revoked, and returns the Pod incarnation it names.
    /// A node/agent/admin leaf is rejected even though it chains to the same CA.
    pub fn verify_pod_client(
        &self,
        cert: &CertificateDer<'_>,
        now: SystemTime,
    ) -> Result<PodIdentity, Error> {
        self.client_verifier_for(Endpoint::Pod)?
            .verify_client_cert(cert, &[], unix(now))?;
        pod_identity_of(cert)
    }

    /// Checks that `cert` is a Pod leaf for exactly `identity`, chaining to a trusted
    /// CA, valid at `now` for server authentication and not revoked. A leaf for another
    /// incarnation of the same Pod name is rejected.
    pub fn verify_pod_server(
        &self,
        cert: &CertificateDer<'_>,
        identity: &PodIdentity,
        now: SystemTime,
    ) -> Result<(), Error> {
        let name = ServerName::try_from(identity.to_string()).map_err(general)?;
        self.server_verifier_for(Endpoint::Pod)?
            .verify_server_cert(cert, &[], &name, &[], unix(now))?;
        Ok(())
    }

    /// Checks that `cert` is a Service leaf chaining to a trusted CA, valid at `now`
    /// for client authentication and not revoked, and returns the Service it names.
    /// A Pod or node/agent/admin leaf is rejected even though it chains to the same
    /// CA.
    pub fn verify_service_client(
        &self,
        cert: &CertificateDer<'_>,
        now: SystemTime,
    ) -> Result<ServiceIdentity, Error> {
        self.client_verifier_for(Endpoint::Service)?
            .verify_client_cert(cert, &[], unix(now))?;
        service_identity_of(cert)
    }

    /// Checks that `cert` is a Service leaf for exactly `identity`, chaining to a
    /// trusted CA, valid at `now` for server authentication and not revoked. A leaf
    /// for another Service is rejected.
    pub fn verify_service_server(
        &self,
        cert: &CertificateDer<'_>,
        identity: &ServiceIdentity,
        now: SystemTime,
    ) -> Result<(), Error> {
        let name = ServerName::try_from(identity.to_string()).map_err(general)?;
        self.server_verifier_for(Endpoint::Service)?
            .verify_server_cert(cert, &[], &name, &[], unix(now))?;
        Ok(())
    }

    /// Server config that presents the resolver's current leaf and requires a client
    /// certificate that passes [`Trust::verify_client`].
    pub fn server_config(&self, leaf: &Arc<LeafResolver>) -> Result<ServerConfig, Error> {
        self.server_config_for(leaf.clone(), Endpoint::Node)
    }

    /// Client config that trusts only this bundle (minus revoked leaves) and presents the
    /// resolver's current leaf as its client certificate.
    pub fn client_config(&self, leaf: &Arc<LeafResolver>) -> Result<ClientConfig, Error> {
        self.client_config_for(leaf.clone(), Endpoint::Node)
    }

    /// Pod server config: presents the resolver's Pod leaf and requires a client
    /// certificate that passes [`Trust::verify_pod_client`], so a node, Service or
    /// CA leaf is rejected as a peer even though it chains to the same CA. This is
    /// the config a Pod endpoint accepts with; the node [`Trust::server_config`]
    /// rejects Pod leaves in both directions.
    pub fn pod_server_config(&self, leaf: &Arc<PodLeafResolver>) -> Result<ServerConfig, Error> {
        self.server_config_for(leaf.clone(), Endpoint::Pod)
    }

    /// Pod client config: trusts only this bundle (minus revoked leaves), presents
    /// the resolver's Pod leaf as its client certificate, and requires the server
    /// leaf to pass [`Trust::verify_pod_server`] for the dialed Pod identity, so a
    /// node or Service leaf cannot impersonate the Pod being dialed.
    pub fn pod_client_config(&self, leaf: &Arc<PodLeafResolver>) -> Result<ClientConfig, Error> {
        self.client_config_for(leaf.clone(), Endpoint::Pod)
    }

    /// Service server config: presents the resolver's Service leaf and requires a
    /// client certificate that passes [`Trust::verify_service_client`], so a Pod,
    /// node or CA leaf is rejected as a peer even though it chains to the same CA.
    /// Session resumption is disabled, as in every config this crate builds. This
    /// is the config a Service endpoint accepts with; the node
    /// [`Trust::server_config`] rejects Service leaves in both directions.
    pub fn service_server_config(
        &self,
        leaf: &Arc<ServiceLeafResolver>,
    ) -> Result<ServerConfig, Error> {
        self.server_config_for(leaf.clone(), Endpoint::Service)
    }

    /// Service client config: trusts only this bundle (minus revoked leaves),
    /// presents the resolver's Service leaf as its client certificate, and
    /// requires the server leaf to pass [`Trust::verify_service_server`] for the
    /// dialed Service identity, so a Pod or node leaf cannot impersonate the
    /// Service being dialed. Session resumption is disabled.
    pub fn service_client_config(
        &self,
        leaf: &Arc<ServiceLeafResolver>,
    ) -> Result<ClientConfig, Error> {
        self.client_config_for(leaf.clone(), Endpoint::Service)
    }

    fn server_config_for(
        &self,
        leaf: Arc<dyn ResolvesServerCert>,
        endpoint: Endpoint,
    ) -> Result<ServerConfig, Error> {
        let mut config = ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()?
            .with_client_cert_verifier(self.client_verifier_for(endpoint)?)
            .with_cert_resolver(leaf);
        // Session resumption skips certificate verification, so a resumed session would outlive
        // a revocation, a CA rotation and the leaf's expiry. Every connection is verified in full.
        config.session_storage = Arc::new(rustls::server::NoServerSessionStorage {});
        config.send_tls13_tickets = 0;
        Ok(config)
    }

    fn client_config_for(
        &self,
        leaf: Arc<dyn ResolvesClientCert>,
        endpoint: Endpoint,
    ) -> Result<ClientConfig, Error> {
        let mut config = ClientConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()?
            .dangerous()
            .with_custom_certificate_verifier(self.server_verifier_for(endpoint)?)
            .with_client_cert_resolver(leaf);
        // See `server_config`: no resumption, so every connection re-verifies the server.
        config.resumption = rustls::client::Resumption::disabled();
        Ok(config)
    }
}

/// Which kind of endpoint a verifier guards, selecting the usage separation:
/// `Node` rejects Pod and Service leaves (node/agent/admin endpoints), `Pod`
/// requires a well-formed Pod leaf, `Service` a well-formed Service leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Node,
    Pod,
    Service,
}

#[derive(Debug)]
struct RevokingClientVerifier {
    inner: Arc<dyn ClientCertVerifier>,
    revoked: SharedRevocations,
    endpoint: Endpoint,
}

/// Usage separation, checked after chain/EKU/expiry: a Pod endpoint accepts only
/// well-formed Pod leaves and a Service endpoint only well-formed Service leaves,
/// so neither leaf kind verifies as the other; a node/agent/admin endpoint rejects
/// both outright — by the usage markers and by the reserved `pod.`/`svc.` identity
/// namespaces, so a marker-less reserved-identity leaf from another issuance path
/// is refused too.
fn check_usage(cert: &CertificateDer<'_>, endpoint: Endpoint) -> Result<(), rustls::Error> {
    let bad = || {
        rustls::Error::InvalidCertificate(CertificateError::Other(rustls::OtherError(Arc::new(
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "certificate usage does not match this endpoint",
            ),
        ))))
    };
    match endpoint {
        Endpoint::Pod => {
            pod_identity_of(cert).map_err(|_| bad())?;
        }
        Endpoint::Service => {
            service_identity_of(cert).map_err(|_| bad())?;
        }
        Endpoint::Node
            if is_pod_leaf(cert) || is_service_leaf(cert) || has_reserved_identity(cert) =>
        {
            return Err(bad());
        }
        Endpoint::Node => {}
    }
    Ok(())
}

impl ClientCertVerifier for RevokingClientVerifier {
    fn offer_client_auth(&self) -> bool {
        self.inner.offer_client_auth()
    }

    fn client_auth_mandatory(&self) -> bool {
        self.inner.client_auth_mandatory()
    }

    fn root_hint_subjects(&self) -> &[RootHint] {
        self.inner.root_hint_subjects()
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        let ok = self
            .inner
            .verify_client_cert(end_entity, intermediates, now)?;
        check_usage(end_entity, self.endpoint)?;
        self.revoked.check(end_entity)?;
        Ok(ok)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
    }
}

#[derive(Debug)]
struct RevokingServerVerifier {
    inner: Arc<WebPkiServerVerifier>,
    revoked: SharedRevocations,
    endpoint: Endpoint,
}

impl ServerCertVerifier for RevokingServerVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let ok = self.inner.verify_server_cert(
            end_entity,
            intermediates,
            server_name,
            ocsp_response,
            now,
        )?;
        check_usage(end_entity, self.endpoint)?;
        self.revoked.check(end_entity)?;
        Ok(ok)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
    }
}

/// Server config that presents `leaf` and requires a client certificate signed by `ca`.
/// The leaf is fixed; use [`Trust::server_config`] with a [`LeafResolver`] to hot-swap renewed
/// leaves into a live listener.
pub fn server_config(ca: &CertificateDer<'static>, leaf: &Leaf) -> Result<ServerConfig, Error> {
    Trust::new(std::slice::from_ref(ca))?.server_config(&LeafResolver::new(leaf)?)
}

/// Client config that trusts only `ca` and presents `leaf` as its client certificate.
pub fn client_config(ca: &CertificateDer<'static>, leaf: &Leaf) -> Result<ClientConfig, Error> {
    Trust::new(std::slice::from_ref(ca))?.client_config(&LeafResolver::new(leaf)?)
}

/// Pod server config that presents the Pod `leaf` and requires a Pod client
/// certificate signed by `ca`; see [`Trust::pod_server_config`]. Fails with
/// [`Error::BadPodIdentity`] when `leaf` is not a Pod leaf. The leaf is fixed; use
/// [`Trust::pod_server_config`] with a [`PodLeafResolver`] to hot-swap renewals.
pub fn pod_server_config(ca: &CertificateDer<'static>, leaf: &Leaf) -> Result<ServerConfig, Error> {
    Trust::new(std::slice::from_ref(ca))?.pod_server_config(&PodLeafResolver::new(leaf)?)
}

/// Pod client config that trusts only `ca` and presents the Pod `leaf` as its
/// client certificate; see [`Trust::pod_client_config`]. Fails with
/// [`Error::BadPodIdentity`] when `leaf` is not a Pod leaf.
pub fn pod_client_config(ca: &CertificateDer<'static>, leaf: &Leaf) -> Result<ClientConfig, Error> {
    Trust::new(std::slice::from_ref(ca))?.pod_client_config(&PodLeafResolver::new(leaf)?)
}

/// Service server config that presents the Service `leaf` and requires a Service
/// client certificate signed by `ca`; see [`Trust::service_server_config`]. Fails
/// with [`Error::BadServiceIdentity`] when `leaf` is not a Service leaf. The leaf
/// is fixed; use [`Trust::service_server_config`] with a [`ServiceLeafResolver`]
/// to hot-swap renewals.
pub fn service_server_config(
    ca: &CertificateDer<'static>,
    leaf: &Leaf,
) -> Result<ServerConfig, Error> {
    Trust::new(std::slice::from_ref(ca))?.service_server_config(&ServiceLeafResolver::new(leaf)?)
}

/// Service client config that trusts only `ca` and presents the Service `leaf` as
/// its client certificate; see [`Trust::service_client_config`]. Fails with
/// [`Error::BadServiceIdentity`] when `leaf` is not a Service leaf.
pub fn service_client_config(
    ca: &CertificateDer<'static>,
    leaf: &Leaf,
) -> Result<ClientConfig, Error> {
    Trust::new(std::slice::from_ref(ca))?.service_client_config(&ServiceLeafResolver::new(leaf)?)
}

/// Checks that `cert` chains to `ca` and is valid at `now` for client authentication.
pub fn verify_client(
    ca: &CertificateDer<'static>,
    cert: &CertificateDer<'_>,
    now: SystemTime,
) -> Result<(), Error> {
    Trust::new(std::slice::from_ref(ca))?.verify_client(cert, now)
}

/// Checks that `cert` chains to `ca`, is valid at `now` and names `identity`, for server
/// authentication.
pub fn verify_server(
    ca: &CertificateDer<'static>,
    cert: &CertificateDer<'_>,
    identity: &str,
    now: SystemTime,
) -> Result<(), Error> {
    Trust::new(std::slice::from_ref(ca))?.verify_server(cert, identity, now)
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
    fn handshake(
        client: ClientConfig,
        server: ServerConfig,
    ) -> Result<(ClientConnection, ServerConnection), rustls::Error> {
        handshake_named(client, server, "node-1")
    }

    /// [`handshake`] dialing `server_name` instead of the node tests' `node-1`.
    fn handshake_named(
        client: ClientConfig,
        server: ServerConfig,
        server_name: &str,
    ) -> Result<(ClientConnection, ServerConnection), rustls::Error> {
        let mut c = ClientConnection::new(
            Arc::new(client),
            server_name.to_string().try_into().unwrap(),
        )?;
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
                return Ok((c, s));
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

    #[test]
    fn encrypted_ca_pem_round_trips_with_passphrase() {
        use pkcs8::der::Decode as _;
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let text = ca.to_pem_encrypted(b"correct horse").unwrap();
        // The stored key is the encrypted PKCS#8 structure, not a plain
        // private key: it carries the encrypted tag, parses as
        // EncryptedPrivateKeyInfo, and does not parse as a plaintext key.
        // This fails if the stored bytes are ever actually plaintext.
        assert!(text.contains("-----BEGIN ENCRYPTED PRIVATE KEY-----"));
        assert!(!text.contains("-----BEGIN PRIVATE KEY-----"));
        let blocks = pem::parse_many(&text).unwrap();
        let key_block = blocks
            .iter()
            .find(|b| b.tag() == "ENCRYPTED PRIVATE KEY")
            .unwrap();
        assert!(
            pkcs8::EncryptedPrivateKeyInfoRef::from_der(key_block.contents()).is_ok(),
            "stored key must be EncryptedPrivateKeyInfo"
        );
        assert!(KeyPair::try_from(key_block.contents()).is_err());
        // The plaintext key DER must not appear inside the encrypted form.
        let plain_der = ca.issuer.key().serialize_der();
        assert!(
            !key_block
                .contents()
                .windows(plain_der.len())
                .any(|w| w == plain_der.as_slice()),
            "plaintext key DER leaked into the encrypted form"
        );

        let reloaded = Ca::from_pem_with_passphrase(&text, Some(b"correct horse")).unwrap();
        assert_eq!(reloaded.cert(), ca.cert());
        assert_eq!(reloaded.not_after(), ca.not_after());
        // Leaves issued by the reloaded CA verify against the original cert:
        // the same key pair came back, not a freshly generated CA.
        let leaf = reloaded.issue("node-1", t0(), HOUR).unwrap();
        verify_server(ca.cert(), &leaf.cert, "node-1", t0()).unwrap();
        verify_client(ca.cert(), &leaf.cert, t0()).unwrap();
    }

    #[test]
    fn encrypted_ca_pem_rejects_missing_and_wrong_passphrase() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let text = ca.to_pem_encrypted(b"correct horse").unwrap();
        assert!(matches!(
            Ca::from_pem(&text),
            Err(Error::PassphraseRequired)
        ));
        assert!(matches!(
            Ca::from_pem_with_passphrase(&text, None),
            Err(Error::PassphraseRequired)
        ));
        assert!(matches!(
            Ca::from_pem_with_passphrase(&text, Some(b"wrong horse")),
            Err(Error::BadPassphrase)
        ));
        assert!(matches!(
            Ca::from_pem_with_passphrase(&text, Some(b"")),
            Err(Error::BadPassphrase)
        ));
        // Encrypting with an empty passphrase is refused up front.
        assert!(matches!(
            ca.to_pem_encrypted(b""),
            Err(Error::BadPassphrase)
        ));
    }

    #[test]
    fn plaintext_ca_pem_still_loads_with_or_without_passphrase() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let text = ca.to_pem();
        for passphrase in [None, Some(b"unused".as_slice())] {
            let reloaded = Ca::from_pem_with_passphrase(&text, passphrase).unwrap();
            assert_eq!(reloaded.cert(), ca.cert());
        }
    }

    fn is_revoked_err(r: Result<(), Error>) -> bool {
        matches!(
            r,
            Err(Error::Tls(rustls::Error::InvalidCertificate(
                CertificateError::Revoked
            )))
        )
    }

    #[test]
    fn usage_is_enforced_in_both_directions() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let client_only = ca.issue_with("node-1", Usage::Client, t0(), HOUR).unwrap();
        let server_only = ca.issue_with("node-1", Usage::Server, t0(), HOUR).unwrap();
        let peer = ca.issue("node-1", t0(), HOUR).unwrap();
        assert_eq!(peer.usage, Usage::Peer);

        verify_client(ca.cert(), &client_only.cert, t0()).unwrap();
        verify_server(ca.cert(), &server_only.cert, "node-1", t0()).unwrap();
        // A client-only leaf cannot act as a server, a server-only leaf cannot act as a client.
        assert!(matches!(
            verify_server(ca.cert(), &client_only.cert, "node-1", t0()),
            Err(Error::Tls(rustls::Error::InvalidCertificate(_)))
        ));
        assert!(matches!(
            verify_client(ca.cert(), &server_only.cert, t0()),
            Err(Error::Tls(rustls::Error::InvalidCertificate(_)))
        ));
        // Peer does both.
        verify_client(ca.cert(), &peer.cert, t0()).unwrap();
        verify_server(ca.cert(), &peer.cert, "node-1", t0()).unwrap();
        // Renewal keeps the usage.
        let renewed = ca.renew(&client_only, t0() + HOUR, HOUR, HOUR).unwrap();
        assert_eq!(renewed.unwrap().usage, Usage::Client);
    }

    #[test]
    fn serials_are_unique_and_match_the_certificate() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let a = ca.issue("node-1", t0(), HOUR).unwrap();
        let b = ca.issue("node-1", t0(), HOUR).unwrap();
        assert_ne!(a.serial, b.serial);
        assert_eq!(serial_of(&a.cert).unwrap(), a.serial);
        assert_eq!(serial_of(&b.cert).unwrap(), b.serial);
        assert_ne!(a.serial, 0);
    }

    #[test]
    fn revoked_leaf_fails_verification_before_expiry() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let bad = ca.issue("node-1", t0(), HOUR).unwrap();
        let good = ca.issue("node-2", t0(), HOUR).unwrap();
        let revoked = SharedRevocations::default();
        let trust = Trust::new(&[ca.cert().clone()])
            .unwrap()
            .with_revocations(revoked.clone());
        trust.verify_client(&bad.cert, t0()).unwrap();
        trust.verify_server(&bad.cert, "node-1", t0()).unwrap();

        revoked.revoke_leaf(&bad).unwrap();
        // Still inside its validity, yet rejected in both directions; other leaves unaffected.
        assert!(is_revoked_err(trust.verify_client(&bad.cert, t0())));
        assert!(is_revoked_err(trust.verify_server(
            &bad.cert,
            "node-1",
            t0()
        )));
        trust.verify_client(&good.cert, t0()).unwrap();
        // The legacy free functions have no list and still accept it.
        verify_client(ca.cert(), &bad.cert, t0()).unwrap();
    }

    #[test]
    fn revocation_list_round_trips_and_rejects_garbage() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let a = ca.issue("node-1", t0(), HOUR).unwrap();
        let b = ca.issue("node with space", t0(), HOUR).unwrap();
        let mut list = RevocationList::new();
        list.revoke_leaf(&a).unwrap();
        list.revoke_leaf(&b).unwrap();
        let back = RevocationList::from_text(&list.to_text()).unwrap();
        assert_eq!(back, list);
        assert!(back.is_revoked(a.serial) && back.is_revoked(b.serial));
        assert!(!back.is_revoked(a.serial ^ 1));
        assert!(list.revoke(1, "two\nlines").is_err());
        for bad in ["zz node", "00ff node", "nospace", &format!("{:032x}", 5u8)] {
            assert!(matches!(
                RevocationList::from_text(bad),
                Err(Error::BadRevocationList)
            ));
        }
        assert!(RevocationList::from_text("").unwrap().is_empty());
    }

    #[test]
    fn merge_serials_is_monotonic_idempotent_and_keeps_identities() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let known = ca.issue("node-1", t0(), HOUR).unwrap();
        let mut list = RevocationList::new();
        list.revoke_leaf(&known).unwrap();

        // A fetched set overlapping a locally revoked leaf: only the new serials are added,
        // the known identity is not overwritten with the merged empty one.
        let outcome = list.merge_serials([known.serial, 111, 222]);
        assert_eq!(
            outcome,
            MergeSerials {
                added: 2,
                refused: 0
            }
        );
        assert_eq!(list.entries[&known.serial], "node-1");
        assert_eq!(list.entries[&111], "");
        assert_eq!(list.len(), 3);

        // Idempotent, including duplicates inside one merge.
        assert_eq!(
            list.merge_serials([known.serial, 111, 222]),
            MergeSerials {
                added: 0,
                refused: 0
            }
        );
        assert_eq!(
            list.merge_serials([333, 333]),
            MergeSerials {
                added: 1,
                refused: 0
            }
        );
        assert_eq!(list.len(), 4);

        // Monotonic: a later fetch omitting earlier serials never un-revokes them.
        assert_eq!(
            list.merge_serials([444]),
            MergeSerials {
                added: 1,
                refused: 0
            }
        );
        for serial in [known.serial, 111, 222, 333, 444] {
            assert!(list.is_revoked(serial), "serial {serial} un-revoked");
        }

        // Identity-less merged entries round-trip through the text form unchanged.
        let text = list.to_text();
        assert!(text.contains(&format!("{:032x} \n", 111u128)));
        assert_eq!(RevocationList::from_text(&text).unwrap(), list);
    }

    #[test]
    fn merge_serials_refuses_past_the_cap_and_reports_it() {
        let mut list = RevocationList::new();
        let fill = list.merge_serials(0..(MAX_REVOCATION_ENTRIES as u128 - 1));
        assert_eq!(
            fill,
            MergeSerials {
                added: MAX_REVOCATION_ENTRIES - 1,
                refused: 0
            }
        );
        // Exactly at the cap the last serial fits; the next new one is refused, not recorded.
        let outcome = list.merge_serials([u128::MAX - 1, u128::MAX]);
        assert_eq!(
            outcome,
            MergeSerials {
                added: 1,
                refused: 1
            }
        );
        assert_eq!(list.len(), MAX_REVOCATION_ENTRIES);
        assert!(list.is_revoked(u128::MAX - 1));
        assert!(!list.is_revoked(u128::MAX));
        // At the cap, already-present serials are neither added nor refused, and a repeated
        // refused serial is reported again rather than silently absorbed.
        assert_eq!(
            list.merge_serials([0, u128::MAX - 1]),
            MergeSerials {
                added: 0,
                refused: 0
            }
        );
        assert_eq!(
            list.merge_serials([u128::MAX]),
            MergeSerials {
                added: 0,
                refused: 1
            }
        );
        assert_eq!(list.len(), MAX_REVOCATION_ENTRIES);
    }

    #[test]
    fn merged_serial_is_rejected_by_a_live_trust_verifier() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let bad = ca.issue("node-1", t0(), HOUR).unwrap();
        let good = ca.issue("node-2", t0(), HOUR).unwrap();
        let revoked = SharedRevocations::default();
        let trust = Trust::new(&[ca.cert().clone()])
            .unwrap()
            .with_revocations(revoked.clone());
        trust.verify_client(&bad.cert, t0()).unwrap();

        // The serial arrives by fetch after the config was built, with no identity attached.
        let outcome = revoked.merge_serials([bad.serial]);
        assert_eq!(
            outcome,
            MergeSerials {
                added: 1,
                refused: 0
            }
        );
        assert!(is_revoked_err(trust.verify_client(&bad.cert, t0())));
        assert!(is_revoked_err(trust.verify_server(
            &bad.cert,
            "node-1",
            t0()
        )));
        trust.verify_client(&good.cert, t0()).unwrap();
        // A later fetch that omits the serial does not resurrect the leaf.
        revoked.merge_serials([good.serial ^ 1]);
        assert!(is_revoked_err(trust.verify_client(&bad.cert, t0())));
    }

    #[test]
    fn two_cas_verify_during_rotation_and_old_fails_after() {
        let old = Ca::generate("old", t0(), DAY).unwrap();
        let new = Ca::generate("new", t0(), DAY).unwrap();
        let from_old = old.issue("node-1", t0(), HOUR).unwrap();
        let from_new = new.issue("node-1", t0(), HOUR).unwrap();

        let window = Trust::new(&[old.cert().clone(), new.cert().clone()]).unwrap();
        for leaf in [&from_old, &from_new] {
            window.verify_client(&leaf.cert, t0()).unwrap();
            window.verify_server(&leaf.cert, "node-1", t0()).unwrap();
        }
        let after = Trust::new(&[new.cert().clone()]).unwrap();
        after.verify_client(&from_new.cert, t0()).unwrap();
        assert!(matches!(
            after.verify_client(&from_old.cert, t0()),
            Err(Error::Tls(rustls::Error::InvalidCertificate(_)))
        ));
        assert!(after.verify_server(&from_old.cert, "node-1", t0()).is_err());
        assert!(Trust::new(&[]).is_err());
    }

    #[test]
    fn leaf_pem_round_trips() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        for usage in [Usage::Server, Usage::Client, Usage::Peer] {
            let leaf = ca.issue_with("node-1", usage, t0(), HOUR).unwrap();
            let back = Leaf::from_pem(&leaf.to_pem()).unwrap();
            assert_eq!(back.identity, "node-1");
            assert_eq!(back.serial, leaf.serial);
            assert_eq!(back.usage, usage);
            assert_eq!(back.cert, leaf.cert);
            assert_eq!(back.not_after, leaf.not_after);
            assert_eq!(back.key.secret_pkcs8_der(), leaf.key.secret_pkcs8_der());
        }
        // Rejections: empty, cert only, CA material, mismatched key.
        let leaf = ca.issue("node-1", t0(), HOUR).unwrap();
        let other = ca.issue("node-2", t0(), HOUR).unwrap();
        assert!(matches!(Leaf::from_pem(""), Err(Error::BadPem)));
        let text = leaf.to_pem();
        let cert_only = &text[..text.find("-----BEGIN PRIVATE KEY").unwrap()];
        assert!(matches!(Leaf::from_pem(cert_only), Err(Error::BadPem)));
        assert!(matches!(Leaf::from_pem(&ca.to_pem()), Err(Error::BadPem)));
        let other_text = other.to_pem();
        let mixed = format!(
            "{cert_only}{}",
            &other_text[other_text.find("-----BEGIN PRIVATE KEY").unwrap()..]
        );
        assert!(matches!(Leaf::from_pem(&mixed), Err(Error::BadPem)));
    }

    // Handshakes check expiry against the real clock, so these certs are issued at the real now.
    #[test]
    fn handshake_rejects_a_revoked_peer_in_both_directions() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let server = ca.issue("node-1", now, HOUR).unwrap();
        let client = ca.issue("node-2", now, HOUR).unwrap();
        let revoked = SharedRevocations::default();
        let trust = Trust::new(&[ca.cert().clone()])
            .unwrap()
            .with_revocations(revoked.clone());
        let srv = LeafResolver::new(&server).unwrap();
        let cli = LeafResolver::new(&client).unwrap();
        // Same configs throughout: revoking takes effect live, without a rebuild.
        let server_cfg = trust.server_config(&srv).unwrap();
        let client_cfg = trust.client_config(&cli).unwrap();
        handshake(client_cfg.clone(), server_cfg.clone()).unwrap();

        revoked.revoke_leaf(&client).unwrap();
        assert!(handshake(client_cfg.clone(), server_cfg.clone()).is_err());

        revoked.replace(RevocationList::new());
        handshake(client_cfg.clone(), server_cfg.clone()).unwrap();
        revoked.revoke_leaf(&server).unwrap();
        assert!(handshake(client_cfg, server_cfg).is_err());
    }

    #[test]
    fn renewed_leaf_is_presented_by_live_configs() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let server = ca.issue("node-1", now, HOUR).unwrap();
        let client = ca.issue("node-2", now, HOUR).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let srv = LeafResolver::new(&server).unwrap();
        let cli = LeafResolver::new(&client).unwrap();
        let server_cfg = trust.server_config(&srv).unwrap();
        let client_cfg = trust.client_config(&cli).unwrap();

        let (c, s) = handshake(client_cfg.clone(), server_cfg.clone()).unwrap();
        assert_eq!(c.peer_certificates().unwrap()[0], server.cert);
        assert_eq!(s.peer_certificates().unwrap()[0], client.cert);

        let server2 = ca.renew(&server, now, HOUR, 2 * HOUR).unwrap().unwrap();
        let client2 = ca.renew(&client, now, HOUR, 2 * HOUR).unwrap().unwrap();
        srv.swap(&server2).unwrap();
        cli.swap(&client2).unwrap();
        let (c, s) = handshake(client_cfg, server_cfg).unwrap();
        assert_eq!(c.peer_certificates().unwrap()[0], server2.cert);
        assert_eq!(s.peer_certificates().unwrap()[0], client2.cert);
    }

    #[test]
    fn handshake_rejects_a_client_only_leaf_as_server() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let wrong = ca.issue_with("node-1", Usage::Client, now, HOUR).unwrap();
        let client = ca.issue("node-2", now, HOUR).unwrap();
        assert!(handshake(
            client_config(ca.cert(), &client).unwrap(),
            server_config(ca.cert(), &wrong).unwrap()
        )
        .is_err());
    }

    #[test]
    fn pod_identity_round_trips_and_rejects_garbage() {
        let id = PodIdentity::new("web-0", 42).unwrap();
        assert_eq!(id.to_string(), "pod.web-0.r42");
        assert_eq!("pod.web-0.r42".parse::<PodIdentity>().unwrap(), id);
        assert_eq!(id.name(), "web-0");
        assert_eq!(id.create_revision(), 42);
        // A recreated Pod is a different identity, not the same one.
        assert_ne!(PodIdentity::new("web-0", 43).unwrap(), id);
        for bad in [
            "",
            "web-0",
            "pod.web-0",
            "pod.web-0.r0",
            "pod.web-0.r042",
            "pod.web-0.r-1",
            "pod.web-0.r42.extra",
            "pod..r42",
            "pod.Web-0.r42",
            "pod.-web.r42",
            "pod.web-.r42",
            "svc.web-0.r42",
            "pod.web-0.42",
            "pod.web-0.r99999999999999999999999999",
        ] {
            assert!(
                matches!(bad.parse::<PodIdentity>(), Err(Error::BadPodIdentity)),
                "{bad:?} must not parse"
            );
        }
        assert!(PodIdentity::new("web-0", 0).is_err());
        assert!(PodIdentity::new("a".repeat(64), 1).is_err());
        assert!(PodIdentity::new("a".repeat(63), 1).is_ok());
    }

    #[test]
    fn pod_leaf_is_rejected_for_node_and_admin_and_vice_versa() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let id = PodIdentity::new("web-0", 42).unwrap();
        let pod = ca.issue_pod(&id, t0(), HOUR).unwrap();
        assert_eq!(pod.usage, Usage::Pod);
        assert_eq!(pod.identity, "pod.web-0.r42");
        assert_eq!(pod_identity_of(&pod.cert).unwrap(), id);

        // As a Pod it verifies in both directions, naming its incarnation.
        assert_eq!(trust.verify_pod_client(&pod.cert, t0()).unwrap(), id);
        trust.verify_pod_server(&pod.cert, &id, t0()).unwrap();
        // Another incarnation of the same name is a different Pod.
        let recreated = PodIdentity::new("web-0", 43).unwrap();
        assert!(trust
            .verify_pod_server(&pod.cert, &recreated, t0())
            .is_err());

        // The same leaf must not pass as a node/agent/admin client or server, even
        // when the caller asks for its exact identity string.
        assert!(trust.verify_client(&pod.cert, t0()).is_err());
        assert!(trust
            .verify_server(&pod.cert, "pod.web-0.r42", t0())
            .is_err());
        assert!(verify_client(ca.cert(), &pod.cert, t0()).is_err());

        // And node/admin leaves must not pass as Pods.
        for name in ["node-1", "admin", "agent-a"] {
            let leaf = ca.issue(name, t0(), HOUR).unwrap();
            assert!(matches!(
                pod_identity_of(&leaf.cert),
                Err(Error::BadPodIdentity)
            ));
            assert!(trust.verify_pod_client(&leaf.cert, t0()).is_err());
            assert!(trust.verify_pod_server(&leaf.cert, &id, t0()).is_err());
        }
    }

    /// Builds a CSR for `key` requesting `cn`, `ous`, `sans` and code-signing EKU
    /// plus CA basic constraints: everything a hostile or confused requester might
    /// ask for, all of which `sign_pod_csr` must ignore.
    fn make_csr(key: &KeyPair, cn: &str, ous: &[&str], sans: &[&str]) -> Vec<u8> {
        let mut params =
            CertificateParams::new(sans.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        params.distinguished_name = DistinguishedName::new();
        params.distinguished_name.push(DnType::CommonName, cn);
        for ou in ous {
            params
                .distinguished_name
                .push(DnType::OrganizationalUnitName, *ou);
        }
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign];
        params.extended_key_usages = vec![ExtendedKeyUsagePurpose::CodeSigning];
        params
            .serialize_request(key)
            .unwrap()
            .der()
            .as_ref()
            .to_vec()
    }

    #[test]
    fn csr_requested_identity_is_ignored_and_authorized_identity_stamped() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let id = PodIdentity::new("web-0", 42).unwrap();
        // The key is generated here, outside the CA: the signer never holds it.
        let key = KeyPair::generate().unwrap();
        // The CSR asks for another Pod, a node and a Service name, an admin OU,
        // code-signing EKU and CA basic constraints.
        let csr = make_csr(
            &key,
            "pod.evil.r1",
            &["admin"],
            &["pod.evil.r1", "node-1", "svc.web"],
        );
        let leaf = ca.sign_pod_csr(&csr, &id, t0(), HOUR).unwrap();
        assert_eq!(leaf.identity, id);
        assert_eq!(leaf.not_after, t0() + HOUR);
        // Exactly the authorized identity: CN and the single DNS SAN agree on it
        // (pod_identity_of refuses extra SANs), with the Pod marker.
        assert_eq!(pod_identity_of(&leaf.cert).unwrap(), id);
        assert_eq!(trust.verify_pod_client(&leaf.cert, t0()).unwrap(), id);
        trust.verify_pod_server(&leaf.cert, &id, t0()).unwrap();
        // Not usable as a node/agent/admin leaf, under any requested name.
        assert!(trust.verify_client(&leaf.cert, t0()).is_err());
        for name in ["pod.web-0.r42", "pod.evil.r1", "node-1"] {
            assert!(trust.verify_server(&leaf.cert, name, t0()).is_err());
        }
        let (_, parsed) = x509_parser::parse_x509_certificate(&leaf.cert).unwrap();
        // The leaf is bound to the requester's key, and only that key.
        assert_eq!(
            parsed.public_key().subject_public_key.data.as_ref(),
            key.public_key_raw()
        );
        // Requested CA status and code-signing EKU did not survive stamping.
        assert!(!parsed.is_ca());
        let eku = parsed.extended_key_usage().unwrap().unwrap().value;
        assert!(eku.server_auth && eku.client_auth && !eku.code_signing);
        // PEM form carries the certificate only.
        assert!(leaf.to_pem().contains("BEGIN CERTIFICATE"));
        assert!(!leaf.to_pem().contains("PRIVATE KEY"));
    }

    #[test]
    fn csr_bad_signature_and_malformed_input_are_rejected() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let id = PodIdentity::new("web-0", 42).unwrap();
        let key = KeyPair::generate().unwrap();
        let csr = make_csr(&key, "pod.web-0.r42", &[], &["pod.web-0.r42"]);

        // A flipped signature byte: distinct error, and no leaf.
        let mut corrupted = csr.clone();
        *corrupted.last_mut().unwrap() ^= 0x01;
        assert!(matches!(
            ca.sign_pod_csr(&corrupted, &id, t0(), HOUR),
            Err(Error::BadCsrSignature)
        ));
        // The rejection consumed nothing: the intact CSR still signs, with a
        // serial distinct from the next leaf's.
        let leaf = ca.sign_pod_csr(&csr, &id, t0(), HOUR).unwrap();
        let again = ca.sign_pod_csr(&csr, &id, t0(), HOUR).unwrap();
        assert_ne!(leaf.serial, again.serial);

        // Malformed input is BadCsr, never a panic: empty, garbage, truncated,
        // trailing bytes, oversized, and a header claiming a huge length.
        let mut trailing = csr.clone();
        trailing.push(0);
        let mut huge_claim = vec![0x30, 0x84, 0xff, 0xff, 0xff, 0xff];
        huge_claim.extend_from_slice(&csr);
        for bad in [
            Vec::new(),
            b"not a csr".to_vec(),
            csr[..csr.len() / 2].to_vec(),
            trailing,
            vec![0x30; MAX_CSR_DER + 1],
            huge_claim,
        ] {
            assert!(
                matches!(ca.sign_pod_csr(&bad, &id, t0(), HOUR), Err(Error::BadCsr)),
                "input of {} bytes must be BadCsr",
                bad.len()
            );
        }
    }

    #[test]
    fn csr_with_unsupported_key_algorithm_is_rejected() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let id = PodIdentity::new("web-0", 42).unwrap();
        // Valid self-signed CSRs, but for keys this crate does not issue for.
        for alg in [&rcgen::PKCS_ED25519, &rcgen::PKCS_ECDSA_P256_SHA256] {
            let key = KeyPair::generate_for(alg).unwrap();
            let csr = make_csr(&key, "pod.web-0.r42", &[], &["pod.web-0.r42"]);
            assert!(matches!(
                ca.sign_pod_csr(&csr, &id, t0(), HOUR),
                Err(Error::UnsupportedCsrKey)
            ));
        }
    }

    #[test]
    fn csr_leaf_validity_is_clamped_to_the_ca() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let id = PodIdentity::new("web-0", 42).unwrap();
        let key = KeyPair::generate().unwrap();
        let csr = make_csr(&key, "pod.web-0.r42", &[], &["pod.web-0.r42"]);
        // Asking past the CA's expiry clamps to it, exactly like issue_pod.
        let leaf = ca.sign_pod_csr(&csr, &id, t0(), DAY * 10).unwrap();
        assert_eq!(leaf.not_after, ca.not_after());
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        trust
            .verify_pod_server(&leaf.cert, &id, ca.not_after() - Duration::from_secs(1))
            .unwrap();
        // Zero validity and signing at/after CA expiry fail as in issue_pod.
        assert!(matches!(
            ca.sign_pod_csr(&csr, &id, t0(), Duration::ZERO),
            Err(Error::BadValidity)
        ));
        assert!(matches!(
            ca.sign_pod_csr(&csr, &id, ca.not_after(), HOUR),
            Err(Error::CaExpired)
        ));
    }

    #[test]
    fn generated_pod_csr_round_trips_through_sign_pod_csr() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let id = PodIdentity::new("web-0", 42).unwrap();
        // Generated outside the CA, as the agent does on the bound Node: the
        // signer only ever sees the CSR, never the key.
        let request = generate_pod_csr().unwrap();
        let leaf = ca.sign_pod_csr(&request.csr_der, &id, t0(), HOUR).unwrap();
        assert_eq!(leaf.identity, id);
        assert_eq!(pod_identity_of(&leaf.cert).unwrap(), id);
        assert_eq!(trust.verify_pod_client(&leaf.cert, t0()).unwrap(), id);
        trust.verify_pod_server(&leaf.cert, &id, t0()).unwrap();
        // The returned key PEM is the leaf's key pair, so the agent can pair
        // the signed leaf with the key it generated.
        assert!(request.key_pem.contains("BEGIN PRIVATE KEY"));
        let key = KeyPair::from_pem(&request.key_pem).unwrap();
        let (_, parsed) = x509_parser::parse_x509_certificate(&leaf.cert).unwrap();
        assert_eq!(
            parsed.public_key().subject_public_key.data.as_ref(),
            key.public_key_raw()
        );
        // The key must not leak through Debug formatting of the request.
        assert!(!format!("{request:?}").contains("PRIVATE KEY"));
    }

    #[test]
    fn generated_pod_csr_claims_no_identity_and_keys_are_fresh() {
        use x509_parser::prelude::FromDer as _;
        let first = generate_pod_csr().unwrap();
        let second = generate_pod_csr().unwrap();
        // Every generation is a fresh key pair, so a rescheduled Pod never
        // reuses the previous Node's key.
        assert_ne!(first.key_pem, second.key_pem);
        assert_ne!(first.csr_der, second.csr_der);
        for request in [&first, &second] {
            let (rest, csr) =
                x509_parser::certification_request::X509CertificationRequest::from_der(
                    &request.csr_der,
                )
                .unwrap();
            assert!(rest.is_empty());
            let info = &csr.certification_request_info;
            // No subject identity at all — no CN or OU, reserved-namespace
            // (`pod.`/`svc.`) or otherwise — so the CSR cannot look
            // pre-authorized for any Pod or Service.
            assert_eq!(info.subject.iter_common_name().count(), 0);
            assert_eq!(info.subject.iter_organizational_unit().count(), 0);
            // And no requested extensions, so no SAN can sneak a reserved
            // name in either; the signer stamps identity from authorization.
            assert!(info.attributes().is_empty());
        }
    }

    #[test]
    fn generated_pod_csr_signed_for_another_identity_stamps_only_that_one() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let intended = PodIdentity::new("web-0", 42).unwrap();
        let authorized = PodIdentity::new("db-0", 7).unwrap();
        // The request was generated for one Pod but the signer authorizes a
        // different identity: only the authorized one is stamped, and the
        // leaf verifies for it alone.
        let request = generate_pod_csr().unwrap();
        let leaf = ca
            .sign_pod_csr(&request.csr_der, &authorized, t0(), HOUR)
            .unwrap();
        assert_eq!(pod_identity_of(&leaf.cert).unwrap(), authorized);
        assert_eq!(
            trust.verify_pod_client(&leaf.cert, t0()).unwrap(),
            authorized
        );
        trust
            .verify_pod_server(&leaf.cert, &authorized, t0())
            .unwrap();
        assert!(trust
            .verify_pod_server(&leaf.cert, &intended, t0())
            .is_err());
    }

    #[test]
    fn generated_service_csr_round_trips_through_sign_service_csr() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let id = ServiceIdentity::new("web").unwrap();
        // Generated outside the CA, as the agent does on the endpoint Pod's
        // Node: the signer only ever sees the CSR, never the key.
        let request = generate_service_csr().unwrap();
        let leaf = ca
            .sign_service_csr(&request.csr_der, &id, t0(), HOUR)
            .unwrap();
        assert_eq!(leaf.identity, id);
        // Exactly the stamped `svc.<name>` identity, verifying as a Service in
        // both directions and as nothing else.
        assert_eq!(service_identity_of(&leaf.cert).unwrap(), id);
        assert_eq!(trust.verify_service_client(&leaf.cert, t0()).unwrap(), id);
        trust.verify_service_server(&leaf.cert, &id, t0()).unwrap();
        assert!(matches!(
            pod_identity_of(&leaf.cert),
            Err(Error::BadPodIdentity)
        ));
        assert!(trust.verify_client(&leaf.cert, t0()).is_err());
        // The returned key PEM is the leaf's key pair, so the agent can pair
        // the signed leaf with the key it generated.
        assert!(request.key_pem.contains("BEGIN PRIVATE KEY"));
        let key = KeyPair::from_pem(&request.key_pem).unwrap();
        let (_, parsed) = x509_parser::parse_x509_certificate(&leaf.cert).unwrap();
        assert_eq!(
            parsed.public_key().subject_public_key.data.as_ref(),
            key.public_key_raw()
        );
        // The key must not leak through Debug formatting of the request.
        assert!(!format!("{request:?}").contains("PRIVATE KEY"));
    }

    #[test]
    fn generated_service_csr_claims_no_identity_and_keys_are_fresh() {
        use x509_parser::prelude::FromDer as _;
        let first = generate_service_csr().unwrap();
        let second = generate_service_csr().unwrap();
        // Every generation is a fresh key pair, so a rescheduled endpoint Pod
        // never reuses the previous Node's key.
        assert_ne!(first.key_pem, second.key_pem);
        assert_ne!(first.csr_der, second.csr_der);
        for request in [&first, &second] {
            let (rest, csr) =
                x509_parser::certification_request::X509CertificationRequest::from_der(
                    &request.csr_der,
                )
                .unwrap();
            assert!(rest.is_empty());
            let info = &csr.certification_request_info;
            // No subject identity at all — no CN or OU, reserved-namespace
            // (`pod.`/`svc.`) or otherwise — so the CSR cannot look
            // pre-authorized for any Service or Pod.
            assert_eq!(info.subject.iter_common_name().count(), 0);
            assert_eq!(info.subject.iter_organizational_unit().count(), 0);
            // And no requested extensions, so no SAN can sneak a reserved
            // name in either; the signer stamps identity from authorization.
            assert!(info.attributes().is_empty());
        }
    }

    #[test]
    fn generated_service_csr_signed_for_another_service_stamps_only_that_one() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let intended = ServiceIdentity::new("web").unwrap();
        let authorized = ServiceIdentity::new("api").unwrap();
        // The request was generated for one Service but the signer authorizes
        // a different one: only the authorized `svc.<name>` is stamped, and
        // the leaf verifies for it alone.
        let request = generate_service_csr().unwrap();
        let leaf = ca
            .sign_service_csr(&request.csr_der, &authorized, t0(), HOUR)
            .unwrap();
        assert_eq!(service_identity_of(&leaf.cert).unwrap(), authorized);
        assert_eq!(
            trust.verify_service_client(&leaf.cert, t0()).unwrap(),
            authorized
        );
        trust
            .verify_service_server(&leaf.cert, &authorized, t0())
            .unwrap();
        assert!(trust
            .verify_service_server(&leaf.cert, &intended, t0())
            .is_err());
    }

    #[test]
    fn service_csr_requested_identity_is_ignored_and_authorized_identity_stamped() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let id = ServiceIdentity::new("web").unwrap();
        // The key is generated here, outside the CA: the signer never holds it.
        let key = KeyPair::generate().unwrap();
        // The CSR asks for another Service, a Pod and a node name, an admin OU,
        // code-signing EKU and CA basic constraints.
        let csr = make_csr(
            &key,
            "svc.evil",
            &["admin"],
            &["svc.evil", "pod.web-0.r42", "node-1"],
        );
        let leaf = ca.sign_service_csr(&csr, &id, t0(), HOUR).unwrap();
        assert_eq!(leaf.identity, id);
        assert_eq!(leaf.not_after, t0() + HOUR);
        // Exactly the authorized identity, with the Service marker, verifying as
        // a Service in both directions and for no other Service.
        assert_eq!(service_identity_of(&leaf.cert).unwrap(), id);
        assert_eq!(trust.verify_service_client(&leaf.cert, t0()).unwrap(), id);
        trust.verify_service_server(&leaf.cert, &id, t0()).unwrap();
        let other = ServiceIdentity::new("api").unwrap();
        assert!(trust
            .verify_service_server(&leaf.cert, &other, t0())
            .is_err());
        // Not usable as a Pod, node, agent or admin leaf, under any requested name.
        assert!(matches!(
            pod_identity_of(&leaf.cert),
            Err(Error::BadPodIdentity)
        ));
        assert!(trust.verify_pod_client(&leaf.cert, t0()).is_err());
        assert!(trust
            .verify_pod_server(&leaf.cert, &PodIdentity::new("web", 42).unwrap(), t0())
            .is_err());
        assert!(trust.verify_client(&leaf.cert, t0()).is_err());
        for name in ["svc.web", "svc.evil", "node-1"] {
            assert!(trust.verify_server(&leaf.cert, name, t0()).is_err());
        }
        let (_, parsed) = x509_parser::parse_x509_certificate(&leaf.cert).unwrap();
        // The leaf is bound to the requester's key, and only that key.
        assert_eq!(
            parsed.public_key().subject_public_key.data.as_ref(),
            key.public_key_raw()
        );
        // Requested CA status and code-signing EKU did not survive stamping.
        assert!(!parsed.is_ca());
        let eku = parsed.extended_key_usage().unwrap().unwrap().value;
        assert!(eku.server_auth && eku.client_auth && !eku.code_signing);
        // PEM form carries the certificate only.
        assert!(leaf.to_pem().contains("BEGIN CERTIFICATE"));
        assert!(!leaf.to_pem().contains("PRIVATE KEY"));
    }

    #[test]
    fn service_csr_corrupted_input_is_rejected_and_validity_clamped() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let id = ServiceIdentity::new("web").unwrap();
        let key = KeyPair::generate().unwrap();
        let csr = make_csr(&key, "svc.web", &[], &["svc.web"]);

        // A flipped signature byte: distinct error, and no leaf.
        let mut corrupted = csr.clone();
        *corrupted.last_mut().unwrap() ^= 0x01;
        assert!(matches!(
            ca.sign_service_csr(&corrupted, &id, t0(), HOUR),
            Err(Error::BadCsrSignature)
        ));
        // Malformed and oversized input is BadCsr, never a panic.
        for bad in [
            Vec::new(),
            b"not a csr".to_vec(),
            vec![0x30; MAX_CSR_DER + 1],
        ] {
            assert!(
                matches!(
                    ca.sign_service_csr(&bad, &id, t0(), HOUR),
                    Err(Error::BadCsr)
                ),
                "input of {} bytes must be BadCsr",
                bad.len()
            );
        }
        // The rejections consumed nothing: the intact CSR still signs, with a
        // serial distinct from the next leaf's, and asking past the CA's expiry
        // clamps to it, exactly like issue_service.
        let leaf = ca.sign_service_csr(&csr, &id, t0(), DAY * 10).unwrap();
        assert_eq!(leaf.not_after, ca.not_after());
        let again = ca.sign_service_csr(&csr, &id, t0(), HOUR).unwrap();
        assert_ne!(leaf.serial, again.serial);
        assert!(matches!(
            ca.sign_service_csr(&csr, &id, t0(), Duration::ZERO),
            Err(Error::BadValidity)
        ));
        assert!(matches!(
            ca.sign_service_csr(&csr, &id, ca.not_after(), HOUR),
            Err(Error::CaExpired)
        ));
    }

    #[test]
    fn pod_namespace_is_reserved_at_issuance() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        // No Pod- or Service-looking node/admin leaf (either reserved prefix, any
        // case), and no marker-less or malformed Pod leaf.
        for usage in [Usage::Peer, Usage::Client, Usage::Server] {
            for identity in ["pod.web-0.r42", "svc.web", "POD.web-0.r42", "SVC.web"] {
                assert!(
                    matches!(
                        ca.issue_with(identity, usage, t0(), HOUR),
                        Err(Error::BadPodIdentity)
                    ),
                    "{identity} must be refused for {usage:?}"
                );
            }
        }
        for identity in ["node-1", "pod.web-0", "pod.web-0.r0", "svc.web", "admin"] {
            assert!(matches!(
                ca.issue_with(identity, Usage::Pod, t0(), HOUR),
                Err(Error::BadPodIdentity)
            ));
        }
    }

    /// Signs a peer-EKU leaf directly with the CA issuer, bypassing `issue_with`'s
    /// guards: what another issuance path sharing the CA key could mint by mistake.
    fn craft_leaf(ca: &Ca, cn: &str, sans: &[&str], ous: &[&str]) -> Leaf {
        let mut params =
            CertificateParams::new(sans.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        params.distinguished_name = DistinguishedName::new();
        params.distinguished_name.push(DnType::CommonName, cn);
        for ou in ous {
            params
                .distinguished_name
                .push(DnType::OrganizationalUnitName, *ou);
        }
        params.is_ca = IsCa::ExplicitNoCa;
        params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = Usage::Peer.ekus();
        params.serial_number = Some(SerialNumber::from_slice(&[0x40; 16]));
        let not_after = validity_params(&mut params, t0(), HOUR).unwrap();
        let key = KeyPair::generate().unwrap();
        let cert = params.signed_by(&key, &ca.issuer).unwrap().der().clone();
        Leaf {
            identity: cn.to_string(),
            serial: u128::from_be_bytes([0x40; 16]),
            usage: Usage::Peer,
            cert,
            key: PrivatePkcs8KeyDer::from(key.serialize_der()),
            not_after,
        }
    }

    #[test]
    fn marker_less_reserved_identity_leaf_is_rejected_by_non_pod_verifiers() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        // Reserved identity in CN and SAN, in only one of them, and in upper case:
        // none may pass as a node/agent/admin leaf, and none reloads as Peer.
        for (cn, sans) in [
            ("pod.web-0.r42", vec!["pod.web-0.r42"]),
            ("svc.web", vec!["svc.web"]),
            ("node-1", vec!["node-1", "pod.web-0.r42"]),
            ("node-1", vec!["svc.web"]),
            ("pod.web-0.r42", vec!["node-1"]),
            ("svc.web", vec!["node-1"]),
            ("POD.web-0.r42", vec!["POD.web-0.r42"]),
        ] {
            let leaf = craft_leaf(&ca, cn, &sans, &[]);
            assert!(
                trust.verify_client(&leaf.cert, t0()).is_err(),
                "CN {cn} SAN {sans:?} must not verify as a client"
            );
            for name in &sans {
                assert!(
                    trust.verify_server(&leaf.cert, name, t0()).is_err(),
                    "CN {cn} SAN {sans:?} must not verify as server {name}"
                );
            }
            assert!(
                matches!(Leaf::from_pem(&leaf.to_pem()), Err(Error::BadPem)),
                "CN {cn} SAN {sans:?} must not reload as a non-Pod leaf"
            );
        }
        // A Pod-shaped leaf with an extra OU or an extra SAN is refused by both
        // verifier families (fail closed), not quietly treated as either kind.
        for leaf in [
            craft_leaf(&ca, "pod.web-0.r42", &["pod.web-0.r42"], &[POD_OU, "other"]),
            craft_leaf(
                &ca,
                "pod.web-0.r42",
                &["pod.web-0.r42", "node-1"],
                &[POD_OU],
            ),
        ] {
            assert!(trust.verify_client(&leaf.cert, t0()).is_err());
            assert!(trust.verify_pod_client(&leaf.cert, t0()).is_err());
            assert!(matches!(Leaf::from_pem(&leaf.to_pem()), Err(Error::BadPem)));
        }
    }

    #[test]
    fn pod_leaf_reload_renewal_and_revocation_keep_the_separation() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let revoked = SharedRevocations::default();
        let trust = Trust::new(&[ca.cert().clone()])
            .unwrap()
            .with_revocations(revoked.clone());
        let id = PodIdentity::new("web-0", 42).unwrap();
        let pod = ca.issue_pod(&id, t0(), HOUR).unwrap();

        // Reload keeps Usage::Pod instead of collapsing to Peer (same EKUs).
        let back = Leaf::from_pem(&pod.to_pem()).unwrap();
        assert_eq!(back.usage, Usage::Pod);
        assert_eq!(back.identity, "pod.web-0.r42");
        assert!(trust.verify_client(&back.cert, t0()).is_err());

        // Renewal keeps the Pod usage and identity.
        let renewed = ca.renew(&pod, t0() + HOUR, HOUR, HOUR).unwrap().unwrap();
        assert_eq!(renewed.usage, Usage::Pod);
        assert_eq!(
            trust.verify_pod_client(&renewed.cert, t0() + HOUR).unwrap(),
            id
        );

        // Revocation applies to Pod leaves too.
        revoked.revoke_leaf(&pod).unwrap();
        assert!(is_revoked_err(
            trust.verify_pod_client(&pod.cert, t0()).map(|_| ())
        ));
        assert!(is_revoked_err(trust.verify_pod_server(
            &pod.cert,
            &id,
            t0()
        )));
    }

    #[test]
    fn service_identity_round_trips_and_rejects_garbage() {
        let id = ServiceIdentity::new("web").unwrap();
        assert_eq!(id.to_string(), "svc.web");
        assert_eq!("svc.web".parse::<ServiceIdentity>().unwrap(), id);
        assert_eq!(id.name(), "web");
        // A Service identity is not a Pod identity and vice versa.
        assert!("svc.web".parse::<PodIdentity>().is_err());
        assert!("pod.web.r42".parse::<ServiceIdentity>().is_err());
        for bad in [
            "",
            "web",
            "svc.",
            "svc.web.extra",
            "svc..web",
            "svc.Web",
            "SVC.web",
            "svc.-web",
            "svc.web-",
            "svc.web_1",
            "svc.web/r42",
        ] {
            assert!(
                matches!(
                    bad.parse::<ServiceIdentity>(),
                    Err(Error::BadServiceIdentity)
                ),
                "{bad:?} must not parse"
            );
        }
        assert!(ServiceIdentity::new("a".repeat(64)).is_err());
        assert!(ServiceIdentity::new("a".repeat(63)).is_ok());
        assert!(ServiceIdentity::new("").is_err());
    }

    #[test]
    fn service_leaf_is_rejected_for_pod_node_and_admin_and_vice_versa() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let id = ServiceIdentity::new("web").unwrap();
        let svc = ca.issue_service(&id, t0(), HOUR).unwrap();
        assert_eq!(svc.usage, Usage::Service);
        assert_eq!(svc.identity, "svc.web");
        assert_eq!(service_identity_of(&svc.cert).unwrap(), id);

        // As a Service it verifies in both directions, naming the Service.
        assert_eq!(trust.verify_service_client(&svc.cert, t0()).unwrap(), id);
        trust.verify_service_server(&svc.cert, &id, t0()).unwrap();
        // Another Service is a different identity.
        let other = ServiceIdentity::new("api").unwrap();
        assert!(trust
            .verify_service_server(&svc.cert, &other, t0())
            .is_err());

        // The same leaf must not pass as a Pod, node, agent or admin leaf, even
        // when the caller asks for its exact identity string.
        assert!(matches!(
            pod_identity_of(&svc.cert),
            Err(Error::BadPodIdentity)
        ));
        assert!(trust.verify_pod_client(&svc.cert, t0()).is_err());
        assert!(trust
            .verify_pod_server(&svc.cert, &PodIdentity::new("web", 42).unwrap(), t0())
            .is_err());
        assert!(trust.verify_client(&svc.cert, t0()).is_err());
        assert!(trust.verify_server(&svc.cert, "svc.web", t0()).is_err());
        assert!(verify_client(ca.cert(), &svc.cert, t0()).is_err());

        // And Pod/node/admin leaves must not pass as a Service.
        let pod = ca
            .issue_pod(&PodIdentity::new("web-0", 42).unwrap(), t0(), HOUR)
            .unwrap();
        for leaf in [&pod, &ca.issue("node-1", t0(), HOUR).unwrap()] {
            assert!(matches!(
                service_identity_of(&leaf.cert),
                Err(Error::BadServiceIdentity)
            ));
            assert!(trust.verify_service_client(&leaf.cert, t0()).is_err());
            assert!(trust.verify_service_server(&leaf.cert, &id, t0()).is_err());
        }
        // Pod behavior is unchanged by the Service primitives.
        assert_eq!(
            trust.verify_pod_client(&pod.cert, t0()).unwrap(),
            PodIdentity::new("web-0", 42).unwrap()
        );
    }

    #[test]
    fn service_namespace_is_reserved_at_issuance() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        // No Service-looking leaf under any other usage, and no malformed or
        // Pod-identity Service leaf.
        for usage in [Usage::Peer, Usage::Client, Usage::Server, Usage::Pod] {
            for identity in ["svc.web", "SVC.web"] {
                assert!(
                    ca.issue_with(identity, usage, t0(), HOUR).is_err(),
                    "{identity} must be refused for {usage:?}"
                );
            }
        }
        for identity in ["web", "svc.", "svc.web.extra", "svc.Web", "pod.web.r42"] {
            assert!(
                matches!(
                    ca.issue_with(identity, Usage::Service, t0(), HOUR),
                    Err(Error::BadServiceIdentity)
                ),
                "{identity} must be refused for Usage::Service"
            );
        }
        // Validity clamping matches Pod issuance: never past the CA.
        let leaf = ca
            .issue_service(&ServiceIdentity::new("web").unwrap(), t0(), DAY * 10)
            .unwrap();
        assert_eq!(leaf.not_after, ca.not_after());
    }

    #[test]
    fn service_leaf_reload_renewal_and_revocation_keep_the_separation() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let revoked = SharedRevocations::default();
        let trust = Trust::new(&[ca.cert().clone()])
            .unwrap()
            .with_revocations(revoked.clone());
        let id = ServiceIdentity::new("web").unwrap();
        let svc = ca.issue_service(&id, t0(), HOUR).unwrap();

        // Reload keeps Usage::Service instead of collapsing to Peer (same EKUs).
        let back = Leaf::from_pem(&svc.to_pem()).unwrap();
        assert_eq!(back.usage, Usage::Service);
        assert_eq!(back.identity, "svc.web");
        assert!(trust.verify_client(&back.cert, t0()).is_err());
        assert!(trust.verify_pod_client(&back.cert, t0()).is_err());

        // Renewal keeps the Service usage and identity.
        let renewed = ca.renew(&svc, t0() + HOUR, HOUR, HOUR).unwrap().unwrap();
        assert_eq!(renewed.usage, Usage::Service);
        assert_eq!(
            trust
                .verify_service_client(&renewed.cert, t0() + HOUR)
                .unwrap(),
            id
        );

        // Revocation applies to Service leaves too.
        revoked.revoke_leaf(&svc).unwrap();
        assert!(is_revoked_err(
            trust.verify_service_client(&svc.cert, t0()).map(|_| ())
        ));
        assert!(is_revoked_err(trust.verify_service_server(
            &svc.cert,
            &id,
            t0()
        )));
    }

    #[test]
    fn marked_service_leaf_with_wrong_identity_is_rejected_everywhere() {
        let ca = Ca::generate("fleetr-ca", t0(), DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        // The Service marker with a node identity, with a Pod identity, with an
        // extra OU, with both markers, and with an extra SAN: none may verify as
        // anything, and none reloads.
        for leaf in [
            craft_leaf(&ca, "node-1", &["node-1"], &[SVC_OU]),
            craft_leaf(&ca, "pod.web.r42", &["pod.web.r42"], &[SVC_OU]),
            craft_leaf(&ca, "svc.web", &["svc.web"], &[SVC_OU, "other"]),
            craft_leaf(&ca, "svc.web", &["svc.web"], &[SVC_OU, POD_OU]),
            craft_leaf(&ca, "svc.web", &["svc.web", "node-1"], &[SVC_OU]),
        ] {
            assert!(trust.verify_client(&leaf.cert, t0()).is_err());
            assert!(trust.verify_pod_client(&leaf.cert, t0()).is_err());
            assert!(trust.verify_service_client(&leaf.cert, t0()).is_err());
            assert!(
                matches!(Leaf::from_pem(&leaf.to_pem()), Err(Error::BadPem)),
                "CN {} must not reload",
                leaf.identity
            );
        }
    }

    #[test]
    fn handshake_rejects_a_service_leaf_at_a_node_endpoint() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let server = ca.issue("node-1", now, HOUR).unwrap();
        let svc = ca
            .issue_service(&ServiceIdentity::new("web").unwrap(), now, HOUR)
            .unwrap();
        // Service leaf as the client certificate of a node/API endpoint: refused
        // live, not only by the verify_* helpers.
        assert!(handshake(
            client_config(ca.cert(), &svc).unwrap(),
            server_config(ca.cert(), &server).unwrap()
        )
        .is_err());
    }

    #[test]
    fn handshake_rejects_a_pod_leaf_at_a_node_endpoint() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let server = ca.issue("node-1", now, HOUR).unwrap();
        let pod = ca
            .issue_pod(&PodIdentity::new("web-0", 42).unwrap(), now, HOUR)
            .unwrap();
        // Pod leaf as the client certificate of a node/API endpoint: refused live,
        // not only by the verify_* helpers.
        assert!(handshake(
            client_config(ca.cert(), &pod).unwrap(),
            server_config(ca.cert(), &server).unwrap()
        )
        .is_err());
    }

    #[test]
    fn pod_configs_handshake_between_pod_leaves() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let server_id = PodIdentity::new("web-0", 42).unwrap();
        let client_id = PodIdentity::new("api-0", 7).unwrap();
        let server = ca.issue_pod(&server_id, now, HOUR).unwrap();
        let client = ca.issue_pod(&client_id, now, HOUR).unwrap();
        let (c, s) = handshake_named(
            trust
                .pod_client_config(&PodLeafResolver::new(&client).unwrap())
                .unwrap(),
            trust
                .pod_server_config(&PodLeafResolver::new(&server).unwrap())
                .unwrap(),
            &server_id.to_string(),
        )
        .unwrap();
        // Each side was presented the other Pod's leaf, not just any leaf.
        assert_eq!(
            pod_identity_of(&s.peer_certificates().unwrap()[0]).unwrap(),
            client_id
        );
        assert_eq!(
            pod_identity_of(&c.peer_certificates().unwrap()[0]).unwrap(),
            server_id
        );
        // The free-function forms build the same configs.
        handshake_named(
            pod_client_config(ca.cert(), &client).unwrap(),
            pod_server_config(ca.cert(), &server).unwrap(),
            &server_id.to_string(),
        )
        .unwrap();
        // Dialing a different incarnation of the same Pod name is refused: the
        // presented leaf does not name the dialed identity.
        assert!(handshake_named(
            pod_client_config(ca.cert(), &client).unwrap(),
            pod_server_config(ca.cert(), &server).unwrap(),
            "pod.web-0.r43",
        )
        .is_err());
    }

    #[test]
    fn pod_resolver_refuses_non_pod_leaves() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let pod_id = PodIdentity::new("web-0", 42).unwrap();
        let pod = ca.issue_pod(&pod_id, now, HOUR).unwrap();
        let node = ca.issue("node-1", now, HOUR).unwrap();
        let svc = ca
            .issue_service(&ServiceIdentity::new("web").unwrap(), now, HOUR)
            .unwrap();
        // A CA certificate paired with a leaf key is still not a Pod leaf.
        let ca_as_leaf = Leaf {
            identity: "fleetr-ca".to_string(),
            serial: 0,
            usage: Usage::Peer,
            cert: ca.cert().clone(),
            key: node.key.clone_key(),
            not_after: ca.not_after(),
        };
        for leaf in [&node, &svc, &ca_as_leaf] {
            assert!(
                matches!(PodLeafResolver::new(leaf), Err(Error::BadPodIdentity)),
                "CN {} must be refused",
                leaf.identity
            );
            assert!(matches!(
                pod_server_config(ca.cert(), leaf),
                Err(Error::BadPodIdentity)
            ));
            assert!(matches!(
                pod_client_config(ca.cert(), leaf),
                Err(Error::BadPodIdentity)
            ));
        }
        // Swap refuses the same leaves, and a Pod leaf for another incarnation,
        // leaving the current leaf presented; a renewal of the same incarnation
        // swaps in.
        let resolver = PodLeafResolver::new(&pod).unwrap();
        assert_eq!(resolver.identity(), &pod_id);
        for leaf in [&node, &svc] {
            assert!(matches!(resolver.swap(leaf), Err(Error::BadPodIdentity)));
        }
        let other_incarnation = ca
            .issue_pod(&PodIdentity::new("web-0", 43).unwrap(), now, HOUR)
            .unwrap();
        assert!(matches!(
            resolver.swap(&other_incarnation),
            Err(Error::BadPodIdentity)
        ));
        let renewed = ca.issue_pod(&pod_id, now, HOUR).unwrap();
        resolver.swap(&renewed).unwrap();
        // Even a resolver that somehow holds a non-Pod leaf presents nothing:
        // both handshake directions fail instead of presenting it.
        let poisoned = Arc::new(PodLeafResolver {
            inner: LeafResolver::new(&node).unwrap(),
            identity: pod_id.clone(),
        });
        assert!(!ResolvesClientCert::has_certs(poisoned.as_ref()));
        let peer = ca
            .issue_pod(&PodIdentity::new("api-0", 7).unwrap(), now, HOUR)
            .unwrap();
        assert!(handshake_named(
            pod_client_config(ca.cert(), &peer).unwrap(),
            trust.pod_server_config(&poisoned).unwrap(),
            &pod_id.to_string(),
        )
        .is_err());
        assert!(handshake_named(
            trust.pod_client_config(&poisoned).unwrap(),
            pod_server_config(ca.cert(), &pod).unwrap(),
            &pod_id.to_string(),
        )
        .is_err());
    }

    #[test]
    fn pod_configs_reject_non_pod_peers() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let pod_id = PodIdentity::new("web-0", 42).unwrap();
        let pod = ca.issue_pod(&pod_id, now, HOUR).unwrap();
        let node = ca.issue("node-1", now, HOUR).unwrap();
        let svc = ca
            .issue_service(&ServiceIdentity::new("web").unwrap(), now, HOUR)
            .unwrap();
        // A node or Service leaf presented as the client certificate of a Pod
        // endpoint is rejected by the Pod verifier, live.
        for leaf in [&node, &svc] {
            assert!(handshake_named(
                client_config(ca.cert(), leaf).unwrap(),
                pod_server_config(ca.cert(), &pod).unwrap(),
                &pod_id.to_string(),
            )
            .is_err());
        }
        // A node or Service leaf presented as the server certificate to a Pod
        // client is rejected even when dialed by its own exact name.
        assert!(handshake_named(
            pod_client_config(ca.cert(), &pod).unwrap(),
            server_config(ca.cert(), &node).unwrap(),
            "node-1",
        )
        .is_err());
        assert!(handshake_named(
            pod_client_config(ca.cert(), &pod).unwrap(),
            server_config(ca.cert(), &svc).unwrap(),
            "svc.web",
        )
        .is_err());
        // Revocation reaches the Pod configs too: a revoked Pod client leaf is
        // refused by a Pod server that shares the revocation list.
        let peer = ca
            .issue_pod(&PodIdentity::new("api-0", 7).unwrap(), now, HOUR)
            .unwrap();
        let revoked = SharedRevocations::default();
        revoked.revoke_leaf(&peer).unwrap();
        let trust = Trust::new(&[ca.cert().clone()])
            .unwrap()
            .with_revocations(revoked);
        assert!(handshake_named(
            pod_client_config(ca.cert(), &peer).unwrap(),
            trust
                .pod_server_config(&PodLeafResolver::new(&pod).unwrap())
                .unwrap(),
            &pod_id.to_string(),
        )
        .is_err());
    }

    #[test]
    fn service_configs_handshake_between_service_leaves() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let server_id = ServiceIdentity::new("web").unwrap();
        let client_id = ServiceIdentity::new("api").unwrap();
        let server = ca.issue_service(&server_id, now, HOUR).unwrap();
        let client = ca.issue_service(&client_id, now, HOUR).unwrap();
        let (c, s) = handshake_named(
            trust
                .service_client_config(&ServiceLeafResolver::new(&client).unwrap())
                .unwrap(),
            trust
                .service_server_config(&ServiceLeafResolver::new(&server).unwrap())
                .unwrap(),
            &server_id.to_string(),
        )
        .unwrap();
        // Each side was presented the other Service's leaf, pinned to exactly
        // that Service, not just any leaf.
        let presented_client = &s.peer_certificates().unwrap()[0];
        assert_eq!(service_identity_of(presented_client).unwrap(), client_id);
        assert_eq!(
            trust.verify_service_client(presented_client, now).unwrap(),
            client_id
        );
        assert_eq!(
            service_identity_of(&c.peer_certificates().unwrap()[0]).unwrap(),
            server_id
        );
        // The free-function forms build the same configs.
        handshake_named(
            service_client_config(ca.cert(), &client).unwrap(),
            service_server_config(ca.cert(), &server).unwrap(),
            &server_id.to_string(),
        )
        .unwrap();
        // Dialing a different Service than the presented leaf names is refused.
        assert!(handshake_named(
            service_client_config(ca.cert(), &client).unwrap(),
            service_server_config(ca.cert(), &server).unwrap(),
            "svc.other",
        )
        .is_err());
    }

    #[test]
    fn service_resolver_refuses_non_service_leaves() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let web_id = ServiceIdentity::new("web").unwrap();
        let web = ca.issue_service(&web_id, now, HOUR).unwrap();
        let other = ca
            .issue_service(&ServiceIdentity::new("api").unwrap(), now, HOUR)
            .unwrap();
        let pod = ca
            .issue_pod(&PodIdentity::new("web-0", 42).unwrap(), now, HOUR)
            .unwrap();
        let node = ca.issue("node-1", now, HOUR).unwrap();
        // A CA certificate paired with a leaf key is still not a Service leaf.
        let ca_as_leaf = Leaf {
            identity: "fleetr-ca".to_string(),
            serial: 0,
            usage: Usage::Peer,
            cert: ca.cert().clone(),
            key: node.key.clone_key(),
            not_after: ca.not_after(),
        };
        for leaf in [&pod, &node, &ca_as_leaf] {
            assert!(
                matches!(
                    ServiceLeafResolver::new(leaf),
                    Err(Error::BadServiceIdentity)
                ),
                "CN {} must be refused",
                leaf.identity
            );
            assert!(matches!(
                service_server_config(ca.cert(), leaf),
                Err(Error::BadServiceIdentity)
            ));
            assert!(matches!(
                service_client_config(ca.cert(), leaf),
                Err(Error::BadServiceIdentity)
            ));
        }
        // Swap refuses the same leaves and a leaf for another Service, leaving
        // the current leaf presented; a renewal for the same Service swaps in.
        let resolver = ServiceLeafResolver::new(&web).unwrap();
        assert_eq!(resolver.identity(), &web_id);
        for leaf in [&pod, &node, &other] {
            assert!(matches!(
                resolver.swap(leaf),
                Err(Error::BadServiceIdentity)
            ));
        }
        let renewed = ca.issue_service(&web_id, now, HOUR).unwrap();
        resolver.swap(&renewed).unwrap();
        assert!(matches!(
            resolver.swap(&other),
            Err(Error::BadServiceIdentity)
        ));
        // After the refused swap the renewed web leaf is still what a peer is
        // presented, byte for byte.
        let peer = ca
            .issue_service(&ServiceIdentity::new("api").unwrap(), now, HOUR)
            .unwrap();
        let (_, s) = handshake_named(
            trust.service_client_config(&resolver).unwrap(),
            service_server_config(ca.cert(), &peer).unwrap(),
            "svc.api",
        )
        .unwrap();
        assert_eq!(s.peer_certificates().unwrap()[0], renewed.cert);
        // Even a resolver that somehow holds a non-Service leaf presents
        // nothing: both handshake directions fail instead of presenting it.
        let poisoned = Arc::new(ServiceLeafResolver {
            inner: LeafResolver::new(&node).unwrap(),
            identity: web_id.clone(),
        });
        assert!(!ResolvesClientCert::has_certs(poisoned.as_ref()));
        assert!(handshake_named(
            service_client_config(ca.cert(), &peer).unwrap(),
            trust.service_server_config(&poisoned).unwrap(),
            &web_id.to_string(),
        )
        .is_err());
        assert!(handshake_named(
            trust.service_client_config(&poisoned).unwrap(),
            service_server_config(ca.cert(), &web).unwrap(),
            &web_id.to_string(),
        )
        .is_err());
    }

    #[test]
    fn service_configs_reject_non_service_peers() {
        let now = SystemTime::now();
        let ca = Ca::generate("fleetr-ca", now, DAY).unwrap();
        let trust = Trust::new(&[ca.cert().clone()]).unwrap();
        let web_id = ServiceIdentity::new("web").unwrap();
        let web = ca.issue_service(&web_id, now, HOUR).unwrap();
        let other = ca
            .issue_service(&ServiceIdentity::new("api").unwrap(), now, HOUR)
            .unwrap();
        let pod = ca
            .issue_pod(&PodIdentity::new("web-0", 42).unwrap(), now, HOUR)
            .unwrap();
        let node = ca.issue("node-1", now, HOUR).unwrap();
        // The verifiers refuse Pod, node and other-Service leaves directly.
        for leaf in [&pod, &node] {
            assert!(trust.verify_service_client(&leaf.cert, now).is_err());
            assert!(trust
                .verify_service_server(&leaf.cert, &web_id, now)
                .is_err());
        }
        assert!(trust
            .verify_service_server(&other.cert, &web_id, now)
            .is_err());
        // A Pod or node leaf presented as the client certificate of a Service
        // endpoint is rejected by the Service verifier, live. The node case is
        // the one that fails if the Service configs ever fall back to the
        // generic peer (node) verifiers, which accept node leaves.
        for leaf in [&pod, &node] {
            assert!(handshake_named(
                client_config(ca.cert(), leaf).unwrap(),
                service_server_config(ca.cert(), &web).unwrap(),
                &web_id.to_string(),
            )
            .is_err());
        }
        // A Pod or node leaf presented as the server certificate to a Service
        // client is rejected even when dialed by its own exact name.
        assert!(handshake_named(
            service_client_config(ca.cert(), &web).unwrap(),
            server_config(ca.cert(), &node).unwrap(),
            "node-1",
        )
        .is_err());
        assert!(handshake_named(
            service_client_config(ca.cert(), &web).unwrap(),
            pod_server_config(ca.cert(), &pod).unwrap(),
            "pod.web-0.r42",
        )
        .is_err());
        // Another Service's leaf cannot impersonate the dialed Service.
        assert!(handshake_named(
            service_client_config(ca.cert(), &web).unwrap(),
            service_server_config(ca.cert(), &other).unwrap(),
            &web_id.to_string(),
        )
        .is_err());
        // Revocation reaches the Service configs too: a revoked Service client
        // leaf is refused by a Service server sharing the revocation list.
        let revoked = SharedRevocations::default();
        revoked.revoke_leaf(&other).unwrap();
        let trust = Trust::new(&[ca.cert().clone()])
            .unwrap()
            .with_revocations(revoked);
        assert!(handshake_named(
            service_client_config(ca.cert(), &other).unwrap(),
            trust
                .service_server_config(&ServiceLeafResolver::new(&web).unwrap())
                .unwrap(),
            &web_id.to_string(),
        )
        .is_err());
    }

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
            .with_root_certificates({
                let mut r = RootCertStore::empty();
                r.add(ca.cert().clone()).unwrap();
                r
            })
            .with_no_client_auth();
        assert!(handshake(anon, server_config(ca.cert(), &server).unwrap()).is_err());
    }
}
