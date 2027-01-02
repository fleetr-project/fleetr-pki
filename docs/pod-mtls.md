# Pod-to-Pod mTLS: design and first slice

Status: design plus the crate-side primitives described under "Implemented in this
crate", including the Pod and Service TLS configs and leaf resolvers. The issuance
endpoints that sign Pod and Service CSRs have landed outside this crate
(fleetr-project/fleetr#306 and fleetr-project/fleetr#308 install the issuers in the
server); agent delivery and renewal wiring for Service leaves, and revocation
distribution, remain outside this crate (see "Child issues"). This document is the
deliverable of fleetr-project/fleetr-pki#7.

## Identity

A Pod leaf names one Pod incarnation, not just a Pod name:

```text
pod.<name>.r<create_revision>     e.g. pod.web-0.r42
```

- `<name>` is the Pod's `metadata.name`, a DNS label (1-63 chars of `[a-z0-9-]`,
  alphanumeric at both ends — the rule fleetr-api already enforces).
- `<create_revision>` is `ObjectMeta.create_revision`: the store revision at which
  this incarnation was created. It is server-owned, and a delete followed by a
  re-create under the same name yields a larger value, so a leaf minted for the old
  incarnation never verifies as the new Pod. The `r` prefix keeps the last label
  non-numeric, which a TLS server name requires (a bare numeric last label is
  rejected as an invalid DNS name; measured against rustls when this was written).
- There is no namespace component because fleetr resources have no namespace today.
  If namespaces are added, the form gains a label and old leaves stop parsing. That
  is the safe direction: a format change must not silently re-interpret old leaves.
- The identity string is the leaf's subject CN and its single DNS SAN, so it can be
  used directly as the TLS server name when dialing that Pod incarnation, and a peer
  maps a verified identity back to the Pod by parsing it — no lookup table. The
  subject also carries organizational unit `fleetr-pod`, the usage marker the
  verifiers in this crate check (see "Usage separation").
- Parsing is strict: exactly the canonical form. Extra labels, a leading zero, a
  sign, revision 0 ("not stored yet") and non-DNS-label names are all rejected, so
  two different strings never name the same incarnation.
- Service identity mirrors the Pod form without the incarnation:
  `svc.<name>`, where `<name>` is the Service's `metadata.name` under the same
  DNS-label rule. A Service name is stable across Pod incarnations, so it cannot
  carry a create revision; the leaf names the Service itself, not whichever Pod
  terminates its traffic. The identity string is likewise the CN and single DNS
  SAN, the subject carries organizational unit `fleetr-svc` (a distinct marker
  from `fleetr-pod`, so the two leaf kinds are never interchangeable), and parsing
  is equally strict: exactly `svc.<name>`, no extra labels, no other case. The
  primitives are implemented (`ServiceIdentity`, `Usage::Service`,
  `Ca::issue_service`, `service_identity_of`, `Trust::verify_service_client` /
  `verify_service_server`, `Trust::service_server_config` /
  `service_client_config` with `ServiceLeafResolver`); the issuance endpoint that
  signs Service CSRs has landed outside this crate (child issue 6 below), and
  issuance policy stays out of this crate. `Ca::issue_with` refuses the
  `pod.` prefix for non-Pod usages and the `svc.` prefix for non-Service usages,
  so no node, agent or admin leaf can squat either namespace.

Hypothesis: a CN longer than the X.520 upper bound of 64 chars (a 63-char Pod name
plus the prefix and revision) is accepted by rcgen and x509-parser — verified by
issuing and reloading such a leaf while writing this — but a stricter third-party
verifier might reject it. The SAN is the authoritative name for TLS; the CN mirrors
it for operators. Verify against any non-rustls peer before relying on long names.

## Lifetime and renewal

- Pod leaves are short-lived: validity is the smaller of one hour and the CA's
  remaining validity (the clamp `Ca::issue_with` already applies). A Pod's total
  lifetime is not known at issuance, so validity is never tied to it directly;
  instead the agent renews at two thirds of the leaf's life (`Leaf::needs_renewal`
  with `renew_before = validity / 3`) for as long as the Pod incarnation exists and
  is bound to that node. Renewal mints a fresh serial for the same identity.
- A leaf therefore outlives its Pod by at most the remaining validity if revocation
  (below) is missed, and by nothing once renewal stops and the leaf expires. Short
  validity is the bound that makes revocation best-effort acceptable.
- Clock skew is handled by the existing 60-second backdating of `not_before`.

## Issuance path

The CA key must not land on every node, and a Pod's private key must not leave the
node it runs on. The target flow is therefore CSR-based:

1. The agent generates the key pair on the node when the Pod is bound there.
2. The agent sends a CSR to the API server over its existing mutually authenticated
   agent connection, naming the Pod and its create revision.
3. The API server authorizes: the agent identity must be the node the Pod is bound
   to (`spec.nodeName`), the Pod must exist at exactly that create revision, and
   Pod mTLS must be enabled for the cluster (see "Precondition"). Only then does it
   sign, stamping CN, SAN, OU and extended key usages itself and ignoring whatever
   identity the CSR requested.
4. The signed leaf returns to the agent; the private key never left the node, and
   nothing secret is stored in an API object.

`Ca::issue_pod` in this crate generates the key at the CA and returns it with the
leaf. That is the interim primitive the tests exercise, not the target flow: it may
only be used by a caller that already holds the CA key and delivers the leaf key to
the bound agent over the authenticated agent channel without persisting it. The
CSR-signing primitive is `Ca::sign_pod_csr` (child issue 1, done): it verifies
the CSR's self-signature, accepts only the ECDSA P-384 keys this crate issues for,
ignores every identity the CSR requests, stamps CN/SAN/OU/EKU from the authorized
`PodIdentity`, and returns only the leaf certificate. `issue_pod` stays for tests
and for the server-side interim path. The next step is the API issuance endpoint
and authorization (child issue 3).

## Delivery into the Pod

- The leaf and key are delivered as files on a tmpfs-backed mount that only the
  Pod's containers can read (mode 0400), refreshed by atomic rename so a reader
  never sees a half-written pair. Rotation is then a file swap; a workload that
  watches the files (or is restarted by the agent on renewal failure) picks up the
  new leaf before the old one expires.
- Environment variables are rejected: they leak through `/proc/<pid>/environ` to
  anything that can read the process, they cannot be rotated without restarting
  the container, and they end up in crash dumps and debug output.
- The key is never written to a persistent volume, never placed in an API object,
  and is deleted with the Pod's runtime state.

## Revocation

- On Pod deletion, the API server revokes the leaf serials it issued for that
  incarnation. On reschedule to another node, the old node's serial is revoked and
  the new node gets a fresh key pair and serial for the same identity (same Pod
  object, same create revision). On re-create, the identity itself changes, so the
  old leaf fails identity checks even before revocation arrives.
- Revocation lists reach verifiers through the existing `SharedRevocations`
  mechanism, which takes effect on the next handshake without rebuilding configs.
  Distributing the list to agents and Pods is a child issue; until it exists, the
  one-hour validity is the revocation bound, which is why validity stays short.
- Session resumption stays disabled in the configs this crate builds, so a revoked
  or expired leaf cannot be extended by resuming an old session.

## Usage separation

A Pod leaf must not be usable as a node, agent or admin leaf, and vice versa; a
Service leaf must not verify as any of those, nor as a Pod leaf, and vice versa.
The extended key usages cannot express this (a Pod both dials and accepts, like a
peer; a Service leaf likewise), so separation is enforced by identity namespace
plus the OU marker, in the verifiers of this crate:

- `Trust::verify_client` and `Trust::verify_server` — and the rustls configs built
  from them, which node/API/agent endpoints use — reject any leaf carrying the
  `fleetr-pod` or `fleetr-svc` marker, even when the caller asks for its exact
  identity string, and any leaf whose CN or a DNS SAN is in the reserved
  `pod.`/`svc.` namespaces even without the marker. That second half matters
  because the CSR-signing path (`Ca::sign_pod_csr`) shares the CA key: a stamping
  bug there must not produce a Pod-identity leaf that node/API endpoints accept.
- `Trust::verify_pod_client` and `Trust::verify_pod_server` require a well-formed
  Pod leaf: marker present, CN and single DNS SAN agreeing, identity parsing
  strictly. A node/agent/admin or Service leaf is rejected even though it chains
  to the same CA. `verify_pod_server` additionally pins the exact incarnation.
- `Trust::verify_service_client` and `Trust::verify_service_server` are the
  Service counterparts: well-formed Service leaf required, the Service name
  returned/pinned, Pod and node/agent/admin leaves rejected.
- At issuance, `Usage::Pod` requires a parseable Pod identity and stamps the Pod
  marker, `Usage::Service` likewise with the Service marker; other usages refuse
  the reserved prefixes. Reloading a leaf from PEM keeps `Usage::Pod` /
  `Usage::Service` instead of collapsing it to `Usage::Peer` (same EKUs), refuses
  a marker-less reserved-identity leaf (or a leaf carrying both markers) outright,
  and renewal keeps the usage.

Limit, stated plainly: a generic TLS stack that does not use this crate's
verifiers sees only the EKUs and would accept a Pod or Service leaf as a peer
leaf. Every fleetr endpoint must therefore verify through `Trust`; an endpoint
that builds its own webpki verifier silently drops the separation. The Pod and
Service TLS configs below make the right thing the easy thing for Pod and Service
endpoints: a Service endpoint that hand-rolls its rustls config instead of using
`Trust::service_server_config` / `service_client_config` drops the separation
just as silently.

Authorization between Pods (which Pod may talk to which) is not decided here; a
verified Pod identity is the input such a policy would consume, and it is out of
scope for this epic.

## Precondition: no networking, no leaves

Pod mTLS is meaningful only once Pod networking and Service identity exist
(fleetr-project/fleetr-runtime#14). Until then:

- No Pod leaf is issued for real traffic, and no code path falls back to plaintext
  Pod-to-Pod traffic "because mTLS is not ready". Absent networking is an explicit
  precondition failure, not a silent downgrade.
- The primitives in this crate are exercised by tests only. Enabling issuance is
  part of the agent-injection child issue, gated on the networking work.

## Implemented in this crate

- `PodIdentity`: typed name + create revision, strict parse/format round-trip.
- `Usage::Pod` and `Ca::issue_pod`, with the reserved-namespace issuance guards.
- `Ca::sign_pod_csr`: CSR signing for Pod leaves (child issue 1) — signature
  verified, requested identity ignored, authorized identity stamped, leaf
  certificate only returned.
- `generate_pod_csr`: the agent-side counterpart — a fresh ECDSA P-384 key pair
  and a DER CSR for it that claims no identity at all (no CN, OU, SAN or
  requested extensions, so no reserved-namespace name), returning the private
  key as PEM for the agent's mode-0400 tmpfs delivery. The key must never leave
  the Node; only the CSR is sent for signing.
- `pod_identity_of`: extracts the identity from a presented certificate, checking
  marker, CN and SAN agreement (shape only, no chain check).
- `Trust::verify_pod_client` / `Trust::verify_pod_server`: chain, EKU, expiry,
  revocation and usage separation, returning/pinning the incarnation.
- `Trust::pod_server_config` / `Trust::pod_client_config` (child issue 2): rustls
  configs built on the Pod verifiers, with session resumption disabled like the
  node configs. They present through `PodLeafResolver`, which pins one Pod
  incarnation and refuses to present a non-Pod leaf (node, Service or CA) or a
  leaf for another incarnation, at construction, at renewal swap, and again at
  presentation time.
- `ServiceIdentity`: typed Service name, strict parse/format round-trip.
- `Usage::Service` and `Ca::issue_service`, with the same reserved-namespace
  issuance guards and lifetime clamp as Pod leaves.
- `Ca::sign_service_csr`: CSR signing for Service leaves, mirroring
  `Ca::sign_pod_csr` — signature verified, requested identity ignored,
  authorized identity stamped, leaf certificate only returned. Primitives
  only: no issuance policy yet.
- `service_identity_of` and `Trust::verify_service_client` /
  `verify_service_server`: the Service counterparts of the Pod helpers,
  returning/pinning the Service name.
- `generate_service_csr`: the agent-side counterpart of `generate_pod_csr` — a
  fresh key pair and an identity-less CSR; only the CSR is sent for signing.
- `Trust::service_server_config` / `service_client_config`
  (fleetr-project/fleetr-pki#26): rustls configs built on the Service verifiers,
  with session resumption disabled like the node and Pod configs. They present
  through `ServiceLeafResolver`, which pins one Service name and refuses to
  present a non-Service leaf (Pod, node or CA) or a leaf for another Service, at
  construction, at renewal swap, and again at presentation time.
- Pod- and Service-leaf rejection in the existing client/server verifiers and
  rustls configs.
- PEM reload and renewal preserve the Pod and Service usages.

## Child issues

Proposed, in sequence. Each is independently executable once its dependencies
close; cross-repo children are listed for the planner to file in their repos.

1. ~~**CSR signing primitive for Pod leaves**~~ — done (`Ca::sign_pod_csr`,
   fleetr-project/fleetr-pki#14). The next step is child issue 3, the API
   issuance endpoint.
2. ~~**Pod TLS configs**~~ — done (`Trust::pod_server_config` /
   `pod_client_config` with `PodLeafResolver`, fleetr-project/fleetr-pki#20).
3. **API issuance endpoint and authorization** — fleetr-api (companion in fleetr).
   Accept a Pod CSR from an agent, check node binding and create revision, sign via
   child 1, record issued serials per incarnation for revocation. Depends on:
   child 1.
4. **Agent key generation, delivery and renewal** — fleetr-agent (companion in
   fleetr). The crate-side generation primitive is done (`generate_pod_csr`,
   fleetr-project/fleetr-pki#22); the agent wiring remains. Generate the key on
   the node, request the leaf via child 3, mount it
   tmpfs 0400 into the Pod, renew at two thirds of validity, delete on Pod
   removal. Gated on Pod networking existing. Depends on: children 2, 3 and
   fleetr-project/fleetr-runtime#14.
5. **Revocation distribution to agents and Pods** — fleetr (integration), with
   fleetr-pki/fleetr-agent companions as needed. Push `SharedRevocations` updates
   on Pod deletion/reschedule so revocation lands before leaf expiry. Depends on:
   children 3, 4.
6. ~~**Service identity issuance**~~ — the crate-side primitives are done
   (fleetr-project/fleetr-pki#16, CSR generation and signing, and the Service TLS
   configs in fleetr-project/fleetr-pki#26) and the Service CSR issuer endpoint
   has landed in the server (fleetr-project/fleetr#308). Agent delivery and
   renewal wiring for Service leaves remains outside this crate.
