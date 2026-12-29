//! Sealing and opening a tenant's LLM provider key.
//!
//! A tenant's OpenAI or Anthropic key bills to their account and is useful to
//! an attacker on its own, so Brain stores it sealed and holds the plaintext
//! only for the moment it takes to sign an outbound provider call. Nothing
//! that leaves this module can reconstruct a key: the credential store holds
//! ciphertext, and the read path returns a provider, a model and a display
//! fingerprint.
//!
//! # The binding is load-bearing
//!
//! Each secret is sealed against the namespace, the provider and the purpose
//! it belongs to, and those three are authenticated alongside the ciphertext.
//! Moving one tenant's stored row into another tenant's slot therefore fails
//! to open rather than yielding a usable key, which is what keeps write access
//! to the credential table from becoming a way to spend someone else's
//! provider budget. The purpose is in the binding for the same reason: a key
//! registered for chat completion cannot be opened as an embedding credential
//! and sent to an embedding endpoint.
//!
//! # Rotation
//!
//! The id of the key-encryption key used for a seal travels in the clear
//! beside the ciphertext. Several key-encryption keys can be live at once, so
//! an operator can introduce a new one, have new seals use it, and leave
//! existing rows readable until they are re-sealed.

use std::collections::HashMap;
use std::fmt;

use aws_lc_rs::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305, NONCE_LEN};
use aws_lc_rs::rand::fill;
use zeroize::Zeroizing;

/// Length of a raw key-encryption key, in bytes.
pub const KEK_LEN: usize = 32;

/// Identifies which key-encryption key sealed a given secret, so that more
/// than one can be live during a rotation.
pub type KekId = u32;

/// What can go wrong sealing or opening a secret.
///
/// Deliberately coarse on the open path: a caller cannot tell a wrong key
/// from a tampered ciphertext from a secret that belongs to another tenant,
/// because that distinction would answer questions about data the caller is
/// not entitled to. Operators get the detail from logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CryptoError {
    /// The supplied key material was not a valid key-encryption key.
    #[error("invalid key-encryption key: must be {KEK_LEN} raw bytes")]
    InvalidKek,
    /// No key-encryption key is loaded for the id this ciphertext names.
    #[error("no key-encryption key loaded for id {0}")]
    UnknownKekId(KekId),
    /// Sealing failed.
    #[error("sealing failed")]
    SealFailed,
    /// Opening failed: wrong key, tampered ciphertext, or a secret sealed for
    /// a different namespace, provider or purpose.
    #[error("opening failed")]
    OpenFailed,
}

/// The authenticated domain of a ciphertext.
///
/// A structural tag, authenticated with the ciphertext. Without it the two
/// uses are separated only by the shape of the strings a caller happens to
/// pass — a row id is `hex:hex:hex:hex:nanos` and a credential label is a
/// provider name, so they do not collide today — and a convention nothing
/// enforces is one a later caller can break by picking a label that looks
/// like a row id. With it, a credential ciphertext does not open as a row
/// payload whatever the strings are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]

enum BindingKind {
    /// A namespace-default provider credential.
    Credential,
    /// A payload on a row, beneath a data key.
    Row,
    /// A provider credential owned by an exact space generation.
    SpaceCredential,
    /// A derived lexical file owned by an exact space generation.
    DerivedLexical,
}

impl BindingKind {
    /// The byte that opens the authenticated encoding. No value is NUL,
    /// so the tag can never be read as an empty leading field.
    const fn tag(self) -> u8 {
        match self {
            Self::Credential => 1,
            Self::Row => 2,
            Self::SpaceCredential => 3,
            Self::DerivedLexical => 4,
        }
    }
}

/// The lexical index that owns a file within its generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DerivedLexicalScope {
    MemoryText,
    StatementText,
}

impl DerivedLexicalScope {
    const fn tag(self) -> u8 {
        match self {
            Self::MemoryText => 1,
            Self::StatementText => 2,
        }
    }
}

/// The logical file name and one physical rewrite within a lexical index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DerivedLexicalFile<'a> {
    format_version: u16,
    scope: DerivedLexicalScope,
    filename: &'a [u8],
    file_id: [u8; 16],
}

impl<'a> DerivedLexicalFile<'a> {
    /// `filename` is the canonical name relative to the index directory.
    #[must_use]
    pub const fn new(
        format_version: u16,
        scope: DerivedLexicalScope,
        filename: &'a [u8],
        file_id: [u8; 16],
    ) -> Self {
        Self {
            format_version,
            scope,
            filename,
            file_id,
        }
    }
}

/// The authenticated position and extent of a lexical file record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DerivedLexicalRecord {
    Header,
    Chunk {
        index: u64,
        plaintext_len: u32,
    },
    Eof {
        total_plaintext_len: u64,
        chunk_count: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BindingScope<'a> {
    NamespaceCredential {
        namespace: &'a str,
        provider: &'a str,
        purpose: &'a str,
    },
    Row {
        namespace: &'a str,
        row_id: &'a str,
        purpose: &'a str,
    },
    SpaceCredential {
        namespace: &'a [u8; 16],
        space: &'a [u8; 16],
        generation: &'a [u8; 16],
        provider_route: &'a [u8; 32],
        purpose: &'a str,
    },
    DerivedLexical {
        namespace: &'a [u8; 16],
        space: &'a [u8; 16],
        generation: &'a [u8; 16],
        file: DerivedLexicalFile<'a>,
        record: DerivedLexicalRecord,
    },
}

/// Authenticated scope and purpose of a sealed value.
///
/// - [`Binding::credential`] — a namespace-default provider key, bound to
///   the namespace, the credential label and its purpose.
/// - [`Binding::space_credential`] — a provider key bound to its physical
///   generation, provider route and purpose.
/// - [`Binding::derived_lexical`] — a lexical record bound to its physical
///   generation, logical file, rewrite and position.
/// - [`Binding::row`] — a payload on a row, bound to the **scope-qualified
///   row id**, so a ciphertext cannot be relocated to another row, subject,
///   space or instant and still open. This is the associated data the key
///   tree requires of every payload beneath a data key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding<'a> {
    scope: BindingScope<'a>,
}

impl<'a> Binding<'a> {
    /// A stored provider credential: namespace, the tenant's label for it,
    /// and what it may be spent on.
    #[must_use]
    pub const fn credential(namespace: &'a str, provider: &'a str, purpose: &'a str) -> Self {
        Self {
            scope: BindingScope::NamespaceCredential {
                namespace,
                provider,
                purpose,
            },
        }
    }

    /// A credential bound to the checked owner and canonical provider route.
    #[must_use]
    pub const fn space_credential(
        namespace: &'a [u8; 16],
        space: &'a [u8; 16],
        generation: &'a [u8; 16],
        provider_route: &'a [u8; 32],
        purpose: &'a str,
    ) -> Self {
        Self {
            scope: BindingScope::SpaceCredential {
                namespace,
                space,
                generation,
                provider_route,
                purpose,
            },
        }
    }

    /// A lexical file record bound to the physical generation that owns it.
    #[must_use]
    pub const fn derived_lexical(
        namespace: &'a [u8; 16],
        space: &'a [u8; 16],
        generation: &'a [u8; 16],
        file: DerivedLexicalFile<'a>,
        record: DerivedLexicalRecord,
    ) -> Self {
        Self {
            scope: BindingScope::DerivedLexical {
                namespace,
                space,
                generation,
                file,
                record,
            },
        }
    }

    /// A payload on a row, bound to its **scope-qualified row id**.
    ///
    /// The row id is the associated data, which is what stops a ciphertext
    /// being relocated: an id that names the space, the row, its subject and
    /// the instant it was recorded binds the ciphertext to all four at once,
    /// and a ciphertext moved to any other row fails to open rather than
    /// decrypting as that row's content. The caller renders the id, because
    /// the caller is the layer that knows what qualifies a row — this crate
    /// only authenticates it.
    ///
    /// `purpose` names the row class, so two payload kinds on one row — a
    /// mention and its vector, say — do not open as each other.
    #[must_use]
    pub const fn row(
        namespace: &'a str,
        scope_qualified_row_id: &'a str,
        purpose: &'a str,
    ) -> Self {
        Self {
            scope: BindingScope::Row {
                namespace,
                row_id: scope_qualified_row_id,
                purpose,
            },
        }
    }
}

impl Binding<'_> {
    const fn kind(self) -> BindingKind {
        match self.scope {
            BindingScope::NamespaceCredential { .. } => BindingKind::Credential,
            BindingScope::Row { .. } => BindingKind::Row,
            BindingScope::SpaceCredential { .. } => BindingKind::SpaceCredential,
            BindingScope::DerivedLexical { .. } => BindingKind::DerivedLexical,
        }
    }

    /// The leading domain tag selects the encoding. Space credentials
    /// authenticate fixed-width owner and provider-route bytes before purpose.
    fn as_bytes(&self) -> Vec<u8> {
        let (namespace, target, purpose) = match self.scope {
            BindingScope::NamespaceCredential {
                namespace,
                provider,
                purpose,
            } => (namespace, provider, purpose),
            BindingScope::Row {
                namespace,
                row_id,
                purpose,
            } => (namespace, row_id, purpose),
            BindingScope::SpaceCredential {
                namespace,
                space,
                generation,
                provider_route,
                purpose,
            } => {
                let mut out = Vec::with_capacity(1 + 3 * 16 + 32 + purpose.len());
                out.push(self.kind().tag());
                out.extend_from_slice(namespace);
                out.extend_from_slice(space);
                out.extend_from_slice(generation);
                out.extend_from_slice(provider_route);
                out.extend_from_slice(purpose.as_bytes());
                return out;
            }
            BindingScope::DerivedLexical {
                namespace,
                space,
                generation,
                file,
                record,
            } => {
                let mut out =
                    Vec::with_capacity(1 + 3 * 16 + 2 + 1 + 8 + file.filename.len() + 16 + 17);
                out.push(self.kind().tag());
                out.extend_from_slice(namespace);
                out.extend_from_slice(space);
                out.extend_from_slice(generation);
                out.extend_from_slice(&file.format_version.to_be_bytes());
                out.push(file.scope.tag());
                out.extend_from_slice(&(file.filename.len() as u64).to_be_bytes());
                out.extend_from_slice(file.filename);
                out.extend_from_slice(&file.file_id);
                match record {
                    DerivedLexicalRecord::Header => out.push(1),
                    DerivedLexicalRecord::Chunk {
                        index,
                        plaintext_len,
                    } => {
                        out.push(2);
                        out.extend_from_slice(&index.to_be_bytes());
                        out.extend_from_slice(&plaintext_len.to_be_bytes());
                    }
                    DerivedLexicalRecord::Eof {
                        total_plaintext_len,
                        chunk_count,
                    } => {
                        out.push(3);
                        out.extend_from_slice(&total_plaintext_len.to_be_bytes());
                        out.extend_from_slice(&chunk_count.to_be_bytes());
                    }
                }
                return out;
            }
        };
        let mut out = Vec::with_capacity(namespace.len() + target.len() + purpose.len() + 4);
        out.push(self.kind().tag());
        out.push(0);
        out.extend_from_slice(namespace.as_bytes());
        out.push(0);
        out.extend_from_slice(target.as_bytes());
        out.push(0);
        out.extend_from_slice(purpose.as_bytes());
        out
    }
}

/// A sealed secret, exactly as it is persisted.
///
/// Carries no plaintext and no key material. `kek_id` is in the clear on
/// purpose — it selects the key needed to open the row and reveals nothing
/// about its contents.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone, PartialEq, Eq)]
pub struct SealedSecret {
    /// Which key-encryption key sealed this.
    pub kek_id: KekId,
    /// Per-seal nonce.
    pub nonce: [u8; NONCE_LEN],
    /// Ciphertext with its authentication tag appended.
    pub ciphertext: Vec<u8>,
}

/// Prints shape only. A `Debug` that rendered the ciphertext would put tenant
/// key material into any log line that formats a credential row.
impl fmt::Debug for SealedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SealedSecret")
            .field("kek_id", &self.kek_id)
            .field("ciphertext_len", &self.ciphertext.len())
            .finish()
    }
}

/// The key-encryption keys this process can seal and open with.
///
/// Sealing always uses the active key; opening selects by the id stored on
/// the row, which is what lets a rotation proceed without rewriting every
/// credential first.
pub struct KeyRing {
    keys: HashMap<KekId, Zeroizing<[u8; KEK_LEN]>>,
    active: KekId,
}

/// Prints the loaded ids and nothing else.
impl fmt::Debug for KeyRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut ids: Vec<_> = self.keys.keys().copied().collect();
        ids.sort_unstable();
        f.debug_struct("KeyRing")
            .field("loaded", &ids)
            .field("active", &self.active)
            .finish()
    }
}

impl KeyRing {
    /// Build a ring holding a single key, which becomes the active one.
    ///
    /// # Errors
    /// [`CryptoError::InvalidKek`] when `key` is not [`KEK_LEN`] bytes.
    pub fn new(id: KekId, key: &[u8]) -> Result<Self, CryptoError> {
        let mut ring = Self {
            keys: HashMap::new(),
            active: id,
        };
        ring.add(id, key)?;
        Ok(ring)
    }

    /// Add a key that opens existing rows without becoming the active one.
    ///
    /// # Errors
    /// [`CryptoError::InvalidKek`] when `key` is not [`KEK_LEN`] bytes.
    pub fn add(&mut self, id: KekId, key: &[u8]) -> Result<(), CryptoError> {
        let bytes: [u8; KEK_LEN] = key.try_into().map_err(|_| CryptoError::InvalidKek)?;
        self.keys.insert(id, Zeroizing::new(bytes));
        Ok(())
    }

    /// Make `id` the key new seals use. Callers switch to a key the ring
    /// already holds, so a rotation cannot leave the ring sealing under a key
    /// it is unable to open.
    ///
    /// # Errors
    /// [`CryptoError::UnknownKekId`] when `id` is not loaded.
    pub fn set_active(&mut self, id: KekId) -> Result<(), CryptoError> {
        if !self.keys.contains_key(&id) {
            return Err(CryptoError::UnknownKekId(id));
        }
        self.active = id;
        Ok(())
    }

    /// The id new seals are written under.
    #[must_use]
    pub const fn active(&self) -> KekId {
        self.active
    }

    /// Seal `plaintext` for `binding` under the active key.
    ///
    /// # Errors
    /// [`CryptoError::SealFailed`] if the system random source or the AEAD
    /// fails; [`CryptoError::UnknownKekId`] if the active key is somehow
    /// absent.
    pub fn seal(
        &self,
        plaintext: &[u8],
        binding: Binding<'_>,
    ) -> Result<SealedSecret, CryptoError> {
        let kek = self
            .keys
            .get(&self.active)
            .ok_or(CryptoError::UnknownKekId(self.active))?;

        let mut nonce = [0u8; NONCE_LEN];
        fill(&mut nonce).map_err(|_| CryptoError::SealFailed)?;

        let key = LessSafeKey::new(
            UnboundKey::new(&CHACHA20_POLY1305, kek.as_ref())
                .map_err(|_| CryptoError::InvalidKek)?,
        );

        let mut ciphertext = plaintext.to_vec();
        key.seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(binding.as_bytes()),
            &mut ciphertext,
        )
        .map_err(|_| CryptoError::SealFailed)?;

        Ok(SealedSecret {
            kek_id: self.active,
            nonce,
            ciphertext,
        })
    }

    /// Open `sealed`, which must have been sealed for the same `binding`.
    ///
    /// The plaintext comes back in a wrapper that clears itself when dropped,
    /// so a key does not outlive the call that needed it.
    ///
    /// # Errors
    /// [`CryptoError::UnknownKekId`] when the sealing key is not loaded;
    /// [`CryptoError::OpenFailed`] for a wrong key, a tampered row, or a
    /// binding that does not match.
    pub fn open(
        &self,
        sealed: &SealedSecret,
        binding: Binding<'_>,
    ) -> Result<Zeroizing<Vec<u8>>, CryptoError> {
        let kek = self
            .keys
            .get(&sealed.kek_id)
            .ok_or(CryptoError::UnknownKekId(sealed.kek_id))?;

        let key = LessSafeKey::new(
            UnboundKey::new(&CHACHA20_POLY1305, kek.as_ref())
                .map_err(|_| CryptoError::InvalidKek)?,
        );

        let mut buf = Zeroizing::new(sealed.ciphertext.clone());
        let len = key
            .open_in_place(
                Nonce::assume_unique_for_key(sealed.nonce),
                Aad::from(binding.as_bytes()),
                &mut buf,
            )
            .map_err(|_| CryptoError::OpenFailed)?
            .len();

        let mut plaintext = Zeroizing::new(buf.to_vec());
        plaintext.truncate(len);
        Ok(plaintext)
    }
}

/// Generate a fresh key-encryption key from the system random source.
///
/// # Errors
/// [`CryptoError::SealFailed`] if the system random source fails.
pub fn generate_kek() -> Result<Zeroizing<[u8; KEK_LEN]>, CryptoError> {
    let mut key = Zeroizing::new([0u8; KEK_LEN]);
    fill(key.as_mut()).map_err(|_| CryptoError::SealFailed)?;
    Ok(key)
}

/// Generate a fresh identifier for one lexical file rewrite.
///
/// # Errors
/// [`CryptoError::SealFailed`] if the system random source fails.
pub fn generate_lexical_file_id() -> Result<[u8; 16], CryptoError> {
    let mut file_id = [0; 16];
    fill(&mut file_id).map_err(|_| CryptoError::SealFailed)?;
    Ok(file_id)
}

/// A display-safe tail of a provider key, so an operator can tell *which* key
/// is installed without the key being readable again.
///
/// Shows the last four characters at most, which is too little to narrow a
/// search for the rest.
#[must_use]
pub fn fingerprint(secret: &str) -> String {
    let tail: String = secret
        .chars()
        .rev()
        .take(4)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("…{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const NS: &str = "acme";

    fn ring() -> KeyRing {
        KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap()
    }

    fn binding<'a>(namespace: &'a str, provider: &'a str) -> Binding<'a> {
        Binding::credential(namespace, provider, "chat")
    }

    #[test]
    fn a_sealed_key_opens_to_exactly_what_went_in() {
        let ring = ring();
        let b = binding(NS, "openai");
        let sealed = ring.seal(b"sk-live-secret", b).unwrap();
        assert_eq!(ring.open(&sealed, b).unwrap().as_slice(), b"sk-live-secret");
    }

    #[test]
    fn another_tenants_row_does_not_open() {
        let ring = ring();
        let sealed = ring.seal(b"sk-acme", binding("acme", "openai")).unwrap();
        assert_eq!(
            ring.open(&sealed, binding("globex", "openai")),
            Err(CryptoError::OpenFailed),
            "a row moved between tenants must fail rather than yield a key"
        );
    }

    #[test]
    fn a_row_does_not_open_under_a_different_provider() {
        let ring = ring();
        let sealed = ring.seal(b"sk-acme", binding(NS, "openai")).unwrap();
        assert_eq!(
            ring.open(&sealed, binding(NS, "anthropic")),
            Err(CryptoError::OpenFailed)
        );
    }

    #[test]
    fn a_row_does_not_open_under_a_different_purpose() {
        // A chat key opened as an embedding credential would be signed into a
        // request to an embedding endpoint the tenant never authorised it for.
        let ring = ring();
        let sealed = ring
            .seal(b"sk-acme", Binding::credential(NS, "openai", "chat"))
            .unwrap();
        assert_eq!(
            ring.open(&sealed, Binding::credential(NS, "openai", "embedding")),
            Err(CryptoError::OpenFailed)
        );
    }

    #[test]
    fn a_tampered_row_does_not_open() {
        let ring = ring();
        let b = binding(NS, "openai");
        let mut sealed = ring.seal(b"sk-acme", b).unwrap();
        sealed.ciphertext[0] ^= 0xff;
        assert_eq!(ring.open(&sealed, b), Err(CryptoError::OpenFailed));
    }

    #[test]
    fn a_namespace_boundary_cannot_be_forged_by_shifting_the_separator() {
        // Without an unambiguous separator `("a", "bc")` and `("ab", "c")`
        // would authenticate the same bytes, and one provider slot would open
        // another's row.
        let ring = ring();
        let sealed = ring.seal(b"sk", binding("a", "bc")).unwrap();
        assert_eq!(
            ring.open(&sealed, binding("ab", "c")),
            Err(CryptoError::OpenFailed)
        );
    }

    #[test]
    fn rotation_keeps_existing_rows_readable() {
        let old = generate_kek().unwrap();
        let new = generate_kek().unwrap();
        let b = binding(NS, "openai");

        let mut ring = KeyRing::new(1, old.as_ref()).unwrap();
        let sealed_under_old = ring.seal(b"sk-old", b).unwrap();

        ring.add(2, new.as_ref()).unwrap();
        ring.set_active(2).unwrap();
        let sealed_under_new = ring.seal(b"sk-new", b).unwrap();

        assert_eq!(sealed_under_old.kek_id, 1);
        assert_eq!(sealed_under_new.kek_id, 2);
        assert_eq!(
            ring.open(&sealed_under_old, b).unwrap().as_slice(),
            b"sk-old"
        );
        assert_eq!(
            ring.open(&sealed_under_new, b).unwrap().as_slice(),
            b"sk-new"
        );
    }

    #[test]
    fn a_row_sealed_under_an_unloaded_key_names_the_id_it_needs() {
        let ring = ring();
        let b = binding(NS, "openai");
        let mut sealed = ring.seal(b"sk", b).unwrap();
        sealed.kek_id = 99;
        assert_eq!(ring.open(&sealed, b), Err(CryptoError::UnknownKekId(99)));
    }

    #[test]
    fn the_ring_cannot_be_made_to_seal_under_a_key_it_cannot_open() {
        let mut ring = ring();
        assert_eq!(ring.set_active(7), Err(CryptoError::UnknownKekId(7)));
        assert_eq!(ring.active(), 1);
    }

    #[test]
    fn a_key_of_the_wrong_length_is_rejected() {
        assert_eq!(
            KeyRing::new(1, &[0u8; 16]).err(),
            Some(CryptoError::InvalidKek)
        );
    }

    #[test]
    fn two_seals_of_one_secret_differ() {
        let ring = ring();
        let b = binding(NS, "openai");
        let a = ring.seal(b"sk-same", b).unwrap();
        let c = ring.seal(b"sk-same", b).unwrap();
        assert_ne!(a.nonce, c.nonce, "each seal takes a fresh nonce");
        assert_ne!(a.ciphertext, c.ciphertext);
    }

    #[test]
    fn debug_output_carries_no_ciphertext() {
        let ring = ring();
        let sealed = ring
            .seal(b"sk-super-secret", binding(NS, "openai"))
            .unwrap();
        let rendered = format!("{sealed:?}");
        assert!(!rendered.contains("secret"), "{rendered}");
        assert!(rendered.contains("ciphertext_len"), "{rendered}");
    }

    #[test]
    fn the_key_ring_debug_lists_ids_not_keys() {
        let ring = ring();
        let rendered = format!("{ring:?}");
        assert!(rendered.contains("active: 1"), "{rendered}");
        assert!(!rendered.contains("00"), "{rendered}");
    }

    /// A scope-qualified row id, as a caller renders one: the space, the row,
    /// the subject it belongs to and the instant it was recorded.
    fn row_id(space: &str, row: &str, subject: &str, instant: u64) -> String {
        format!("{space}:{row}:{subject}:{instant}")
    }

    #[test]
    fn a_row_bound_ciphertext_does_not_open_under_a_different_row_id() {
        // Each of the four parts of the scope-qualified id, varied one at a
        // time: the payload is bound to the exact row, subject, space and
        // instant it was written for, so no relocation of the ciphertext
        // yields plaintext.
        let ring = ring();
        let here = row_id("prod", "row-42", "subject-7", 1_700_000_000);
        let sealed = ring
            .seal(b"mention: Acme Corp", Binding::row(NS, &here, "mention"))
            .unwrap();

        for (what, elsewhere) in [
            (
                "another row",
                row_id("prod", "row-43", "subject-7", 1_700_000_000),
            ),
            (
                "another subject",
                row_id("prod", "row-42", "subject-8", 1_700_000_000),
            ),
            (
                "another space",
                row_id("staging", "row-42", "subject-7", 1_700_000_000),
            ),
            (
                "another instant",
                row_id("prod", "row-42", "subject-7", 1_700_000_001),
            ),
        ] {
            assert_eq!(
                ring.open(&sealed, Binding::row(NS, &elsewhere, "mention")),
                Err(CryptoError::OpenFailed),
                "a payload relocated to {what} must not open"
            );
        }

        assert_eq!(
            ring.open(&sealed, Binding::row("globex", &here, "mention")),
            Err(CryptoError::OpenFailed),
            "nor into another namespace's row of the same id"
        );
        assert_eq!(
            ring.open(&sealed, Binding::row(NS, &here, "vector")),
            Err(CryptoError::OpenFailed),
            "nor as another payload class on the same row"
        );
        assert_eq!(
            ring.open(&sealed, Binding::row(NS, &here, "mention"))
                .unwrap()
                .as_slice(),
            b"mention: Acme Corp",
            "and it opens for its own row"
        );
    }

    #[test]
    fn a_credential_and_a_row_do_not_open_as_each_other_on_identical_strings() {
        // The structural tag, asserted as the mechanism it is. Give both
        // constructors the same three strings — the one case where the shape
        // of a row id would otherwise be the only thing keeping the two uses
        // apart — and the authenticated bytes still differ, so neither
        // ciphertext opens under the other binding.
        let credential = Binding::credential(NS, "openai", "chat");
        let row = Binding::row(NS, "openai", "chat");
        assert_ne!(
            credential, row,
            "a credential binding and a row binding are different values"
        );
        assert_ne!(
            credential.as_bytes(),
            row.as_bytes(),
            "and they authenticate different bytes"
        );

        let ring = ring();
        let as_credential = ring.seal(b"sk-acme", credential).unwrap();
        let as_row = ring.seal(b"mention: Acme Corp", row).unwrap();

        assert_eq!(
            ring.open(&as_credential, row),
            Err(CryptoError::OpenFailed),
            "a stored provider key must not open as a row payload"
        );
        assert_eq!(
            ring.open(&as_row, credential),
            Err(CryptoError::OpenFailed),
            "nor a row payload as a provider key"
        );
        assert_eq!(
            ring.open(&as_credential, credential).unwrap().as_slice(),
            b"sk-acme",
            "and each opens for the use it was sealed under"
        );
        assert_eq!(
            ring.open(&as_row, row).unwrap().as_slice(),
            b"mention: Acme Corp"
        );
    }

    #[test]
    fn binding_constructors_select_distinct_authenticated_domains() {
        assert_eq!(BindingKind::Credential.tag(), 1);
        assert_eq!(BindingKind::Row.tag(), 2);
        assert_eq!(BindingKind::SpaceCredential.tag(), 3);
        assert_eq!(
            Binding::credential(NS, "openai", "chat").kind(),
            BindingKind::Credential
        );
        assert_eq!(
            Binding::row(NS, "row-1", "mention").kind(),
            BindingKind::Row
        );
        assert_eq!(
            Binding::credential(NS, "openai", "chat").as_bytes()[0],
            BindingKind::Credential.tag(),
            "the tag leads the authenticated encoding"
        );
        assert_eq!(
            Binding::row(NS, "row-1", "mention").as_bytes()[0],
            BindingKind::Row.tag()
        );
    }

    #[test]
    fn space_credential_binding_authenticates_physical_owner_route_and_purpose() {
        let owner = [1; 16];
        let space = [2; 16];
        let generation = [3; 16];
        let route = [4; 32];
        let binding = Binding::space_credential(&owner, &space, &generation, &route, "chat");
        assert_eq!(
            binding.as_bytes(),
            [&[3][..], &owner, &space, &generation, &route, b"chat"].concat(),
        );

        let ring = ring();
        let sealed = ring.seal(b"synthetic-provider-key", binding).unwrap();
        assert_eq!(
            &*ring.open(&sealed, binding).unwrap(),
            b"synthetic-provider-key"
        );
        for foreign in [
            Binding::space_credential(&[9; 16], &space, &generation, &route, "chat"),
            Binding::space_credential(&owner, &[9; 16], &generation, &route, "chat"),
            Binding::space_credential(&owner, &space, &[9; 16], &route, "chat"),
            Binding::space_credential(&owner, &space, &generation, &[9; 32], "chat"),
            Binding::space_credential(&owner, &space, &generation, &route, "embedding"),
            Binding::credential(NS, "openai", "chat"),
            Binding::row(NS, "openai", "chat"),
        ] {
            assert_eq!(ring.open(&sealed, foreign), Err(CryptoError::OpenFailed));
        }
    }

    #[test]
    fn the_kind_tag_cannot_be_forged_from_a_namespace_or_a_purpose() {
        // The tag is a leading byte followed by a NUL, so a caller cannot
        // shift the fields along and land on the other kind's encoding: the
        // separator after the tag is what makes the first field unambiguous,
        // exactly as it does between the three strings.
        let ring = ring();
        let row = Binding::row(NS, "openai", "chat");
        let sealed = ring.seal(b"sk", row).unwrap();
        // "\u{2}\0acme": the row tag and its separator spelled into the
        // namespace of a credential binding.
        let shifted =
            String::from_utf8(vec![BindingKind::Row.tag(), 0, b'a', b'c', b'm', b'e']).unwrap();
        for forged in [
            Binding::credential(&shifted, "openai", "chat"),
            Binding::credential("", "openai", "chat"),
        ] {
            assert_eq!(
                ring.open(&sealed, forged),
                Err(CryptoError::OpenFailed),
                "no namespace spelling reproduces the other kind's tag"
            );
        }
    }

    #[test]
    fn a_fingerprint_shows_only_the_tail() {
        assert_eq!(fingerprint("sk-proj-abcdef1234"), "…1234");
        assert_eq!(fingerprint("ab"), "…ab");
        assert_eq!(fingerprint(""), "…");
    }
}

#[cfg(test)]
mod binding_encoding_tests {
    use super::*;

    #[test]
    fn binding_encoding_matches_canonical_bytes() {
        let credential = Binding::credential("ns", "provider", "purpose");
        assert_eq!(
            credential.as_bytes(),
            b"\x01\0ns\0provider\0purpose".to_vec()
        );

        let row = Binding::row("ns", "row-id", "purpose");
        assert_eq!(row.as_bytes(), b"\x02\0ns\0row-id\0purpose".to_vec());
    }

    /// The tag is what stops one ciphertext opening as the other when the three
    /// strings coincide, so the two kinds must never render alike.
    #[test]
    fn the_two_kinds_never_render_alike() {
        let c = Binding::credential("ns", "same", "same");
        let r = Binding::row("ns", "same", "same");
        assert_ne!(c.as_bytes(), r.as_bytes());
        assert_eq!(c.as_bytes()[0], 1);
        assert_eq!(r.as_bytes()[0], 2);
    }

    /// Neither tag byte may be NUL, or the leading field stops being
    /// unambiguous the way the separators keep the three strings unambiguous.
    #[test]
    fn no_tag_byte_collides_with_the_separator() {
        for b in [
            Binding::credential("n", "t", "p"),
            Binding::row("n", "t", "p"),
        ] {
            assert_ne!(b.as_bytes()[0], 0);
        }
    }
}
