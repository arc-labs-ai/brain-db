//! The space key: one per `(namespace, space)`, and the level every other
//! key in the tree hangs from.
//!
//! ```text
//! KEK            outside the data directory (`kek_file`, `sealed`)
//!  ▼ wraps
//! SPACE KEY      one per (namespace, space), in the KEYSTORE
//!  ▼ wraps                 · also the MAC key for entity NAME TAGS
//! SUBJECT DK     one per subject, 256-bit stored random
//!  ▼ wraps
//! ROW KEY        a shared row's own key, wrapped once per listed subject
//! ```
//!
//! # Two subkeys, never the root
//!
//! The space key is never used as a cipher key or a MAC key directly. Two
//! subkeys are derived from it, each under its own domain:
//!
//! - the **wrapping** subkey, which seals the subject data keys beneath it;
//! - the **name-tag MAC** key, which keys the keyed digest that makes a
//!   canonical entity name unique within `(space, entity type)`.
//!
//! So a holder of the name-tag MAC key cannot unwrap a data key, and a
//! holder of a wrapping subkey cannot compute a tag. Both die with the space
//! key, which is what a space or namespace purge destroys first.
//!
//! # Why a tag sits at space scope
//!
//! A uniqueness constraint over many subjects needs an index key both writes
//! can compute, and nothing derived from one subject's key is computable by
//! another. So the tag key sits at or above space scope by necessity — which
//! is also why no subject-key destruction reaches a tag, and why a tag dies
//! with the entity row that holds it.
//!
//! # Rotation invalidates every tag
//!
//! A new space key is a new MAC key, so every stored tag becomes
//! incomputable and the uniqueness index stops matching. A rotation
//! therefore reindexes the tags from the mentions, or it is refused
//! ([`TagReindex`]) — never committed with the index silently voided.

use std::fmt;

use aws_lc_rs::hmac;
use aws_lc_rs::rand::fill;
use zeroize::Zeroizing;

use crate::sealed::{Binding, CryptoError, KeyRing, SealedSecret};

/// Bytes in a space key: 256 bits of stored randomness, like every other key
/// in the tree below the KEK.
pub const SPACE_KEY_LEN: usize = 32;

/// Bytes in the name-tag MAC key.
pub const NAME_TAG_MAC_KEY_LEN: usize = 32;

/// Separates the wrapping subkey from every other use of a space key.
const WRAPPING_DOMAIN: &[u8] = b"brain/space-key/data-key-wrapping/v1";

/// Separates the name-tag MAC key from the wrapping subkey. Without it a
/// holder of one would hold the other, and a tag key handed to the entity
/// index would unwrap every data key in the space.
const NAME_TAG_DOMAIN: &[u8] = b"brain/space-key/name-tag-mac/v1";

/// A space key, held only in the keystore and only while a call needs it.
///
/// Carries no namespace and no space name: the keystore slot it came out of
/// is what binds it to a scope, and the id of that slot is in the associated
/// data of everything wrapped beneath it.
pub struct SpaceKey(Zeroizing<[u8; SPACE_KEY_LEN]>);

/// Prints shape only. A `Debug` that rendered the key would put the root of
/// a space's key tree into any log line that formats it.
impl fmt::Debug for SpaceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SpaceKey(..)")
    }
}

impl SpaceKey {
    /// Mint a space key from the system random source.
    ///
    /// # Errors
    /// [`CryptoError::SealFailed`] if the system random source fails.
    pub fn generate() -> Result<Self, CryptoError> {
        let mut key = Zeroizing::new([0u8; SPACE_KEY_LEN]);
        fill(key.as_mut()).map_err(|_| CryptoError::SealFailed)?;
        Ok(Self(key))
    }

    /// Take a space key back from the buffer the keystore unwrapped it into.
    /// The buffer is consumed, so the unwrapped bytes live on only inside
    /// the returned key.
    ///
    /// # Errors
    /// [`CryptoError::InvalidKek`] when `material` is not [`SPACE_KEY_LEN`]
    /// long.
    pub fn from_unwrapped(material: Zeroizing<Vec<u8>>) -> Result<Self, CryptoError> {
        if material.len() != SPACE_KEY_LEN {
            return Err(CryptoError::InvalidKek);
        }
        let mut key = Zeroizing::new([0u8; SPACE_KEY_LEN]);
        key.copy_from_slice(&material);
        Ok(Self(key))
    }

    /// This key sealed under `ring`, the deployment key ring, for the
    /// keystore slot `binding` names. The sealed form is the only form in
    /// which a space key leaves this type.
    ///
    /// # Errors
    /// [`CryptoError`] when `ring` cannot seal.
    pub fn seal_under(
        &self,
        ring: &KeyRing,
        binding: Binding<'_>,
    ) -> Result<SealedSecret, CryptoError> {
        ring.seal(self.0.as_ref(), binding)
    }

    /// The ring that wraps the subject data keys beneath this key at
    /// `generation`. See [`wrapping_ring`].
    ///
    /// # Errors
    /// [`CryptoError::InvalidKek`] when the derived subkey cannot form a ring.
    pub fn wrapping_ring(&self, generation: u32) -> Result<KeyRing, CryptoError> {
        wrapping_ring(self.0.as_ref(), generation)
    }

    /// The MAC key for this space's entity name tags.
    ///
    /// Domain-separated from the wrapping subkey, so handing this to the
    /// entity index does not hand it the power to unwrap a data key.
    #[must_use]
    pub fn name_tag_mac_key(&self) -> NameTagMacKey {
        NameTagMacKey(Zeroizing::new(subkey(self.0.as_ref(), NAME_TAG_DOMAIN)))
    }
}

/// The MAC key for one space's entity name tags, derived from that space's
/// key.
///
/// A tag is a keyed digest of `(entity type, normalised name)`. The
/// construction of the preimage belongs to the layer that knows what an
/// entity type is, so this type offers both halves of the seam: [`mac`] for a
/// caller that wants the MAC computed here, and [`as_bytes`] for a caller
/// keying a MAC of its own.
///
/// [`mac`]: NameTagMacKey::mac
/// [`as_bytes`]: NameTagMacKey::as_bytes
pub struct NameTagMacKey(Zeroizing<[u8; NAME_TAG_MAC_KEY_LEN]>);

/// Prints shape only.
impl fmt::Debug for NameTagMacKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NameTagMacKey(..)")
    }
}

impl NameTagMacKey {
    /// The keyed digest of `preimage`, which the caller builds from the
    /// entity type and the normalised name. Two spellings that normalise
    /// alike produce one tag and are therefore one entity.
    #[must_use]
    pub fn mac(&self, preimage: &[u8]) -> [u8; NAME_TAG_MAC_KEY_LEN] {
        let key = hmac::Key::new(hmac::HMAC_SHA256, self.0.as_ref());
        let tag = hmac::sign(&key, preimage);
        let mut out = [0u8; NAME_TAG_MAC_KEY_LEN];
        out.copy_from_slice(tag.as_ref());
        out
    }

    /// The key itself, for a caller whose tag MAC is its own: the entity
    /// layer keys its existing name-tag digest with these bytes rather than
    /// re-deriving them, so the tag construction stays with the layer that
    /// knows what an entity type is.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; NAME_TAG_MAC_KEY_LEN] {
        &self.0
    }
}

/// Why a rotation was refused, as the caller that could not reindex states
/// it. A refusal leaves the space on its old key, where every stored tag is
/// still valid.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{detail}")]
pub struct ReindexRefused {
    /// What the caller could not do, for the operator's log.
    pub detail: String,
}

impl ReindexRefused {
    /// Refuse with a reason.
    #[must_use]
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }
}

/// Reindexing every entity name tag in a space under a new MAC key.
///
/// A space-key rotation changes the name-tag MAC key, so every stored tag
/// becomes incomputable at once. The preimages — the entity mentions — are
/// outside this crate, so the keystore cannot reindex and must not pretend
/// the index survived: a rotation is committed only once an implementation
/// of this trait reports the tags recomputed, and is otherwise refused.
pub trait TagReindex {
    /// Recompute every stored name tag in `(namespace, space)` from its
    /// mentions, replacing the tags keyed by `old` with tags keyed by `new`.
    /// An entity row with no surviving mention has no preimage to reindex and
    /// is collected rather than carried forward.
    ///
    /// Returns how many tags were rewritten, which the rotation reports.
    ///
    /// # Errors
    /// [`ReindexRefused`] when the tags cannot be recomputed — which refuses
    /// the rotation rather than voiding the index.
    fn reindex(
        &mut self,
        namespace: &str,
        space: &str,
        old: &NameTagMacKey,
        new: &NameTagMacKey,
    ) -> Result<usize, ReindexRefused>;
}

/// A reindexer that refuses every rotation.
///
/// What a caller with no route to the mentions passes, so that the refusal is
/// explicit at the call site instead of being a silently voided index.
#[derive(Debug, Clone, Copy, Default)]
pub struct RefuseReindex;

impl TagReindex for RefuseReindex {
    fn reindex(
        &mut self,
        _namespace: &str,
        _space: &str,
        _old: &NameTagMacKey,
        _new: &NameTagMacKey,
    ) -> Result<usize, ReindexRefused> {
        Err(ReindexRefused::new(
            "this caller cannot reach the entity mentions, so no tag can be recomputed",
        ))
    }
}

/// A reindexer for a space that holds no tags.
///
/// The one space where a rotation needs no reindex: a space configured to
/// refuse entity extraction has no entity rows and therefore no tags. Using
/// it anywhere else voids the entity index.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoEntityTags;

impl TagReindex for NoEntityTags {
    fn reindex(
        &mut self,
        _namespace: &str,
        _space: &str,
        _old: &NameTagMacKey,
        _new: &NameTagMacKey,
    ) -> Result<usize, ReindexRefused> {
        Ok(0)
    }
}

/// The ring that wraps the keys one level below `material`.
///
/// Uniform at every level of the tree: a parent's wrapping subkey is a keyed
/// digest of the parent's own material, so the material a level uses to
/// encrypt payloads is never the material it uses to wrap its children. The
/// generation becomes the ring's key id, so a wrapping made under an earlier
/// generation of a rotated parent names the generation it needs instead of
/// failing as a corrupt ciphertext.
///
/// # Errors
/// [`CryptoError::InvalidKek`] when the derived subkey cannot form a ring.
pub fn wrapping_ring(material: &[u8], generation: u32) -> Result<KeyRing, CryptoError> {
    let subkey = Zeroizing::new(subkey(material, WRAPPING_DOMAIN));
    KeyRing::new(generation, subkey.as_ref())
}

/// HMAC-SHA256 as a one-shot KDF: 32 bytes of output under a fixed domain,
/// which is all any level of this tree needs.
fn subkey(material: &[u8], domain: &[u8]) -> [u8; 32] {
    let key = hmac::Key::new(hmac::HMAC_SHA256, material);
    let tag = hmac::sign(&key, domain);
    let mut out = [0u8; 32];
    out.copy_from_slice(tag.as_ref());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_space_key_is_stored_randomness_of_a_fixed_length() {
        let a = SpaceKey::generate().unwrap();
        let b = SpaceKey::generate().unwrap();
        assert_ne!(
            a.0.as_slice(),
            b.0.as_slice(),
            "a space key is minted random, never derived from its scope"
        );
        assert_eq!(a.0.len(), SPACE_KEY_LEN);
        assert!(SpaceKey::from_unwrapped(Zeroizing::new(vec![0u8; SPACE_KEY_LEN - 1])).is_err());
        assert!(SpaceKey::from_unwrapped(Zeroizing::new(vec![0u8; SPACE_KEY_LEN + 1])).is_err());
    }

    #[test]
    fn the_name_tag_mac_key_cannot_unwrap_what_the_space_key_wraps() {
        // Domain separation, asserted as the mechanism it is: the tag key the
        // entity index holds is not the wrapping subkey, so handing it out
        // hands out no power to unwrap a data key.
        let sk = SpaceKey::generate().unwrap();
        let tag_key = sk.name_tag_mac_key();
        assert_ne!(
            tag_key.as_bytes().as_slice(),
            sk.0.as_slice(),
            "the tag key is derived, not the space key itself"
        );

        let wrapping = sk.wrapping_ring(1).unwrap();
        let as_tag_key = KeyRing::new(1, tag_key.as_bytes()).unwrap();
        let binding = crate::sealed::Binding::row("acme", "row-1", "test");
        let sealed = wrapping.seal(b"a data key", binding).unwrap();
        assert_eq!(
            as_tag_key.open(&sealed, binding),
            Err(CryptoError::OpenFailed),
            "the name-tag MAC key must not open a wrapping made under the same space key"
        );
    }

    #[test]
    fn a_sealed_space_key_opens_only_under_its_own_slot() {
        let sk = SpaceKey::generate().unwrap();
        let ring = KeyRing::new(1, &[7u8; 32]).unwrap();
        let slot = crate::sealed::Binding::row("acme", "space-key/prod", "test");
        let other = crate::sealed::Binding::row("acme", "space-key/dev", "test");
        let sealed = sk.seal_under(&ring, slot).unwrap();
        let opened = ring.open(&sealed, slot).unwrap();
        assert_eq!(
            opened.as_slice(),
            sk.0.as_slice(),
            "the deployment ring opens the sealed space key back to its material"
        );
        assert_eq!(
            ring.open(&sealed, other),
            Err(CryptoError::OpenFailed),
            "a sealed space key is bound to the slot it was sealed for"
        );
    }

    #[test]
    fn the_wrapping_ring_is_derived_from_the_space_key_and_its_generation() {
        let sk = SpaceKey::generate().unwrap();
        let binding = crate::sealed::Binding::row("acme", "row-1", "test");
        let sealed = sk
            .wrapping_ring(3)
            .unwrap()
            .seal(b"a data key", binding)
            .unwrap();
        let reopened = SpaceKey::from_unwrapped(Zeroizing::new(sk.0.to_vec())).unwrap();
        assert_eq!(
            reopened
                .wrapping_ring(3)
                .unwrap()
                .open(&sealed, binding)
                .unwrap()
                .as_slice(),
            b"a data key",
            "the same space key derives the same wrapping ring"
        );
        assert!(
            SpaceKey::generate()
                .unwrap()
                .wrapping_ring(3)
                .unwrap()
                .open(&sealed, binding)
                .is_err(),
            "another space key cannot unwrap what this one wrapped"
        );
    }

    #[test]
    fn one_space_key_computes_one_tag_and_two_never_agree() {
        let a = SpaceKey::generate().unwrap();
        let b = SpaceKey::generate().unwrap();
        let preimage = b"Person\0Acme Corp";
        assert_eq!(
            a.name_tag_mac_key().mac(preimage),
            a.name_tag_mac_key().mac(preimage),
            "a tag is comparable across every subject in the space"
        );
        assert_ne!(
            a.name_tag_mac_key().mac(preimage),
            b.name_tag_mac_key().mac(preimage),
            "a tag is comparable across no two spaces"
        );
    }

    #[test]
    fn a_reindexer_that_cannot_reach_the_mentions_refuses() {
        let sk = SpaceKey::generate().unwrap();
        let new = SpaceKey::generate().unwrap();
        let refused = RefuseReindex
            .reindex(
                "acme",
                "prod",
                &sk.name_tag_mac_key(),
                &new.name_tag_mac_key(),
            )
            .unwrap_err();
        assert!(refused.detail.contains("mentions"), "{refused}");
        assert_eq!(
            NoEntityTags
                .reindex(
                    "acme",
                    "prod",
                    &sk.name_tag_mac_key(),
                    &new.name_tag_mac_key()
                )
                .unwrap(),
            0,
            "a space that refuses entity extraction holds no tag to reindex"
        );
    }

    #[test]
    fn key_material_is_not_rendered_by_debug() {
        let sk = SpaceKey::generate().unwrap();
        assert_eq!(format!("{sk:?}"), "SpaceKey(..)");
        assert_eq!(format!("{:?}", sk.name_tag_mac_key()), "NameTagMacKey(..)");
    }
}
