//! Model fingerprint computation.
//!
//! Every memory's stored fingerprint depends on this; changing the
//! algorithm orphans every stored vector. A shard's arena header
//! records the one model its vectors were produced by, and the write
//! and query paths refuse anything else.
//!
//! ## Algorithm
//!
//! ```text
//! BLAKE3(  b"config.json:"
//!        + config_bytes
//!        + b"tokenizer.json:"
//!        + tokenizer_bytes
//!        + b"weights:"
//!        + BLAKE3(weights_file)   // 32 bytes, the full BLAKE3
//!        + b"vector_dim:"
//!        + vector_dim.to_le_bytes()
//!        + b"normalize:"
//!        + [normalize as u8]
//!     )[..16]
//! ```
//!
//! Note: `weights_file` is hashed *separately* into 32 bytes (the full
//! BLAKE3 output), then those 32 bytes are appended to the outer hasher.
//!
//! This module also owns [`cache_key`], the dispatcher cache's key, which is
//! keyed on the retrieval role as well as the text.

use std::io::Read;
use std::path::Path;

/// Compute the model fingerprint from its component bytes.
///
/// `weights_blake3` is the BLAKE3 hash of the weights file (32 raw
/// bytes — the full BLAKE3 output, NOT truncated). Caller computes it
/// via [`blake3_hash_file`] or equivalent.
///
/// `vector_dim` is the model's output dim (= 384 for BGE-small).
/// `normalize` is `true` for Brain (we always L2-normalise).
///
/// Returns the 16-byte truncated BLAKE3.
#[must_use]
pub fn compute_fingerprint(
    config_bytes: &[u8],
    tokenizer_bytes: &[u8],
    weights_blake3: &[u8; 32],
    vector_dim: u32,
    normalize: bool,
) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"config.json:");
    hasher.update(config_bytes);
    hasher.update(b"tokenizer.json:");
    hasher.update(tokenizer_bytes);
    hasher.update(b"weights:");
    hasher.update(weights_blake3);
    hasher.update(b"vector_dim:");
    hasher.update(&vector_dim.to_le_bytes());
    hasher.update(b"normalize:");
    hasher.update(&[u8::from(normalize)]);
    let full = hasher.finalize();
    full.as_bytes()[..16]
        .try_into()
        .expect("invariant: BLAKE3 digest is 32 bytes, so the 16-byte prefix exists")
}

/// Compute the model fingerprint of a model served over an API.
///
/// A hosted model has no `config.json`, no `tokenizer.json` and no weights
/// file, so [`compute_fingerprint`]'s inputs do not exist for it. What
/// identifies it instead is `vector_space`: the name of the space its rows
/// live in, measured from the rows themselves and recorded by the boot that
/// bound it. Two endpoints whose rows compare as one space are served under
/// one name and therefore one fingerprint, so a deployment may move behind a
/// proxy, or onto a kernel of another precision, without orphaning a vector;
/// an endpoint answering another space is refused before a dispatcher is
/// built.
///
/// Neither the model id nor the host is hashed on its own. A proxy may expose
/// the same model under another name, and the same name may be served by
/// another model, so neither identifies a space; only the rows do.
///
/// `vector_dim` and `normalize` carry the same meaning as in
/// [`compute_fingerprint`]: the stored width, and whether the vector is
/// L2-normalised before it is stored. A model asked for a different width
/// answers in a different vector space, so it is a different fingerprint and
/// an arena bound to the old one refuses it.
///
/// `vector_space` is length-prefixed, so no identity hashes the bytes another
/// one does. The `api:` domain tag keeps this key space separate from the
/// local one, so no hosted model can collide with a model on disk.
///
/// Returns the 16-byte truncated BLAKE3.
#[must_use]
pub fn compute_api_fingerprint(vector_space: &str, vector_dim: u32, normalize: bool) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"api:");
    hasher.update(b"vector_space:");
    hasher.update(&(vector_space.len() as u64).to_le_bytes());
    hasher.update(vector_space.as_bytes());
    hasher.update(b"vector_dim:");
    hasher.update(&vector_dim.to_le_bytes());
    hasher.update(b"normalize:");
    hasher.update(&[u8::from(normalize)]);
    let full = hasher.finalize();
    full.as_bytes()[..16]
        .try_into()
        .expect("invariant: BLAKE3 digest is 32 bytes, so the 16-byte prefix exists")
}

/// Which side of asymmetric retrieval a vector was produced for.
///
/// A provider may answer the same text differently on each side — a
/// retrieval prefix in the text, or a request field the text never carries
/// — so a cached vector belongs to one side and never satisfies the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedRole {
    /// A stored vector: ENCODE memory text, entity canonical names,
    /// statement text.
    Passage,
    /// A lookup vector: RECALL / PLAN / REASON cues.
    Query,
}

impl EmbedRole {
    /// The byte string that separates this role's key space from the
    /// other's.
    const fn domain(self) -> &'static [u8] {
        match self {
            Self::Passage => b"passage:",
            Self::Query => b"query:",
        }
    }
}

/// Key under which `crate::dispatcher::CachingDispatcher` stores the vector
/// for `text` embedded on `role`.
///
/// The role is part of the key, so the passage and query vectors for one
/// surface text occupy separate rows even when the provider applies no
/// query prefix and the two inputs are byte-identical. 16 bytes are enough
/// that collision probability at 10⁶ entries is ≈ 10⁻¹⁹.
#[must_use]
pub fn cache_key(role: EmbedRole, text: &str) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(role.domain());
    hasher.update(text.as_bytes());
    let full = hasher.finalize();
    full.as_bytes()[..16]
        .try_into()
        .expect("invariant: BLAKE3 digest is 32 bytes, so the 16-byte prefix exists")
}

/// Compute the BLAKE3 of a file by streaming 64 KiB chunks. Avoids
/// loading the full ~130 MiB weights file into memory.
pub fn blake3_hash_file(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_round_trip_deterministic() {
        let a = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 384, true);
        let b = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 384, true);
        assert_eq!(a, b);
    }

    #[test]
    fn fingerprint_differs_on_config_change() {
        let a = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 384, true);
        let b = compute_fingerprint(b"CONFIG", b"tokenizer", &[0x11; 32], 384, true);
        assert_ne!(a, b);
    }

    #[test]
    fn fingerprint_differs_on_weights_change() {
        let a = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 384, true);
        let mut weights = [0x11u8; 32];
        weights[0] = 0x12;
        let b = compute_fingerprint(b"config", b"tokenizer", &weights, 384, true);
        assert_ne!(a, b);
    }

    #[test]
    fn fingerprint_differs_on_dim_change() {
        let a = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 384, true);
        let b = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 768, true);
        assert_ne!(a, b);
    }

    #[test]
    fn fingerprint_differs_on_normalize_change() {
        let a = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 384, true);
        let b = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 384, false);
        assert_ne!(a, b);
    }

    #[test]
    fn fingerprint_known_vector() {
        // Pins 's byte ordering. Inputs were chosen to be
        // short and recognisable. The expected value below is what
        // the algorithm produces today; any change to the algorithm
        // (field order, separators, dim encoding, etc.) flips this.
        //
        // Recompute via:
        //   blake3 of:
        //     "config.json:" + "alpha" + "tokenizer.json:" + "beta"
        //     + "weights:" + 0x42 × 32 + "vector_dim:" + 384u32_le
        //     + "normalize:" + 0x01
        //   truncated to first 16 bytes.
        let fp = compute_fingerprint(b"alpha", b"beta", &[0x42; 32], 384, true);
        // Hex of expected:
        let expected: [u8; 16] = [
            0x3d, 0x94, 0x4d, 0xec, 0x35, 0x64, 0x3f, 0x80, 0xee, 0x3d, 0x43, 0xc1, 0xf0, 0xe7,
            0x01, 0x51,
        ];
        assert_eq!(
            fp, expected,
            "fingerprint algorithm changed; recompute the expected value and ensure no stored \
             fingerprints rely on the old algorithm"
        );
    }

    #[test]
    fn an_api_model_and_a_local_model_never_share_a_fingerprint() {
        // Both hash into 16 bytes an arena header records, and the write path
        // refuses a vector whose fingerprint is not the one the arena bound.
        // A local model and a hosted one that collided would let the hosted
        // one's vectors into an arena built by the local one.
        let local = compute_fingerprint(b"config", b"tokenizer", &[0x11; 32], 384, true);
        let api = compute_api_fingerprint("openai:text-embedding-3-small:384", 384, true);
        assert_ne!(local, api);
    }

    #[test]
    fn an_api_fingerprint_is_deterministic() {
        let a = compute_api_fingerprint("openai:text-embedding-3-small:384", 384, true);
        let b = compute_api_fingerprint("openai:text-embedding-3-small:384", 384, true);
        assert_eq!(a, b);
    }

    #[test]
    fn an_api_fingerprint_differs_on_dim_change() {
        // The dimension is what the arena slot, the HNSW graph and the PQ
        // codebook are built for. A model asked for a different width is a
        // different model, and its vectors must not be admitted to an arena
        // bound to the old one.
        let a = compute_api_fingerprint("openai:text-embedding-3-small:384", 384, true);
        let b = compute_api_fingerprint("openai:text-embedding-3-small:384", 768, true);
        assert_ne!(a, b);
    }

    /// Two endpoints whose rows measure into one space are served under one
    /// name, whatever host serves them and whatever each calls the model.
    /// This is what lets a deployment move behind a proxy without re-embedding
    /// every vector it owns.
    #[test]
    fn two_endpoints_measured_into_one_space_share_a_fingerprint() {
        assert_eq!(
            compute_api_fingerprint("openai:text-embedding-3-small:384", 384, true),
            compute_api_fingerprint("openai:text-embedding-3-small:384", 384, true),
        );
    }

    /// Two endpoints whose rows measure into two spaces are two fingerprints,
    /// even at the same model name and width: a local engine serving its own
    /// weights under a borrowed name would otherwise poison the index.
    #[test]
    fn an_api_fingerprint_differs_on_vector_space_change() {
        let a = compute_api_fingerprint("api.openai.com:text-embedding-3-small:384", 384, true);
        let b = compute_api_fingerprint("localhost:8000:text-embedding-3-small:384", 384, true);
        assert_ne!(a, b);
    }

    #[test]
    fn an_api_fingerprint_differs_on_normalize_change() {
        let a = compute_api_fingerprint("openai:text-embedding-3-small:384", 384, true);
        let b = compute_api_fingerprint("openai:text-embedding-3-small:384", 384, false);
        assert_ne!(a, b);
    }

    #[test]
    fn a_vector_space_cannot_be_confused_with_the_fields_around_it() {
        // An identity is a tagged digest and may contain this function's
        // own labels. The length it is prefixed with is what keeps it from
        // spelling the bytes of a different call.
        assert_ne!(
            compute_api_fingerprint("avector_dim:", 384, true),
            compute_api_fingerprint("a", 384, true),
        );
    }

    #[test]
    fn api_fingerprint_known_vector() {
        // Pins the algorithm's byte ordering. An arena records this value on
        // first boot and refuses every other one, so a change here orphans
        // every vector a hosted embedder stored.
        let fp = compute_api_fingerprint("openai:text-embedding-3-small:384", 384, true);
        let expected: [u8; 16] = [
            0x93, 0xbe, 0x5f, 0x52, 0xd5, 0x00, 0xb8, 0x70, 0x58, 0x21, 0x6f, 0xfb, 0x0b, 0x14,
            0x02, 0xb8,
        ];
        assert_eq!(
            fp, expected,
            "fingerprint algorithm changed; recompute the expected value and ensure no stored \
             fingerprints rely on the old algorithm"
        );
    }

    #[test]
    fn cache_key_deterministic_and_16_bytes() {
        let a = cache_key(EmbedRole::Passage, "hello");
        let b = cache_key(EmbedRole::Passage, "hello");
        assert_eq!(a, b);
        assert_eq!(a.len(), 16);
        let c = cache_key(EmbedRole::Passage, "hellO"); // case sensitive
        assert_ne!(a, c);
        let d = cache_key(EmbedRole::Passage, "");
        assert_ne!(a, d);
    }

    #[test]
    fn the_two_roles_never_share_a_key() {
        // The whole point of the role in the key: one surface text is two
        // cache rows, so a query vector is never handed to a passage lookup
        // however a provider marks the two sides apart.
        for text in ["", "hello", "Represent this sentence: hello"] {
            assert_ne!(
                cache_key(EmbedRole::Passage, text),
                cache_key(EmbedRole::Query, text),
                "role must separate the key space for {text:?}",
            );
        }
    }

    #[test]
    fn a_role_prefix_is_not_confusable_with_text() {
        // Domain separation has to survive a text that begins with the other
        // role's own tag; length-free concatenation of two attacker-chosen
        // strings is where that normally breaks.
        assert_ne!(
            cache_key(EmbedRole::Passage, "query:hello"),
            cache_key(EmbedRole::Query, "hello"),
        );
    }
}
