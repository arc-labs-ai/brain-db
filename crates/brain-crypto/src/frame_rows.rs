//! AES-256-GCM seals for the rows of a vector frame.
//!
//! The 96-bit nonce encodes the little-endian row index followed by zeros
//! (NIST SP 800-38D §8.2.1). Each frame has a fresh random key and seals each
//! row index once, so no two seals in a frame reuse a nonce.

use aws_lc_rs::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM, NONCE_LEN};
use aws_lc_rs::rand::fill;
use zeroize::Zeroizing;

use crate::CryptoError;

/// AES-256 takes a 256-bit key.
pub const FRAME_ROW_KEY_LEN: usize = 32;

/// The row format uses the 128-bit GCM tag (NIST SP 800-38D §5.2.1.2).
pub const FRAME_ROW_TAG_LEN: usize = 16;

/// The AES-256-GCM key for one frame.
pub struct FrameRowKey(LessSafeKey);

impl FrameRowKey {
    /// Generate a fresh key and return its raw bytes for wrapping.
    ///
    /// # Errors
    /// Refuses if randomness or cipher initialization fails.
    pub fn generate() -> Result<(Self, Zeroizing<[u8; FRAME_ROW_KEY_LEN]>), CryptoError> {
        let mut material = Zeroizing::new([0; FRAME_ROW_KEY_LEN]);
        fill(material.as_mut()).map_err(|_| CryptoError::SealFailed)?;
        let key = Self::from_material(material.as_ref()).map_err(|_| CryptoError::SealFailed)?;
        Ok((key, material))
    }

    /// Initialize the cipher from an unwrapped frame key.
    ///
    /// # Errors
    /// Refuses material that is not exactly 32 bytes.
    pub fn from_material(material: &[u8]) -> Result<Self, CryptoError> {
        let key = UnboundKey::new(&AES_256_GCM, material).map_err(|_| CryptoError::OpenFailed)?;
        Ok(Self(LessSafeKey::new(key)))
    }

    /// Append a row's ciphertext and tag to `out`. Seal each index only once
    /// under this key, and use a fresh key for every frame.
    ///
    /// # Errors
    /// Returns a seal refusal and preserves the existing bytes in `out`.
    pub fn seal_row(
        &self,
        row_index: u16,
        aad: &[u8],
        plaintext: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        let start = out.len();
        out.extend_from_slice(plaintext);
        let tag = self.0.seal_in_place_separate_tag(
            row_nonce(row_index),
            Aad::from(aad),
            &mut out[start..],
        );
        match tag {
            Ok(tag) => {
                out.extend_from_slice(tag.as_ref());
                Ok(())
            }
            Err(_) => {
                out.truncate(start);
                Err(CryptoError::SealFailed)
            }
        }
    }

    /// Authenticate and open a ciphertext and its tag in place.
    ///
    /// # Errors
    /// Refuses an invalid record, key, index, or associated data. After a
    /// refusal the contents of the record must be discarded.
    pub fn open_row<'b>(
        &self,
        row_index: u16,
        aad: &[u8],
        record: &'b mut [u8],
    ) -> Result<&'b [u8], CryptoError> {
        let plaintext = self
            .0
            .open_in_place(row_nonce(row_index), Aad::from(aad), record)
            .map_err(|_| CryptoError::OpenFailed)?;
        Ok(plaintext)
    }
}

fn row_nonce(row_index: u16) -> Nonce {
    let index = row_index.to_le_bytes();
    let mut bytes = [0; NONCE_LEN];
    bytes[..index.len()].copy_from_slice(&index);
    Nonce::assume_unique_for_key(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_sealed_at_one_index_never_opens_at_another() {
        assert_eq!(
            row_nonce(0x0102).as_ref(),
            &[2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        let (key, material) = FrameRowKey::generate().unwrap();
        let aad = b"frame identity";
        let plaintext = b"row contents";
        let mut sealed = b"prefix".to_vec();
        let start = sealed.len();
        key.seal_row(0x0102, aad, plaintext, &mut sealed).unwrap();
        assert_eq!(&sealed[..start], b"prefix");
        assert_eq!(sealed.len() - start, plaintext.len() + FRAME_ROW_TAG_LEN);

        let opener = FrameRowKey::from_material(material.as_ref()).unwrap();
        for wrong in [0, 0x0103, 0x0201] {
            let mut record = sealed[start..].to_vec();
            assert_eq!(
                opener.open_row(wrong, aad, &mut record),
                Err(CryptoError::OpenFailed),
            );
        }
        assert_eq!(
            opener.open_row(0x0102, aad, &mut sealed[start..]).unwrap(),
            plaintext,
        );
    }

    #[test]
    fn a_frame_row_key_refuses_material_of_the_wrong_length() {
        assert!(FrameRowKey::from_material(&[0; FRAME_ROW_KEY_LEN]).is_ok());
        for length in [0, FRAME_ROW_KEY_LEN - 1, FRAME_ROW_KEY_LEN + 1] {
            assert_eq!(
                FrameRowKey::from_material(&vec![0; length]).err(),
                Some(CryptoError::OpenFailed),
            );
        }
    }
}
