//! 256-bit receipt pattern key for GF(256) decoders.

/// Receipt-pattern key for the supported GF(256) decoder domain.
///
/// Bit `i` is set when codeword symbol `i` has been received.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PatternKey([u64; 4]);

impl PatternKey {
    /// Create an empty key.
    #[must_use]
    pub const fn empty() -> Self {
        Self([0; 4])
    }

    /// Set the bit for `idx` (must be `< 256`).
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < 256, "pattern index out of range");
        self.0[idx / 64] |= 1u64 << (idx % 64);
    }

    /// Return whether the bit for `idx` is set (must be `< 256`).
    #[must_use]
    pub fn get(&self, idx: usize) -> bool {
        debug_assert!(idx < 256, "pattern index out of range");
        ((self.0[idx / 64] >> (idx % 64)) & 1) != 0
    }

    /// Expose the fixed-width representation.
    #[must_use]
    pub const fn words(&self) -> [u64; 4] {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_key_covers_256_symbols() {
        let mut key = PatternKey::empty();
        for idx in [0, 1, 63, 64, 127, 128, 191, 192, 255] {
            key.set(idx);
        }
        for idx in 0..256 {
            let expected = matches!(idx, 0 | 1 | 63 | 64 | 127 | 128 | 191 | 192 | 255);
            assert_eq!(key.get(idx), expected, "idx {idx}");
        }
        assert_ne!(key.words(), [0; 4]);
    }
}
