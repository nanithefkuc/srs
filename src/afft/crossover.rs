//! Recovery-path selection model for additive-FFT erasure decoding.
//!
//! Selects between the targeted dense solve (scaling with erasure count `r`)
//! and the domain-wide Forney locator path (scaling with `N log2 N`). See
//! `BENCHMARKS.md` for native calibration records.

use super::Field;

const LOCATOR_BUTTERFLY_WEIGHT: u128 = 27;
const SCALE: u128 = 8;
const LOCATOR_ROW_OVERHEAD: u128 = 32;
const DENSE_ROW_OVERHEAD: u128 = 512;

/// Which reconstruction path an additive-FFT decode should take.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RecoveryPath {
    /// Dense `r x r` solve against the received repair rows.
    Targeted,
    /// Forney-style recovery over the whole evaluation domain.
    Locator,
}

const fn dense_element_weight<F: Field>() -> (u128, u128) {
    match F::BYTES {
        1 => (1, 1),
        _ => (5, 2),
    }
}

/// Largest erasure count that should take the targeted dense solve for this
/// geometry.
#[must_use]
pub(crate) fn targeted_max_missing<F: Field>(
    k: usize,
    transform_size: usize,
    symbol_len: usize,
) -> usize {
    debug_assert!(k > 0 && transform_size.is_power_of_two());
    let elements = (symbol_len / F::BYTES) as u128;
    let butterflies = transform_size as u128 * transform_size.trailing_zeros() as u128;
    let (weight_numerator, weight_denominator) = dense_element_weight::<F>();

    let locator = LOCATOR_BUTTERFLY_WEIGHT * butterflies * (elements + LOCATOR_ROW_OVERHEAD);
    let dense_row = SCALE * (elements + DENSE_ROW_OVERHEAD) * weight_numerator / weight_denominator;
    let quotient = locator / dense_row.max(1);

    let k128 = k as u128;
    let root = (k128 * k128 + 4 * quotient).isqrt();
    let estimate = (root.saturating_sub(k128) / 2) as usize;
    estimate.clamp(1, k)
}

/// Pick the recovery path for `missing` erasures at this geometry.
#[must_use]
pub(crate) fn recovery_path<F: Field>(
    k: usize,
    transform_size: usize,
    symbol_len: usize,
    missing: usize,
) -> RecoveryPath {
    if missing <= targeted_max_missing::<F>(k, transform_size, symbol_len) {
        RecoveryPath::Targeted
    } else {
        RecoveryPath::Locator
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{Gf256, Gf65536};

    #[test]
    fn threshold_stays_within_the_erasure_range() {
        for k in [1usize, 2, 5, 8, 100, 255, 1024, 65_534] {
            for m in [1usize, 2, 32, 512] {
                let n = k + m;
                if n > 1 << 16 {
                    continue;
                }
                let transform_size = n.next_power_of_two();
                for symbol_len in [2usize, 64, 1400, 1 << 20] {
                    let threshold = targeted_max_missing::<Gf65536>(k, transform_size, symbol_len);
                    assert!((1..=k).contains(&threshold));
                    if n <= 256 {
                        let threshold =
                            targeted_max_missing::<Gf256>(k, transform_size, symbol_len);
                        assert!((1..=k).contains(&threshold));
                    }
                }
            }
        }
    }

    #[test]
    fn extremes_and_monotonicity_hold() {
        assert_eq!(
            recovery_path::<Gf256>(64, 128, 1400, 1),
            RecoveryPath::Targeted
        );
        assert_eq!(
            recovery_path::<Gf65536>(1024, 2048, 1400, 1024),
            RecoveryPath::Locator
        );
        assert!(
            targeted_max_missing::<Gf256>(64, 128, 1400)
                > targeted_max_missing::<Gf256>(64, 128, 64)
        );
        assert!(
            targeted_max_missing::<Gf256>(160, 256, 1400)
                > targeted_max_missing::<Gf65536>(160, 256, 1400)
        );
        assert!(
            targeted_max_missing::<Gf256>(200, 256, 1400)
                < targeted_max_missing::<Gf256>(128, 256, 1400)
        );
    }
}
