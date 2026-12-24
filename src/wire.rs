//! Frozen wire finite-field representations.
//!
//! Wire compatibility depends on both field definitions staying fixed:
//!
//! - [`Gf256`] is `GF(2^8)` under the AES/Rijndael polynomial `0x11B` with
//!   generator `0x03`.
//! - [`Gf65536`] is `GF((2^8)^2)` as the quadratic tower `t^2 + t + 0x20 = 0`
//!   over [`Gf256`], generator `0x0108`, encoded little-endian `[a, b]` for
//!   `a + b * t`.

use fgf::FiniteField;
use fgf::binary::{AES, Polynomial, Rijndael16};
use fgf::extension::Extension;

/// Wire GF(256) field (`x^8 + x^4 + x^3 + x + 1`, generator `0x03`).
pub type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

/// Wire GF(65536) quadratic tower field (`t^2 + t + 0x20 = 0` over [`Gf256`],
/// generator `0x0108`, little-endian `[a, b]`).
pub type Gf65536 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
