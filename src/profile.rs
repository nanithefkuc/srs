//! Coding field, engine, and geometry profile selection.
//!
//! Peers must agree on the [`Engine`]: their coding matrices are unrelated, so
//! a codeword is only meaningful to the engine that produced it.
//! [`Profile::recommended`] derives a deterministic choice from `(field, k, m)`.

use crate::error::ConfigError;

/// Finite field underlying a codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    /// GF(2^8), the AES field ([`crate::wire::Gf256`]). Capacity `k + m <= 256`.
    Gf256,
    /// GF(2^16) as a quadratic extension of GF(256) ([`crate::wire::Gf65536`]).
    /// Capacity up to 65535/65536.
    Gf65536,
}

/// Concrete coding engine. Each fixes a field and a construction; a sender and
/// receiver must agree on the engine.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Engine {
    /// GF(256) Standard Cauchy (`k + m <= 256`).
    StandardCauchy,
    /// GF(256) Good Cauchy (`k + m <= 255`), incremental streaming encode.
    GoodCauchy,
    /// GF(65536) incremental Tower Cauchy (`k + m <= 65535`).
    Tower,
    /// GF(256) block-final additive FFT (`k + m <= 256`).
    Gf8Afft,
    /// GF(65536) block-final additive FFT (`k + m <= 65536`).
    Gf16Afft,
}

impl Engine {
    /// The field this engine codes over.
    #[must_use]
    pub const fn field(self) -> Field {
        match self {
            Engine::StandardCauchy | Engine::GoodCauchy | Engine::Gf8Afft => Field::Gf256,
            Engine::Tower | Engine::Gf16Afft => Field::Gf65536,
        }
    }
}

/// Maximum `k + m` for an engine.
///
/// Fixed by the codeword geometry each engine can address: Good Cauchy and
/// Tower exclude zero to keep geometric-progression powers distinct, and the
/// additive-FFT engines are bounded by their field's evaluation domain.
pub(crate) const fn engine_capacity(engine: Engine) -> usize {
    match engine {
        Engine::StandardCauchy => 256,
        Engine::GoodCauchy => 255,
        Engine::Tower => 65_535,
        Engine::Gf8Afft => 256,
        Engine::Gf16Afft => 65_536,
    }
}

/// A fully resolved codec geometry: which engine, and the block shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    engine: Engine,
    k: usize,
    m: usize,
    symbol_len: usize,
}

impl Profile {
    /// Assemble a profile from validated parts.
    pub(crate) const fn from_parts(engine: Engine, k: usize, m: usize, symbol_len: usize) -> Self {
        Self {
            engine,
            k,
            m,
            symbol_len,
        }
    }

    /// Validate an `(engine, k, m, symbol_len)` request into a [`Profile`].
    ///
    /// Applies the same dimension, capacity, overflow, and symbol-length rules
    /// enforced by concrete constructors, so a successful `resolve` guarantees
    /// matching [`crate::decode::decoder`] / encoder constructors accept it.
    pub fn resolve(
        engine: Engine,
        k: usize,
        m: usize,
        symbol_len: usize,
    ) -> Result<Self, ConfigError> {
        if k == 0 || m == 0 {
            return Err(ConfigError::ZeroDimension);
        }
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        if engine.field() == Field::Gf65536 && !symbol_len.is_multiple_of(2) {
            return Err(ConfigError::OddSymbolLen);
        }
        let cap = engine_capacity(engine);
        let n = k
            .checked_add(m)
            .ok_or(ConfigError::TooManySymbols { cap })?;
        if n > cap {
            return Err(ConfigError::TooManySymbols { cap });
        }
        Ok(Self::from_parts(engine, k, m, symbol_len))
    }

    /// Pick a geometry-appropriate engine for `field` and resolve it.
    ///
    /// GF(256): Good Cauchy when `k + m <= 255` (enables streaming), else
    /// Standard Cauchy. GF(65536): [`recommended_gf16_engine`].
    pub fn recommended(
        field: Field,
        k: usize,
        m: usize,
        symbol_len: usize,
    ) -> Result<Self, ConfigError> {
        let engine = match field {
            Field::Gf256 => match recommended_gf8_engine(k, m) {
                Gf8Engine::GoodCauchy => Engine::GoodCauchy,
                Gf8Engine::StandardCauchy => Engine::StandardCauchy,
                Gf8Engine::Afft => Engine::Gf8Afft,
            },
            Field::Gf65536 => match recommended_gf16_engine(k, m) {
                Gf16Engine::Tower => Engine::Tower,
                Gf16Engine::Afft => Engine::Gf16Afft,
            },
        };
        Self::resolve(engine, k, m, symbol_len)
    }

    /// The engine.
    #[must_use]
    pub const fn engine(&self) -> Engine {
        self.engine
    }

    /// The field.
    #[must_use]
    pub const fn field(&self) -> Field {
        self.engine.field()
    }

    /// Number of data symbols.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Number of repair symbols.
    #[must_use]
    pub const fn m(&self) -> usize {
        self.m
    }

    /// Codeword length `n = k + m`.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.k + self.m
    }

    /// Per-symbol byte length.
    #[must_use]
    pub const fn symbol_len(&self) -> usize {
        self.symbol_len
    }
}

/// GF(65536) coding engine selector.
///
/// The two GF(65536) profiles have incompatible parity: the incremental Tower
/// profile and the block-final additive-FFT profile. A sender and receiver must
/// agree on the engine. [`recommended_gf16_engine`] gives a geometry-based
/// default both peers compute independently from `(k, m)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gf16Engine {
    /// Incremental Tower Cauchy: cheap per-source repair updates and reduced
    /// `r x r` reconstruction. Best for small blocks and low erasure counts.
    Tower,
    /// Block-final additive FFT: `O(n log n)` transform cost that scales to
    /// large blocks and high erasure counts.
    Afft,
}

/// Recommend a GF(65536) engine for a `(k, m)` block geometry.
///
/// Returns [`Gf16Engine::Afft`] for large blocks (`k + m > 256`) or
/// high-redundancy codes (`3 * m >= k`), where the decode-time erasure count
/// can be high enough that reduced Tower Cauchy reconstruction becomes
/// expensive; otherwise [`Gf16Engine::Tower`].
///
/// The recommendation depends only on block geometry — not the actual erasure
/// count, which is unknown at encode time — so both peers derive the same
/// engine from `(k, m)`. Callers that know their loss profile may override it
/// by selecting an engine directly.
#[must_use]
pub fn recommended_gf16_engine(k: usize, m: usize) -> Gf16Engine {
    let large_block = k.saturating_add(m) > 256;
    let high_redundancy = m.saturating_mul(3) >= k;
    if large_block || high_redundancy {
        Gf16Engine::Afft
    } else {
        Gf16Engine::Tower
    }
}

/// GF(256) coding engine selector.
///
/// The three GF(256) profiles have incompatible parity: [`Gf8Engine::GoodCauchy`],
/// [`Gf8Engine::StandardCauchy`], and the block-final [`Gf8Engine::Afft`]. A
/// sender and receiver must agree on the engine. [`recommended_gf8_engine`]
/// gives a geometry-based default both peers compute independently from
/// `(k, m)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gf8Engine {
    /// Good Cauchy: `k + m <= 255`, and the only GF(256) engine with an
    /// incremental encoder.
    GoodCauchy,
    /// Standard Cauchy: the full `k + m <= 256`, block-final.
    StandardCauchy,
    /// Block-final additive FFT: `O(n log n)` transform cost instead of
    /// Cauchy's `O(r * k)` reconstruction.
    Afft,
}

/// Recommend a GF(256) engine for a `(k, m)` block geometry.
///
/// Returns [`Gf8Engine::StandardCauchy`] when the geometry needs the 256th
/// codeword position that Good Cauchy cannot address, and
/// [`Gf8Engine::GoodCauchy`] otherwise — which also keeps incremental encoding
/// available.
///
/// **[`Gf8Engine::Afft`] is never auto-recommended, deliberately.** Cauchy's
/// reduced reconstruction scales with the erasure count `r`, while the
/// additive FFT pays a transform-sized floor at low erasure counts. Because
/// `r` is unknown at encode time and both peers must derive the same engine
/// from `(k, m)` alone, the default favors the common low-erasure receive path.
/// Select [`Engine::Gf8Afft`] explicitly when the workload is encode-bound or
/// routinely consumes most of the redundancy budget. See `BENCHMARKS.md` for
/// native measurements.
#[must_use]
pub fn recommended_gf8_engine(k: usize, m: usize) -> Gf8Engine {
    if k.saturating_add(m) > 255 {
        Gf8Engine::StandardCauchy
    } else {
        Gf8Engine::GoodCauchy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommended_gf16_boundaries() {
        assert_eq!(recommended_gf16_engine(32, 8), Gf16Engine::Tower);
        assert_eq!(recommended_gf16_engine(200, 40), Gf16Engine::Tower);
        assert_eq!(recommended_gf16_engine(4, 1), Gf16Engine::Tower);
        assert_eq!(recommended_gf16_engine(255, 1), Gf16Engine::Tower);
        assert_eq!(recommended_gf16_engine(255, 2), Gf16Engine::Afft);
        assert_eq!(recommended_gf16_engine(256, 1), Gf16Engine::Afft);
        assert_eq!(recommended_gf16_engine(1024, 8), Gf16Engine::Afft);
        assert_eq!(recommended_gf16_engine(9, 3), Gf16Engine::Afft);
        assert_eq!(recommended_gf16_engine(10, 4), Gf16Engine::Afft);
        assert_eq!(recommended_gf16_engine(6, 2), Gf16Engine::Afft);
        // Exact 3 * m >= k boundary (not m >= k / 3).
        assert_eq!(recommended_gf16_engine(12, 4), Gf16Engine::Afft);
        assert_eq!(recommended_gf16_engine(13, 4), Gf16Engine::Tower);
        assert_eq!(recommended_gf16_engine(11, 3), Gf16Engine::Tower);
        assert_eq!(recommended_gf16_engine(250, 6), Gf16Engine::Tower);
        assert_eq!(recommended_gf16_engine(64, 32), Gf16Engine::Afft);
    }

    #[test]
    fn recommended_gf8_boundaries() {
        assert_eq!(recommended_gf8_engine(255, 0), Gf8Engine::GoodCauchy);
        assert_eq!(recommended_gf8_engine(250, 5), Gf8Engine::GoodCauchy);
        assert_eq!(recommended_gf8_engine(250, 6), Gf8Engine::StandardCauchy);
        assert_eq!(recommended_gf8_engine(255, 1), Gf8Engine::StandardCauchy);
        assert_eq!(recommended_gf8_engine(64, 32), Gf8Engine::GoodCauchy);
        assert_eq!(recommended_gf8_engine(12, 4), Gf8Engine::GoodCauchy);
        assert_eq!(recommended_gf8_engine(13, 4), Gf8Engine::GoodCauchy);
    }

    #[test]
    fn resolve_validates_geometry_and_overflow() {
        assert_eq!(
            Profile::resolve(Engine::GoodCauchy, 0, 4, 64),
            Err(ConfigError::ZeroDimension)
        );
        assert_eq!(
            Profile::resolve(Engine::Tower, 4, 2, 0),
            Err(ConfigError::ZeroSymbolLen)
        );
        assert_eq!(
            Profile::resolve(Engine::Gf16Afft, 4, 2, 3),
            Err(ConfigError::OddSymbolLen)
        );
        assert!(Profile::resolve(Engine::Gf8Afft, 4, 2, 3).is_ok());
        assert_eq!(
            Profile::resolve(Engine::Gf8Afft, 200, 57, 64),
            Err(ConfigError::TooManySymbols { cap: 256 })
        );
        assert_eq!(
            Profile::resolve(Engine::GoodCauchy, 200, 100, 64),
            Err(ConfigError::TooManySymbols { cap: 255 })
        );
        assert_eq!(
            Profile::resolve(Engine::StandardCauchy, usize::MAX, 1, 64),
            Err(ConfigError::TooManySymbols { cap: 256 })
        );
        assert_eq!(
            Profile::resolve(Engine::Gf16Afft, usize::MAX, 1, 2),
            Err(ConfigError::TooManySymbols { cap: 65_536 })
        );
        let p = Profile::resolve(Engine::Gf8Afft, 255, 1, 7).unwrap();
        assert_eq!(p.field(), Field::Gf256);
        assert_eq!(p.k(), 255);
        assert_eq!(p.m(), 1);
        assert_eq!(p.n(), 256);
        assert_eq!(p.symbol_len(), 7);
    }

    #[test]
    fn profile_recommended_boundary_matrix() {
        assert_eq!(
            Profile::recommended(Field::Gf256, 255, 1, 8)
                .unwrap()
                .engine(),
            Engine::StandardCauchy
        );
        assert_eq!(
            Profile::recommended(Field::Gf65536, 255, 1, 8)
                .unwrap()
                .engine(),
            Engine::Tower
        );
        assert_eq!(
            Profile::recommended(Field::Gf256, 255, 2, 8),
            Err(ConfigError::TooManySymbols { cap: 256 })
        );
        assert_eq!(
            Profile::recommended(Field::Gf65536, 255, 2, 8)
                .unwrap()
                .engine(),
            Engine::Gf16Afft
        );
        assert_eq!(
            Profile::recommended(Field::Gf256, 12, 4, 8)
                .unwrap()
                .engine(),
            Engine::GoodCauchy
        );
        assert_eq!(
            Profile::recommended(Field::Gf65536, 12, 4, 8)
                .unwrap()
                .engine(),
            Engine::Gf16Afft
        );
        assert_eq!(
            Profile::recommended(Field::Gf256, 13, 4, 8)
                .unwrap()
                .engine(),
            Engine::GoodCauchy
        );
        assert_eq!(
            Profile::recommended(Field::Gf65536, 13, 4, 8)
                .unwrap()
                .engine(),
            Engine::Tower
        );
        assert_eq!(
            Profile::recommended(Field::Gf256, 250, 6, 8)
                .unwrap()
                .engine(),
            Engine::StandardCauchy
        );
        assert_eq!(
            Profile::recommended(Field::Gf65536, 250, 6, 8)
                .unwrap()
                .engine(),
            Engine::Tower
        );
        assert_eq!(
            Profile::recommended(Field::Gf256, 64, 32, 8)
                .unwrap()
                .engine(),
            Engine::GoodCauchy
        );
        assert_eq!(
            Profile::recommended(Field::Gf65536, 64, 32, 8)
                .unwrap()
                .engine(),
            Engine::Gf16Afft
        );
    }
}
