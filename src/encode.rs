//! Concrete and type-erased encoders.
//!
//! Callers that select engines dynamically use [`batch_encoder`] or
//! [`incremental_encoder`] with a validated [`Profile`]. Callers that want
//! monomorphized dispatch construct the concrete encoder types directly.

use crate::afft::encoder::{EncodeScratch as InnerAfftEncodeScratch, SystematicEncoder};
use crate::batch::BatchCodec;
use crate::codec::{BatchEncoder, Coded, IncrementalEncoder};
use crate::error::{ConfigError, EncodeError};
use crate::matrices::cauchy::CauchyView;
use crate::matrices::good_cauchy::GoodCauchyView;
use crate::profile::{Engine, Profile};
use crate::streaming_encoder::StreamingEncoder as InnerGoodCauchyIncEncoder;
use crate::tower::encoder::StreamingEncoder as InnerTowerIncEncoder;
use crate::wire::{Gf256, Gf65536};

/// GF(256) Good Cauchy incremental encoder (`k + m <= 255`, any `symbol_len`).
pub struct GoodCauchyIncrementalEncoder(pub(crate) InnerGoodCauchyIncEncoder);

impl GoodCauchyIncrementalEncoder {
    /// Construct a GF(256) Good Cauchy incremental encoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        InnerGoodCauchyIncEncoder::new(k, m, symbol_len).map(Self)
    }
}

impl Coded for GoodCauchyIncrementalEncoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
}

impl IncrementalEncoder for GoodCauchyIncrementalEncoder {
    fn feed(&mut self, index: usize, data: &[u8]) -> Result<(), EncodeError> {
        self.0.feed(index, data)
    }
    fn repair(&self, index: usize) -> Result<&[u8], EncodeError> {
        self.0.repair(index)
    }
    fn fed_count(&self) -> usize {
        self.0.fed_count()
    }
    fn reset(&mut self) {
        self.0.reset();
    }
}

/// GF(65536) Tower Cauchy incremental encoder (`k + m <= 65535`, even
/// `symbol_len`).
pub struct TowerIncrementalEncoder(pub(crate) InnerTowerIncEncoder);

impl TowerIncrementalEncoder {
    /// Construct a GF(65536) Tower Cauchy incremental encoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        InnerTowerIncEncoder::new(k, m, symbol_len).map(Self)
    }
}

impl Coded for TowerIncrementalEncoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
}

impl IncrementalEncoder for TowerIncrementalEncoder {
    fn feed(&mut self, index: usize, data: &[u8]) -> Result<(), EncodeError> {
        self.0.feed(index, data)
    }
    fn repair(&self, index: usize) -> Result<&[u8], EncodeError> {
        self.0.repair(index)
    }
    fn fed_count(&self) -> usize {
        self.0.fed_count()
    }
    fn reset(&mut self) {
        self.0.reset();
    }
}

/// GF(256) Good Cauchy block-final encoder (`k + m <= 255`, any `symbol_len`).
#[derive(Clone, Debug)]
pub struct GoodCauchyBatchEncoder(pub(crate) BatchCodec<GoodCauchyView>);

impl GoodCauchyBatchEncoder {
    /// Construct a GF(256) Good Cauchy batch encoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        BatchCodec::new(k, m, symbol_len).map(Self)
    }
}

impl Coded for GoodCauchyBatchEncoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
}

impl BatchEncoder for GoodCauchyBatchEncoder {
    type Scratch = ();
    fn scratch(&self) {}
    fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError> {
        self.0.encode_into(data, repairs)
    }
    fn encode_into_with(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        _scratch: &mut Self::Scratch,
    ) -> Result<(), EncodeError> {
        self.0.encode_into(data, repairs)
    }
}

/// GF(256) Standard Cauchy block-final encoder (`k + m <= 256`, any
/// `symbol_len`).
#[derive(Clone, Debug)]
pub struct StandardCauchyBatchEncoder(pub(crate) BatchCodec<CauchyView>);

impl StandardCauchyBatchEncoder {
    /// Construct a GF(256) Standard Cauchy batch encoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        BatchCodec::new(k, m, symbol_len).map(Self)
    }
}

impl Coded for StandardCauchyBatchEncoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
}

impl BatchEncoder for StandardCauchyBatchEncoder {
    type Scratch = ();
    fn scratch(&self) {}
    fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError> {
        self.0.encode_into(data, repairs)
    }
    fn encode_into_with(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        _scratch: &mut Self::Scratch,
    ) -> Result<(), EncodeError> {
        self.0.encode_into(data, repairs)
    }
}

/// Reusable workspace for additive-FFT block-final encoders.
#[derive(Debug, Default)]
pub struct AfftEncodeScratch(pub(crate) InnerAfftEncodeScratch);

impl AfftEncodeScratch {
    /// Create empty scratch that is sized on first use.
    #[must_use]
    pub fn new() -> Self {
        Self(InnerAfftEncodeScratch::new())
    }
}

/// GF(256) block-final additive-FFT encoder (`k + m <= 256`, any `symbol_len`).
#[derive(Debug)]
pub struct Gf8AfftEncoder(pub(crate) SystematicEncoder<Gf256>);

impl Gf8AfftEncoder {
    /// Construct a GF(256) additive-FFT encoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        SystematicEncoder::new(k, m, symbol_len).map(Self)
    }

    /// Power-of-two plan size used for truncated systematic interpolation.
    #[must_use]
    pub const fn padded_k(&self) -> usize {
        self.0.padded_k()
    }

    /// Power-of-two full evaluation transform size.
    #[must_use]
    pub const fn transform_size(&self) -> usize {
        self.0.transform_size()
    }
}

impl Coded for Gf8AfftEncoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
}

impl BatchEncoder for Gf8AfftEncoder {
    type Scratch = AfftEncodeScratch;
    fn scratch(&self) -> Self::Scratch {
        AfftEncodeScratch(self.0.encode_scratch())
    }
    fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError> {
        self.0.encode_into(data, repairs)
    }
    fn encode_into_with(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), EncodeError> {
        self.0.encode_into_with(data, repairs, &mut scratch.0)
    }
}

/// GF(65536) block-final additive-FFT encoder (`k + m <= 65536`, even
/// `symbol_len`).
#[derive(Debug)]
pub struct Gf16AfftEncoder(pub(crate) SystematicEncoder<Gf65536>);

impl Gf16AfftEncoder {
    /// Construct a GF(65536) additive-FFT encoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        SystematicEncoder::new(k, m, symbol_len).map(Self)
    }

    /// Power-of-two plan size used for truncated systematic interpolation.
    #[must_use]
    pub const fn padded_k(&self) -> usize {
        self.0.padded_k()
    }

    /// Power-of-two full evaluation transform size.
    #[must_use]
    pub const fn transform_size(&self) -> usize {
        self.0.transform_size()
    }
}

impl Coded for Gf16AfftEncoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
}

impl BatchEncoder for Gf16AfftEncoder {
    type Scratch = AfftEncodeScratch;
    fn scratch(&self) -> Self::Scratch {
        AfftEncodeScratch(self.0.encode_scratch())
    }
    fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError> {
        self.0.encode_into(data, repairs)
    }
    fn encode_into_with(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), EncodeError> {
        self.0.encode_into_with(data, repairs, &mut scratch.0)
    }
}

/// An incremental (streaming) encoder for any engine that supports the mode.
pub enum AnyIncrementalEncoder {
    /// GF(256) Good Cauchy.
    GoodCauchy(GoodCauchyIncrementalEncoder),
    /// GF(65536) Tower.
    Tower(TowerIncrementalEncoder),
}

/// Build an incremental encoder for `profile`.
///
/// Errors with [`ConfigError::UnsupportedMode`] when the engine is block-final
/// (Standard Cauchy or additive FFT).
pub fn incremental_encoder(profile: &Profile) -> Result<AnyIncrementalEncoder, ConfigError> {
    let (k, m, s) = (profile.k(), profile.m(), profile.symbol_len());
    match profile.engine() {
        Engine::GoodCauchy => Ok(AnyIncrementalEncoder::GoodCauchy(
            GoodCauchyIncrementalEncoder::new(k, m, s)?,
        )),
        Engine::Tower => Ok(AnyIncrementalEncoder::Tower(TowerIncrementalEncoder::new(
            k, m, s,
        )?)),
        engine => Err(ConfigError::UnsupportedMode { engine }),
    }
}

impl Coded for AnyIncrementalEncoder {
    fn k(&self) -> usize {
        match self {
            AnyIncrementalEncoder::GoodCauchy(e) => e.k(),
            AnyIncrementalEncoder::Tower(e) => e.k(),
        }
    }
    fn m(&self) -> usize {
        match self {
            AnyIncrementalEncoder::GoodCauchy(e) => e.m(),
            AnyIncrementalEncoder::Tower(e) => e.m(),
        }
    }
    fn symbol_len(&self) -> usize {
        match self {
            AnyIncrementalEncoder::GoodCauchy(e) => e.symbol_len(),
            AnyIncrementalEncoder::Tower(e) => e.symbol_len(),
        }
    }
}

impl IncrementalEncoder for AnyIncrementalEncoder {
    fn feed(&mut self, index: usize, data: &[u8]) -> Result<(), EncodeError> {
        match self {
            AnyIncrementalEncoder::GoodCauchy(e) => e.feed(index, data),
            AnyIncrementalEncoder::Tower(e) => e.feed(index, data),
        }
    }
    fn repair(&self, index: usize) -> Result<&[u8], EncodeError> {
        match self {
            AnyIncrementalEncoder::GoodCauchy(e) => e.repair(index),
            AnyIncrementalEncoder::Tower(e) => e.repair(index),
        }
    }
    fn fed_count(&self) -> usize {
        match self {
            AnyIncrementalEncoder::GoodCauchy(e) => e.fed_count(),
            AnyIncrementalEncoder::Tower(e) => e.fed_count(),
        }
    }
    fn reset(&mut self) {
        match self {
            AnyIncrementalEncoder::GoodCauchy(e) => e.reset(),
            AnyIncrementalEncoder::Tower(e) => e.reset(),
        }
    }
}

/// A block-final encoder for any engine that supports the mode.
pub enum AnyBatchEncoder {
    /// GF(256) Standard Cauchy.
    StandardCauchy(StandardCauchyBatchEncoder),
    /// GF(256) Good Cauchy.
    GoodCauchy(GoodCauchyBatchEncoder),
    /// GF(256) additive FFT.
    Gf8Afft(Gf8AfftEncoder),
    /// GF(65536) additive FFT.
    Gf16Afft(Gf16AfftEncoder),
}

/// Reusable encode scratch for [`AnyBatchEncoder`].
pub enum AnyEncodeScratch {
    /// GF(256) Cauchy batch needs no workspace.
    Unit,
    /// GF(256) additive-FFT transform workspace.
    Gf8Afft(AfftEncodeScratch),
    /// GF(65536) additive-FFT transform workspace.
    Gf16Afft(AfftEncodeScratch),
}

/// Build a batch encoder for `profile`.
///
/// Errors with [`ConfigError::UnsupportedMode`] when the engine is
/// incremental-only ([`Engine::Tower`]).
pub fn batch_encoder(profile: &Profile) -> Result<AnyBatchEncoder, ConfigError> {
    let (k, m, s) = (profile.k(), profile.m(), profile.symbol_len());
    match profile.engine() {
        Engine::StandardCauchy => Ok(AnyBatchEncoder::StandardCauchy(
            StandardCauchyBatchEncoder::new(k, m, s)?,
        )),
        Engine::GoodCauchy => Ok(AnyBatchEncoder::GoodCauchy(GoodCauchyBatchEncoder::new(
            k, m, s,
        )?)),
        Engine::Gf8Afft => Ok(AnyBatchEncoder::Gf8Afft(Gf8AfftEncoder::new(k, m, s)?)),
        Engine::Gf16Afft => Ok(AnyBatchEncoder::Gf16Afft(Gf16AfftEncoder::new(k, m, s)?)),
        engine => Err(ConfigError::UnsupportedMode { engine }),
    }
}

impl Coded for AnyBatchEncoder {
    fn k(&self) -> usize {
        match self {
            AnyBatchEncoder::StandardCauchy(e) => e.k(),
            AnyBatchEncoder::GoodCauchy(e) => e.k(),
            AnyBatchEncoder::Gf8Afft(e) => e.k(),
            AnyBatchEncoder::Gf16Afft(e) => e.k(),
        }
    }
    fn m(&self) -> usize {
        match self {
            AnyBatchEncoder::StandardCauchy(e) => e.m(),
            AnyBatchEncoder::GoodCauchy(e) => e.m(),
            AnyBatchEncoder::Gf8Afft(e) => e.m(),
            AnyBatchEncoder::Gf16Afft(e) => e.m(),
        }
    }
    fn symbol_len(&self) -> usize {
        match self {
            AnyBatchEncoder::StandardCauchy(e) => e.symbol_len(),
            AnyBatchEncoder::GoodCauchy(e) => e.symbol_len(),
            AnyBatchEncoder::Gf8Afft(e) => e.symbol_len(),
            AnyBatchEncoder::Gf16Afft(e) => e.symbol_len(),
        }
    }
}

impl BatchEncoder for AnyBatchEncoder {
    type Scratch = AnyEncodeScratch;

    fn scratch(&self) -> Self::Scratch {
        match self {
            AnyBatchEncoder::StandardCauchy(_) | AnyBatchEncoder::GoodCauchy(_) => {
                AnyEncodeScratch::Unit
            }
            AnyBatchEncoder::Gf8Afft(e) => AnyEncodeScratch::Gf8Afft(e.scratch()),
            AnyBatchEncoder::Gf16Afft(e) => AnyEncodeScratch::Gf16Afft(e.scratch()),
        }
    }

    fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError> {
        match self {
            AnyBatchEncoder::StandardCauchy(e) => e.encode_into(data, repairs),
            AnyBatchEncoder::GoodCauchy(e) => e.encode_into(data, repairs),
            AnyBatchEncoder::Gf8Afft(e) => e.encode_into(data, repairs),
            AnyBatchEncoder::Gf16Afft(e) => e.encode_into(data, repairs),
        }
    }

    fn encode_into_with(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), EncodeError> {
        match (self, scratch) {
            (AnyBatchEncoder::StandardCauchy(e), AnyEncodeScratch::Unit) => {
                e.encode_into_with(data, repairs, &mut ())
            }
            (AnyBatchEncoder::GoodCauchy(e), AnyEncodeScratch::Unit) => {
                e.encode_into_with(data, repairs, &mut ())
            }
            (AnyBatchEncoder::Gf8Afft(e), AnyEncodeScratch::Gf8Afft(s)) => {
                e.encode_into_with(data, repairs, s)
            }
            (AnyBatchEncoder::Gf16Afft(e), AnyEncodeScratch::Gf16Afft(s)) => {
                e.encode_into_with(data, repairs, s)
            }
            _ => Err(EncodeError::ScratchMismatch),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_modes_and_scratch_mismatch() {
        let afft = Profile::resolve(Engine::Gf16Afft, 8, 4, 64).unwrap();
        assert!(matches!(
            incremental_encoder(&afft),
            Err(ConfigError::UnsupportedMode {
                engine: Engine::Gf16Afft
            })
        ));
        let gf8_afft = Profile::resolve(Engine::Gf8Afft, 8, 4, 64).unwrap();
        assert!(matches!(
            incremental_encoder(&gf8_afft),
            Err(ConfigError::UnsupportedMode {
                engine: Engine::Gf8Afft
            })
        ));
        let tower = Profile::resolve(Engine::Tower, 32, 4, 64).unwrap();
        assert!(matches!(
            batch_encoder(&tower),
            Err(ConfigError::UnsupportedMode {
                engine: Engine::Tower
            })
        ));
        let std_enc =
            batch_encoder(&Profile::resolve(Engine::StandardCauchy, 4, 2, 8).unwrap()).unwrap();
        let mut wrong = AnyEncodeScratch::Gf8Afft(AfftEncodeScratch::new());
        assert_eq!(
            std_enc.encode_into_with(&[0; 32], &mut [0; 16], &mut wrong),
            Err(EncodeError::ScratchMismatch)
        );
        let e8 = Gf8AfftEncoder::new(5, 3, 7).unwrap();
        assert_eq!((e8.padded_k(), e8.transform_size()), (8, 8));
        let e16 = Gf16AfftEncoder::new(5, 3, 6).unwrap();
        assert_eq!((e16.padded_k(), e16.transform_size()), (8, 8));
    }
}
