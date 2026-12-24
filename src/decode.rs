//! Concrete and type-erased streaming and batch decoders.
//!
//! Callers that select engines dynamically use [`decoder`] or [`batch_decoder`]
//! with a validated [`Profile`]. Callers that want monomorphized dispatch
//! construct the concrete decoder types directly.

use alloc::vec::Vec;

use crate::afft::batch::{
    BatchDecodeScratch as InnerAfftBatchDecodeScratch, BatchDecoder as InnerAfftBatchDecoder,
    DecodePlan as InnerAfftDecodePlan,
};
use crate::afft::decoder::{
    DecodeScratch as InnerAfftDecodeScratch, LazyDecoderState as InnerAfftDecoder,
};
use crate::batch::{
    BatchCodec, DecodePlan as InnerCauchyDecodePlan, DecodeScratch as InnerCauchyDecodeScratch,
};
use crate::codec::{BatchDecoder, Coded, Decoder};
use crate::error::{ConfigError, DecodeError};
use crate::matrices::cauchy::CauchyView;
use crate::matrices::good_cauchy::GoodCauchyView;
use crate::profile::{Engine, Profile};
use crate::streaming_decoder::LazyDecoderState as InnerCauchyDecoder;
use crate::tower::decoder::{
    DecodeScratch as InnerTowerDecodeScratch, LazyDecoderState as InnerTowerDecoder,
};
use crate::transport::{PushOutcome, SymbolSink};
use crate::wire::{Gf256, Gf65536};

pub use crate::afft::crossover::RecoveryPath;
pub use crate::streaming_decoder::cache::RecipeCache;
pub use crate::streaming_decoder::pattern::PatternKey;

/// Reusable workspace for GF(256) Cauchy batch decoders.
#[derive(Debug)]
pub struct CauchyDecodeScratch(pub(crate) InnerCauchyDecodeScratch);

/// Prepared GF(256) Cauchy decode plan for one erasure pattern.
#[derive(Clone, Debug)]
pub struct CauchyDecodePlan(pub(crate) InnerCauchyDecodePlan);

impl CauchyDecodePlan {
    /// Data-symbol count of the geometry this plan was built for.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.0.k()
    }
    /// Repair-symbol count of the geometry this plan was built for.
    #[must_use]
    pub const fn m(&self) -> usize {
        self.0.m()
    }
    /// Per-symbol byte length.
    #[must_use]
    pub const fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
    /// Number of erased data symbols reconstructed by this plan.
    #[must_use]
    pub fn erasure_count(&self) -> usize {
        self.0.erasure_count()
    }
    /// Ascending data indices reconstructed by this plan.
    #[must_use]
    pub fn missing_indices(&self) -> &[usize] {
        self.0.missing_indices()
    }
    /// Reconstruct only the missing data symbols into `missing_out`.
    pub fn reconstruct_missing_into(
        &self,
        symbols: &[(usize, &[u8])],
        missing_out: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.0.reconstruct_missing_into(symbols, missing_out)
    }
    /// Decode all `k` systematic symbols into `out`.
    pub fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.0.decode_into(symbols, out)
    }
}

/// GF(256) Good Cauchy payload-lazy streaming decoder.
pub struct GoodCauchyDecoder(pub(crate) InnerCauchyDecoder<GoodCauchyView>);

impl GoodCauchyDecoder {
    /// Construct a GF(256) Good Cauchy streaming decoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        InnerCauchyDecoder::new(k, m, symbol_len).map(Self)
    }
    /// Current 256-bit receipt pattern.
    #[must_use]
    pub const fn pattern_key(&self) -> PatternKey {
        self.0.pattern_key()
    }
}

impl Coded for GoodCauchyDecoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
    fn n(&self) -> usize {
        self.0.n()
    }
}

impl SymbolSink for GoodCauchyDecoder {
    fn push(&mut self, idx: usize, payload: &[u8]) -> Result<PushOutcome, DecodeError> {
        self.0.push(idx, payload)
    }
    fn is_complete(&self) -> bool {
        self.0.is_complete()
    }
    fn finalize(self) -> Result<Vec<u8>, DecodeError> {
        self.0.finalize()
    }
}

impl Decoder for GoodCauchyDecoder {
    type Scratch = RecipeCache;
    fn scratch(&self) -> Self::Scratch {
        Decoder::scratch(&self.0)
    }
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn received(&self) -> usize {
        self.0.received()
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    fn finalize_into(&mut self, out: &mut [u8]) -> Result<(), DecodeError> {
        self.0.finalize_into(out)
    }
    fn finalize_into_with(
        &mut self,
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        self.0.finalize_into_with(out, scratch)
    }
}

/// GF(256) Standard Cauchy payload-lazy streaming decoder.
pub struct StandardCauchyDecoder(pub(crate) InnerCauchyDecoder<CauchyView>);

impl StandardCauchyDecoder {
    /// Construct a GF(256) Standard Cauchy streaming decoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        InnerCauchyDecoder::new(k, m, symbol_len).map(Self)
    }
    /// Current 256-bit receipt pattern.
    #[must_use]
    pub const fn pattern_key(&self) -> PatternKey {
        self.0.pattern_key()
    }
}

impl Coded for StandardCauchyDecoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
    fn n(&self) -> usize {
        self.0.n()
    }
}

impl SymbolSink for StandardCauchyDecoder {
    fn push(&mut self, idx: usize, payload: &[u8]) -> Result<PushOutcome, DecodeError> {
        self.0.push(idx, payload)
    }
    fn is_complete(&self) -> bool {
        self.0.is_complete()
    }
    fn finalize(self) -> Result<Vec<u8>, DecodeError> {
        self.0.finalize()
    }
}

impl Decoder for StandardCauchyDecoder {
    type Scratch = RecipeCache;
    fn scratch(&self) -> Self::Scratch {
        Decoder::scratch(&self.0)
    }
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn received(&self) -> usize {
        self.0.received()
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    fn finalize_into(&mut self, out: &mut [u8]) -> Result<(), DecodeError> {
        self.0.finalize_into(out)
    }
    fn finalize_into_with(
        &mut self,
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        self.0.finalize_into_with(out, scratch)
    }
}

/// GF(256) Good Cauchy block-final decoder (`k + m <= 255`).
#[derive(Clone, Debug)]
pub struct GoodCauchyBatchDecoder(pub(crate) BatchCodec<GoodCauchyView>);

impl GoodCauchyBatchDecoder {
    /// Construct a GF(256) Good Cauchy batch decoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        BatchCodec::new(k, m, symbol_len).map(Self)
    }
    /// Reconstruct only the missing data symbols using temporary scratch.
    pub fn reconstruct_missing_into(
        &self,
        symbols: &[(usize, &[u8])],
        missing_out: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.0.reconstruct_missing_into(symbols, missing_out)
    }
    /// Reconstruct only the missing data symbols using caller-owned scratch.
    pub fn reconstruct_missing_into_with(
        &self,
        symbols: &[(usize, &[u8])],
        missing_out: &mut [u8],
        scratch: &mut CauchyDecodeScratch,
    ) -> Result<(), DecodeError> {
        self.0
            .reconstruct_missing_into_with(symbols, missing_out, &mut scratch.0)
    }
    /// Prepare a reusable decode plan for one receipt pattern.
    pub fn prepare_decode(&self, indices: &[usize]) -> Result<CauchyDecodePlan, DecodeError> {
        self.0.prepare_decode(indices).map(CauchyDecodePlan)
    }
}

impl Coded for GoodCauchyBatchDecoder {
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

impl BatchDecoder for GoodCauchyBatchDecoder {
    type Scratch = CauchyDecodeScratch;
    fn scratch(&self) -> Self::Scratch {
        CauchyDecodeScratch(self.0.decode_scratch())
    }
    fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.0.decode_into(symbols, out)
    }
    fn decode_into_with(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        self.0.decode_into_with(symbols, out, &mut scratch.0)
    }
}

/// GF(256) Standard Cauchy block-final decoder (`k + m <= 256`).
#[derive(Clone, Debug)]
pub struct StandardCauchyBatchDecoder(pub(crate) BatchCodec<CauchyView>);

impl StandardCauchyBatchDecoder {
    /// Construct a GF(256) Standard Cauchy batch decoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        BatchCodec::new(k, m, symbol_len).map(Self)
    }
    /// Reconstruct only the missing data symbols using temporary scratch.
    pub fn reconstruct_missing_into(
        &self,
        symbols: &[(usize, &[u8])],
        missing_out: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.0.reconstruct_missing_into(symbols, missing_out)
    }
    /// Reconstruct only the missing data symbols using caller-owned scratch.
    pub fn reconstruct_missing_into_with(
        &self,
        symbols: &[(usize, &[u8])],
        missing_out: &mut [u8],
        scratch: &mut CauchyDecodeScratch,
    ) -> Result<(), DecodeError> {
        self.0
            .reconstruct_missing_into_with(symbols, missing_out, &mut scratch.0)
    }
    /// Prepare a reusable decode plan for one receipt pattern.
    pub fn prepare_decode(&self, indices: &[usize]) -> Result<CauchyDecodePlan, DecodeError> {
        self.0.prepare_decode(indices).map(CauchyDecodePlan)
    }
}

impl Coded for StandardCauchyBatchDecoder {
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

impl BatchDecoder for StandardCauchyBatchDecoder {
    type Scratch = CauchyDecodeScratch;
    fn scratch(&self) -> Self::Scratch {
        CauchyDecodeScratch(self.0.decode_scratch())
    }
    fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.0.decode_into(symbols, out)
    }
    fn decode_into_with(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        self.0.decode_into_with(symbols, out, &mut scratch.0)
    }
}

/// Reusable workspace for GF(65536) Tower Cauchy decoding.
#[derive(Debug)]
pub struct TowerDecodeScratch(pub(crate) InnerTowerDecodeScratch);

/// GF(65536) Tower Cauchy payload-lazy streaming decoder.
pub struct TowerDecoder(pub(crate) InnerTowerDecoder);

impl TowerDecoder {
    /// Construct a GF(65536) Tower Cauchy decoder.
    pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        InnerTowerDecoder::new(k, m, symbol_len).map(Self)
    }
    /// Whether codeword position `index` has been received.
    #[must_use]
    pub fn has_symbol(&self, index: usize) -> bool {
        self.0.has_symbol(index)
    }
}

impl Coded for TowerDecoder {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn m(&self) -> usize {
        self.0.m()
    }
    fn symbol_len(&self) -> usize {
        self.0.symbol_len()
    }
    fn n(&self) -> usize {
        self.0.n()
    }
}

impl SymbolSink for TowerDecoder {
    fn push(&mut self, idx: usize, payload: &[u8]) -> Result<PushOutcome, DecodeError> {
        self.0.push(idx, payload)
    }
    fn is_complete(&self) -> bool {
        self.0.is_complete()
    }
    fn finalize(self) -> Result<Vec<u8>, DecodeError> {
        self.0.finalize()
    }
}

impl Decoder for TowerDecoder {
    type Scratch = TowerDecodeScratch;
    fn scratch(&self) -> Self::Scratch {
        TowerDecodeScratch(self.0.decode_scratch())
    }
    fn rank(&self) -> usize {
        self.0.rank()
    }
    fn received(&self) -> usize {
        self.0.received()
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    fn finalize_into(&mut self, out: &mut [u8]) -> Result<(), DecodeError> {
        self.0.finalize_into(out)
    }
    fn finalize_into_with(
        &mut self,
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        self.0.finalize_into_with(out, &mut scratch.0)
    }
}

macro_rules! define_afft_decoders {
    (
        field = $field:ty,
        dec = $dec:ident,
        dec_scratch = $dec_scratch:ident,
        batch = $batch:ident,
        batch_scratch = $batch_scratch:ident,
        plan = $plan:ident,
        dec_doc = $dec_doc:literal,
        batch_doc = $batch_doc:literal,
    ) => {
        /// Reusable streaming-decode workspace for the matching additive-FFT
        /// decoder.
        #[derive(Debug, Default)]
        pub struct $dec_scratch(pub(crate) InnerAfftDecodeScratch<$field>);

        impl $dec_scratch {
            /// Create empty scratch that is sized on first use.
            #[must_use]
            pub fn new() -> Self {
                Self(InnerAfftDecodeScratch::new())
            }
        }

        #[doc = $dec_doc]
        #[derive(Clone, Debug)]
        pub struct $dec(pub(crate) InnerAfftDecoder<$field>);

        impl $dec {
            /// Construct a payload-lazy additive-FFT streaming decoder.
            pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
                InnerAfftDecoder::new(k, m, symbol_len).map(Self)
            }
            /// Power-of-two plan size used for truncated interpolation.
            #[must_use]
            pub const fn padded_k(&self) -> usize {
                self.0.padded_k()
            }
            /// Full power-of-two evaluation domain size.
            #[must_use]
            pub const fn transform_size(&self) -> usize {
                self.0.transform_size()
            }
            /// Whether codeword position `index` has been received.
            #[must_use]
            pub fn has_symbol(&self, index: usize) -> bool {
                self.0.has_symbol(index)
            }
        }

        impl Coded for $dec {
            fn k(&self) -> usize {
                self.0.k()
            }
            fn m(&self) -> usize {
                self.0.m()
            }
            fn symbol_len(&self) -> usize {
                self.0.symbol_len()
            }
            fn n(&self) -> usize {
                self.0.n()
            }
        }

        impl SymbolSink for $dec {
            fn push(&mut self, idx: usize, payload: &[u8]) -> Result<PushOutcome, DecodeError> {
                self.0.push(idx, payload)
            }
            fn is_complete(&self) -> bool {
                self.0.is_complete()
            }
            fn finalize(self) -> Result<Vec<u8>, DecodeError> {
                self.0.finalize()
            }
        }

        impl Decoder for $dec {
            type Scratch = $dec_scratch;
            fn scratch(&self) -> Self::Scratch {
                $dec_scratch(self.0.decode_scratch())
            }
            fn rank(&self) -> usize {
                self.0.rank()
            }
            fn received(&self) -> usize {
                self.0.received()
            }
            fn reset(&mut self) {
                self.0.reset();
            }
            fn finalize_into(&mut self, out: &mut [u8]) -> Result<(), DecodeError> {
                self.0.finalize_into(out)
            }
            fn finalize_into_with(
                &mut self,
                out: &mut [u8],
                scratch: &mut Self::Scratch,
            ) -> Result<(), DecodeError> {
                self.0.finalize_into_with(out, &mut scratch.0)
            }
        }

        /// Reusable batch-decode workspace for the matching additive-FFT batch
        /// decoder.
        #[derive(Debug, Default)]
        pub struct $batch_scratch(pub(crate) InnerAfftBatchDecodeScratch<$field>);

        impl $batch_scratch {
            /// Create empty scratch that is sized on first use.
            #[must_use]
            pub fn new() -> Self {
                Self(InnerAfftBatchDecodeScratch::new())
            }
        }

        /// Prepared additive-FFT decode plan for one erasure pattern.
        #[derive(Clone, Debug)]
        pub struct $plan(pub(crate) InnerAfftDecodePlan<$field>);

        impl $plan {
            /// Systematic dimension of the geometry this plan was built for.
            #[must_use]
            pub const fn k(&self) -> usize {
                self.0.k()
            }
            /// Repair count of the geometry this plan was built for.
            #[must_use]
            pub const fn m(&self) -> usize {
                self.0.m()
            }
            /// Per-symbol byte length.
            #[must_use]
            pub const fn symbol_len(&self) -> usize {
                self.0.symbol_len()
            }
            /// Number of erased systematic symbols this plan reconstructs.
            #[must_use]
            pub fn erasure_count(&self) -> usize {
                self.0.erasure_count()
            }
            /// Ascending systematic indices reconstructed by this plan.
            #[must_use]
            pub fn missing_indices(&self) -> &[usize] {
                self.0.missing_indices()
            }
            /// Recovery path applied by this plan.
            #[must_use]
            pub const fn path(&self) -> RecoveryPath {
                self.0.path()
            }
            /// Decode all `k` systematic symbols into `out`.
            pub fn decode_into(
                &mut self,
                symbols: &[(usize, &[u8])],
                out: &mut [u8],
            ) -> Result<(), DecodeError> {
                self.0.decode_into(symbols, out)
            }
        }

        #[doc = $batch_doc]
        #[derive(Clone, Debug)]
        pub struct $batch(pub(crate) InnerAfftBatchDecoder<$field>);

        impl $batch {
            /// Construct a native block-final additive-FFT decoder.
            pub fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
                InnerAfftBatchDecoder::new(k, m, symbol_len).map(Self)
            }
            /// Power-of-two evaluation domain size.
            #[must_use]
            pub const fn transform_size(&self) -> usize {
                self.0.transform_size()
            }
            /// Widest erasure pattern solved via the targeted dense path.
            #[must_use]
            pub fn targeted_max_missing(&self) -> usize {
                self.0.targeted_max_missing()
            }
            /// Prepare a reusable decode plan for one receipt pattern.
            pub fn prepare_decode(&self, indices: &[usize]) -> Result<$plan, DecodeError> {
                self.0.prepare_decode(indices).map($plan)
            }
            /// Prepare a reusable decode plan forcing a specific
            /// [`RecoveryPath`].
            pub fn prepare_decode_with_path(
                &self,
                indices: &[usize],
                path: RecoveryPath,
            ) -> Result<$plan, DecodeError> {
                self.0.prepare_decode_with_path(indices, path).map($plan)
            }
        }

        impl Coded for $batch {
            fn k(&self) -> usize {
                self.0.k()
            }
            fn m(&self) -> usize {
                self.0.m()
            }
            fn symbol_len(&self) -> usize {
                self.0.symbol_len()
            }
            fn n(&self) -> usize {
                self.0.n()
            }
        }

        impl BatchDecoder for $batch {
            type Scratch = $batch_scratch;
            fn scratch(&self) -> Self::Scratch {
                $batch_scratch(self.0.decode_scratch())
            }
            fn decode_into(
                &mut self,
                symbols: &[(usize, &[u8])],
                out: &mut [u8],
            ) -> Result<(), DecodeError> {
                self.0.decode_into(symbols, out)
            }
            fn decode_into_with(
                &mut self,
                symbols: &[(usize, &[u8])],
                out: &mut [u8],
                scratch: &mut Self::Scratch,
            ) -> Result<(), DecodeError> {
                self.0.decode_into_with(symbols, out, &mut scratch.0)
            }
        }
    };
}

define_afft_decoders!(
    field = Gf256,
    dec = Gf8AfftDecoder,
    dec_scratch = Gf8AfftDecodeScratch,
    batch = Gf8AfftBatchDecoder,
    batch_scratch = Gf8AfftBatchDecodeScratch,
    plan = Gf8AfftDecodePlan,
    dec_doc =
        "GF(256) payload-lazy additive-FFT streaming decoder (`k + m <= 256`, any `symbol_len`).",
    batch_doc =
        "GF(256) native block-final additive-FFT decoder (`k + m <= 256`, any `symbol_len`).",
);

define_afft_decoders!(
    field = Gf65536,
    dec = Gf16AfftDecoder,
    dec_scratch = Gf16AfftDecodeScratch,
    batch = Gf16AfftBatchDecoder,
    batch_scratch = Gf16AfftBatchDecodeScratch,
    plan = Gf16AfftDecodePlan,
    dec_doc = "GF(65536) payload-lazy additive-FFT streaming decoder (`k + m <= 65536`, even `symbol_len`).",
    batch_doc =
        "GF(65536) native block-final additive-FFT decoder (`k + m <= 65536`, even `symbol_len`).",
);

/// A streaming decoder for any engine, selected at runtime from a [`Profile`].
pub enum AnyDecoder {
    /// GF(256) Standard Cauchy.
    StandardCauchy(StandardCauchyDecoder),
    /// GF(256) Good Cauchy.
    GoodCauchy(GoodCauchyDecoder),
    /// GF(65536) Tower.
    Tower(TowerDecoder),
    /// GF(256) additive FFT.
    Gf8Afft(Gf8AfftDecoder),
    /// GF(65536) additive FFT.
    Gf16Afft(Gf16AfftDecoder),
}

/// Reusable decode scratch for [`AnyDecoder`], matching its active engine.
pub enum AnyDecodeScratch {
    /// GF(256) recipe cache (shared by both Cauchy variants).
    Cauchy(RecipeCache),
    /// GF(65536) Tower reconstruction workspace.
    Tower(TowerDecodeScratch),
    /// GF(256) additive-FFT transform scratch.
    Gf8Afft(Gf8AfftDecodeScratch),
    /// GF(65536) additive-FFT transform scratch.
    Gf16Afft(Gf16AfftDecodeScratch),
}

/// Build a streaming decoder for `profile`.
pub fn decoder(profile: &Profile) -> Result<AnyDecoder, ConfigError> {
    let (k, m, s) = (profile.k(), profile.m(), profile.symbol_len());
    Ok(match profile.engine() {
        Engine::StandardCauchy => AnyDecoder::StandardCauchy(StandardCauchyDecoder::new(k, m, s)?),
        Engine::GoodCauchy => AnyDecoder::GoodCauchy(GoodCauchyDecoder::new(k, m, s)?),
        Engine::Tower => AnyDecoder::Tower(TowerDecoder::new(k, m, s)?),
        Engine::Gf8Afft => AnyDecoder::Gf8Afft(Gf8AfftDecoder::new(k, m, s)?),
        Engine::Gf16Afft => AnyDecoder::Gf16Afft(Gf16AfftDecoder::new(k, m, s)?),
    })
}

impl Coded for AnyDecoder {
    fn k(&self) -> usize {
        match self {
            AnyDecoder::StandardCauchy(d) => d.k(),
            AnyDecoder::GoodCauchy(d) => d.k(),
            AnyDecoder::Tower(d) => d.k(),
            AnyDecoder::Gf8Afft(d) => d.k(),
            AnyDecoder::Gf16Afft(d) => d.k(),
        }
    }
    fn m(&self) -> usize {
        match self {
            AnyDecoder::StandardCauchy(d) => d.m(),
            AnyDecoder::GoodCauchy(d) => d.m(),
            AnyDecoder::Tower(d) => d.m(),
            AnyDecoder::Gf8Afft(d) => d.m(),
            AnyDecoder::Gf16Afft(d) => d.m(),
        }
    }
    fn symbol_len(&self) -> usize {
        match self {
            AnyDecoder::StandardCauchy(d) => d.symbol_len(),
            AnyDecoder::GoodCauchy(d) => d.symbol_len(),
            AnyDecoder::Tower(d) => d.symbol_len(),
            AnyDecoder::Gf8Afft(d) => d.symbol_len(),
            AnyDecoder::Gf16Afft(d) => d.symbol_len(),
        }
    }
}

impl SymbolSink for AnyDecoder {
    fn push(&mut self, idx: usize, payload: &[u8]) -> Result<PushOutcome, DecodeError> {
        match self {
            AnyDecoder::StandardCauchy(d) => d.push(idx, payload),
            AnyDecoder::GoodCauchy(d) => d.push(idx, payload),
            AnyDecoder::Tower(d) => d.push(idx, payload),
            AnyDecoder::Gf8Afft(d) => d.push(idx, payload),
            AnyDecoder::Gf16Afft(d) => d.push(idx, payload),
        }
    }
    fn is_complete(&self) -> bool {
        match self {
            AnyDecoder::StandardCauchy(d) => d.is_complete(),
            AnyDecoder::GoodCauchy(d) => d.is_complete(),
            AnyDecoder::Tower(d) => d.is_complete(),
            AnyDecoder::Gf8Afft(d) => d.is_complete(),
            AnyDecoder::Gf16Afft(d) => d.is_complete(),
        }
    }
    fn finalize(self) -> Result<Vec<u8>, DecodeError> {
        match self {
            AnyDecoder::StandardCauchy(d) => d.finalize(),
            AnyDecoder::GoodCauchy(d) => d.finalize(),
            AnyDecoder::Tower(d) => d.finalize(),
            AnyDecoder::Gf8Afft(d) => d.finalize(),
            AnyDecoder::Gf16Afft(d) => d.finalize(),
        }
    }
}

impl Decoder for AnyDecoder {
    type Scratch = AnyDecodeScratch;

    fn scratch(&self) -> Self::Scratch {
        match self {
            AnyDecoder::StandardCauchy(d) => AnyDecodeScratch::Cauchy(Decoder::scratch(d)),
            AnyDecoder::GoodCauchy(d) => AnyDecodeScratch::Cauchy(Decoder::scratch(d)),
            AnyDecoder::Tower(d) => AnyDecodeScratch::Tower(Decoder::scratch(d)),
            AnyDecoder::Gf8Afft(d) => AnyDecodeScratch::Gf8Afft(Decoder::scratch(d)),
            AnyDecoder::Gf16Afft(d) => AnyDecodeScratch::Gf16Afft(Decoder::scratch(d)),
        }
    }
    fn rank(&self) -> usize {
        match self {
            AnyDecoder::StandardCauchy(d) => d.rank(),
            AnyDecoder::GoodCauchy(d) => d.rank(),
            AnyDecoder::Tower(d) => d.rank(),
            AnyDecoder::Gf8Afft(d) => d.rank(),
            AnyDecoder::Gf16Afft(d) => d.rank(),
        }
    }
    fn received(&self) -> usize {
        match self {
            AnyDecoder::StandardCauchy(d) => d.received(),
            AnyDecoder::GoodCauchy(d) => d.received(),
            AnyDecoder::Tower(d) => d.received(),
            AnyDecoder::Gf8Afft(d) => d.received(),
            AnyDecoder::Gf16Afft(d) => d.received(),
        }
    }
    fn reset(&mut self) {
        match self {
            AnyDecoder::StandardCauchy(d) => d.reset(),
            AnyDecoder::GoodCauchy(d) => d.reset(),
            AnyDecoder::Tower(d) => d.reset(),
            AnyDecoder::Gf8Afft(d) => d.reset(),
            AnyDecoder::Gf16Afft(d) => d.reset(),
        }
    }
    fn finalize_into(&mut self, out: &mut [u8]) -> Result<(), DecodeError> {
        match self {
            AnyDecoder::StandardCauchy(d) => d.finalize_into(out),
            AnyDecoder::GoodCauchy(d) => d.finalize_into(out),
            AnyDecoder::Tower(d) => d.finalize_into(out),
            AnyDecoder::Gf8Afft(d) => d.finalize_into(out),
            AnyDecoder::Gf16Afft(d) => d.finalize_into(out),
        }
    }
    fn finalize_into_with(
        &mut self,
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        match (self, scratch) {
            (AnyDecoder::StandardCauchy(d), AnyDecodeScratch::Cauchy(c)) => {
                d.finalize_into_with(out, c)
            }
            (AnyDecoder::GoodCauchy(d), AnyDecodeScratch::Cauchy(c)) => {
                d.finalize_into_with(out, c)
            }
            (AnyDecoder::Tower(d), AnyDecodeScratch::Tower(c)) => d.finalize_into_with(out, c),
            (AnyDecoder::Gf8Afft(d), AnyDecodeScratch::Gf8Afft(c)) => d.finalize_into_with(out, c),
            (AnyDecoder::Gf16Afft(d), AnyDecodeScratch::Gf16Afft(c)) => {
                d.finalize_into_with(out, c)
            }
            _ => Err(DecodeError::ScratchMismatch),
        }
    }
}

/// A block-final decoder for any engine.
pub enum AnyBatchDecoder {
    /// GF(256) Standard Cauchy reduced-erasure decoder.
    StandardCauchy(StandardCauchyBatchDecoder),
    /// GF(256) Good Cauchy reduced-erasure decoder.
    GoodCauchy(GoodCauchyBatchDecoder),
    /// GF(65536) Tower decoder.
    Tower(TowerDecoder),
    /// GF(256) native additive-FFT batch decoder.
    Gf8Afft(Gf8AfftBatchDecoder),
    /// GF(65536) native additive-FFT batch decoder.
    Gf16Afft(Gf16AfftBatchDecoder),
}

/// Reusable scratch matching an [`AnyBatchDecoder`].
pub enum AnyBatchDecodeScratch {
    /// GF(256) reduced-erasure workspace.
    Cauchy(CauchyDecodeScratch),
    /// GF(65536) Tower reconstruction workspace.
    Tower(TowerDecodeScratch),
    /// GF(256) native additive-FFT batch workspace.
    Gf8Afft(Gf8AfftBatchDecodeScratch),
    /// GF(65536) native additive-FFT batch workspace.
    Gf16Afft(Gf16AfftBatchDecodeScratch),
}

/// Build a block-final batch decoder for `profile`.
pub fn batch_decoder(profile: &Profile) -> Result<AnyBatchDecoder, ConfigError> {
    let (k, m, s) = (profile.k(), profile.m(), profile.symbol_len());
    Ok(match profile.engine() {
        Engine::StandardCauchy => {
            AnyBatchDecoder::StandardCauchy(StandardCauchyBatchDecoder::new(k, m, s)?)
        }
        Engine::GoodCauchy => AnyBatchDecoder::GoodCauchy(GoodCauchyBatchDecoder::new(k, m, s)?),
        Engine::Tower => AnyBatchDecoder::Tower(TowerDecoder::new(k, m, s)?),
        Engine::Gf8Afft => AnyBatchDecoder::Gf8Afft(Gf8AfftBatchDecoder::new(k, m, s)?),
        Engine::Gf16Afft => AnyBatchDecoder::Gf16Afft(Gf16AfftBatchDecoder::new(k, m, s)?),
    })
}

impl Coded for AnyBatchDecoder {
    fn k(&self) -> usize {
        match self {
            AnyBatchDecoder::StandardCauchy(d) => d.k(),
            AnyBatchDecoder::GoodCauchy(d) => d.k(),
            AnyBatchDecoder::Tower(d) => d.k(),
            AnyBatchDecoder::Gf8Afft(d) => d.k(),
            AnyBatchDecoder::Gf16Afft(d) => d.k(),
        }
    }
    fn m(&self) -> usize {
        match self {
            AnyBatchDecoder::StandardCauchy(d) => d.m(),
            AnyBatchDecoder::GoodCauchy(d) => d.m(),
            AnyBatchDecoder::Tower(d) => d.m(),
            AnyBatchDecoder::Gf8Afft(d) => d.m(),
            AnyBatchDecoder::Gf16Afft(d) => d.m(),
        }
    }
    fn symbol_len(&self) -> usize {
        match self {
            AnyBatchDecoder::StandardCauchy(d) => d.symbol_len(),
            AnyBatchDecoder::GoodCauchy(d) => d.symbol_len(),
            AnyBatchDecoder::Tower(d) => d.symbol_len(),
            AnyBatchDecoder::Gf8Afft(d) => d.symbol_len(),
            AnyBatchDecoder::Gf16Afft(d) => d.symbol_len(),
        }
    }
}

impl BatchDecoder for AnyBatchDecoder {
    type Scratch = AnyBatchDecodeScratch;

    fn scratch(&self) -> Self::Scratch {
        match self {
            AnyBatchDecoder::StandardCauchy(d) => AnyBatchDecodeScratch::Cauchy(d.scratch()),
            AnyBatchDecoder::GoodCauchy(d) => AnyBatchDecodeScratch::Cauchy(d.scratch()),
            AnyBatchDecoder::Tower(d) => AnyBatchDecodeScratch::Tower(Decoder::scratch(d)),
            AnyBatchDecoder::Gf8Afft(d) => AnyBatchDecodeScratch::Gf8Afft(d.scratch()),
            AnyBatchDecoder::Gf16Afft(d) => AnyBatchDecodeScratch::Gf16Afft(d.scratch()),
        }
    }

    fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        let mut scratch = <Self as BatchDecoder>::scratch(self);
        self.decode_into_with(symbols, out, &mut scratch)
    }

    fn decode_into_with(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        match (self, scratch) {
            (AnyBatchDecoder::StandardCauchy(d), AnyBatchDecodeScratch::Cauchy(s)) => {
                d.decode_into_with(symbols, out, s)
            }
            (AnyBatchDecoder::GoodCauchy(d), AnyBatchDecodeScratch::Cauchy(s)) => {
                d.decode_into_with(symbols, out, s)
            }
            (AnyBatchDecoder::Tower(d), AnyBatchDecodeScratch::Tower(s)) => {
                BatchDecoder::decode_into_with(d, symbols, out, s)
            }
            (AnyBatchDecoder::Gf8Afft(d), AnyBatchDecodeScratch::Gf8Afft(s)) => {
                d.decode_into_with(symbols, out, s)
            }
            (AnyBatchDecoder::Gf16Afft(d), AnyBatchDecodeScratch::Gf16Afft(s)) => {
                d.decode_into_with(symbols, out, s)
            }
            _ => Err(DecodeError::ScratchMismatch),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::codec::BatchEncoder;
    use crate::codec::IncrementalEncoder;
    use crate::encode::{batch_encoder, incremental_encoder};

    #[test]
    fn scratch_mismatch_is_reported() {
        let p = Profile::resolve(Engine::GoodCauchy, 4, 2, 8).unwrap();
        let mut dec = decoder(&p).unwrap();
        let mut wrong = AnyDecodeScratch::Gf8Afft(Gf8AfftDecodeScratch::new());
        assert_eq!(
            dec.finalize_into_with(&mut [0u8; 32], &mut wrong),
            Err(DecodeError::ScratchMismatch)
        );
        let mut bdec = batch_decoder(&p).unwrap();
        let mut bwrong = AnyBatchDecodeScratch::Gf8Afft(Gf8AfftBatchDecodeScratch::new());
        assert_eq!(
            bdec.decode_into_with(&[], &mut [0u8; 32], &mut bwrong),
            Err(DecodeError::ScratchMismatch)
        );
    }

    #[test]
    fn concrete_wrappers_roundtrip() {
        let (k, m, s) = (5, 3, 6);
        let data: Vec<u8> = (0..k * s).map(|i| (i * 13 + 7) as u8).collect();
        for engine in [
            Engine::StandardCauchy,
            Engine::GoodCauchy,
            Engine::Gf8Afft,
            Engine::Tower,
            Engine::Gf16Afft,
        ] {
            let p = Profile::resolve(engine, k, m, s).unwrap();
            let mut repairs = vec![0u8; m * s];
            if let Ok(enc) = batch_encoder(&p) {
                let mut sc = enc.scratch();
                enc.encode_into_with(&data, &mut repairs, &mut sc).unwrap();
            } else {
                let mut enc = incremental_encoder(&p).unwrap();
                for i in 0..k {
                    enc.feed(i, &data[i * s..(i + 1) * s]).unwrap();
                }
                for j in 0..m {
                    repairs[j * s..(j + 1) * s].copy_from_slice(enc.repair(j).unwrap());
                }
            }
            let received: Vec<(usize, &[u8])> = (2..k)
                .map(|i| (i, &data[i * s..(i + 1) * s]))
                .chain((0..2).map(|j| (k + j, &repairs[j * s..(j + 1) * s])))
                .collect();
            let mut bdec = batch_decoder(&p).unwrap();
            let mut out = vec![0u8; k * s];
            bdec.decode_into(&received, &mut out).unwrap();
            assert_eq!(out, data, "{engine:?}");

            let mut dec = decoder(&p).unwrap();
            let mut dsc = Decoder::scratch(&dec);
            for &(idx, sym) in &received {
                dec.push(idx, sym).unwrap();
            }
            assert!(dec.is_complete());
            let mut sout = vec![0u8; k * s];
            dec.finalize_into_with(&mut sout, &mut dsc).unwrap();
            assert_eq!(sout, data, "{engine:?}");
            assert_eq!(dec.rank(), k);
            assert_eq!(dec.received(), k);
            dec.reset();
            assert_eq!(dec.rank(), 0);
        }
    }
}
