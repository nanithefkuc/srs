//! Unstable implementation inspection wrappers.
//!
//! This module is available only with the `internals` feature and is exempt
//! from compatibility guarantees. Enabling `internals` activates no upstream
//! `internals` features and modifies no stable module paths.

/// Active kernel backend reporting via public `fgf` queries.
pub mod backend {
    pub use fgf::{Backend, backend_for};

    use crate::wire::{Gf256, Gf65536};

    /// Backend selected by `fgf` for the current host.
    #[must_use]
    pub fn payload_backend() -> Backend {
        fgf::backend()
    }

    /// Backend selected by `fgf` for [`Gf256`].
    #[must_use]
    pub fn gf256_backend() -> Backend {
        fgf::backend_for::<Gf256>()
    }

    /// Backend selected by `fgf` for [`Gf65536`].
    #[must_use]
    pub fn gf65536_backend() -> Backend {
        fgf::backend_for::<Gf65536>()
    }
}

/// Codec geometry helpers hidden from the stable surface.
pub mod codec {
    use crate::profile::{Engine, Profile};

    /// Assemble a [`Profile`] without running geometry checks.
    #[must_use]
    pub const fn profile_from_parts(
        engine: Engine,
        k: usize,
        m: usize,
        symbol_len: usize,
    ) -> Profile {
        Profile::from_parts(engine, k, m, symbol_len)
    }

    /// Return the codeword capacity (`max(k + m)`) of `engine`.
    #[must_use]
    pub const fn engine_capacity(engine: Engine) -> usize {
        crate::profile::engine_capacity(engine)
    }
}

/// Cauchy coordinate inspection helpers.
pub mod cauchy {
    use fgf::Elem;

    use crate::matrices::cauchy::CauchyView;
    use crate::matrices::good_cauchy::{EXP, GoodCauchyView, exp};
    use crate::tower::cauchy::power;
    use crate::wire::{Gf256, Gf65536};

    /// Standard Cauchy `x_i` point for `(k, m)`.
    #[must_use]
    pub fn standard_x_at(k: usize, m: usize, i: usize) -> Option<Elem<Gf256>> {
        Some(CauchyView::new(k, m)?.x_at(i))
    }

    /// Standard Cauchy `y_j` point for `(k, m)`.
    #[must_use]
    pub fn standard_y_at(k: usize, m: usize, j: usize) -> Option<Elem<Gf256>> {
        Some(CauchyView::new(k, m)?.y_at(j))
    }

    /// Good Cauchy `x_i` point for `(k, m)`.
    #[must_use]
    pub fn good_x_at(k: usize, m: usize, i: usize) -> Option<Elem<Gf256>> {
        Some(GoodCauchyView::new(k, m)?.x_at(i))
    }

    /// Good Cauchy `y_j` point for `(k, m)`.
    #[must_use]
    pub fn good_y_at(k: usize, m: usize, j: usize) -> Option<Elem<Gf256>> {
        Some(GoodCauchyView::new(k, m)?.y_at(j))
    }

    /// Good Cauchy generator exponent table (`g^0 .. g^254`).
    #[must_use]
    pub fn good_exp_table() -> &'static [u8; 255] {
        &EXP
    }

    /// Good Cauchy exponential `g^e` over GF(256).
    #[must_use]
    pub fn good_exp(e: usize) -> u8 {
        exp(e)
    }

    /// Tower Cauchy coordinate `g^exponent` over GF(65536).
    #[must_use]
    pub fn tower_power(exponent: usize) -> Elem<Gf65536> {
        power(exponent)
    }
}

/// GF(256) payload kernel wrappers delegated to `fgf::ops`.
pub mod payload {
    use fgf::Elem;

    use crate::wire::Gf256;

    /// `dst ^= coefficient * src` over GF(256).
    pub fn xor_scaled_bytes(dst: &mut [u8], coefficient: Elem<Gf256>, src: &[u8]) {
        crate::payload::xor_scaled_bytes(dst, coefficient, src);
    }

    /// Scatter one GF(256) source symbol into contiguous repair rows.
    pub fn xor_scaled_bytes_rows(
        destinations: &mut [u8],
        symbol_len: usize,
        coefficients: &[Elem<Gf256>],
        src: &[u8],
    ) {
        crate::payload::xor_scaled_bytes_rows(destinations, symbol_len, coefficients, src);
    }

    /// Fused multi-source, multi-row GF(256) accumulation.
    pub fn xor_scaled_bytes_rows_terms(
        dst: &mut [u8],
        symbol_len: usize,
        row_count: usize,
        terms: &[(&[Elem<Gf256>], &[u8])],
    ) {
        crate::payload::xor_scaled_bytes_rows_terms(dst, symbol_len, row_count, terms);
    }
}

/// GF(256) streaming decoder recipe-cache inspection wrappers.
pub mod decoder {
    use alloc::sync::Arc;
    use alloc::vec::Vec;

    use crate::decode::RecipeCache;
    /// Upper bound on the number of source symbols one GF(256) reconstruction
    /// may combine.
    pub const MAX_SOURCES: usize = crate::streaming_decoder::MAX_SOURCES;
    pub use crate::streaming_decoder::recipe::{RecipeKey, ReconstructionRecipe, SourceTerm};

    /// Extension trait exposing internal [`RecipeCache`] state.
    pub trait RecipeCacheExt {
        /// Maximum number of retained recipes.
        fn capacity(&self) -> usize;
        /// Set the maximum number of retained recipes without evicting.
        fn set_capacity(&mut self, capacity: usize);
        /// Entries in most-recently-used order.
        fn entries(&self) -> &[(RecipeKey, Arc<ReconstructionRecipe>)];
        /// Mutable entries in most-recently-used order.
        fn entries_mut(&mut self) -> &mut Vec<(RecipeKey, Arc<ReconstructionRecipe>)>;
        /// Cached fast-path entry.
        fn last(&self) -> Option<&(RecipeKey, Arc<ReconstructionRecipe>)>;
        /// Mutable cached fast-path entry.
        fn last_mut(&mut self) -> &mut Option<(RecipeKey, Arc<ReconstructionRecipe>)>;
        /// Reset hit and miss counters without dropping cached entries.
        fn reset_statistics(&mut self);
    }

    impl RecipeCacheExt for RecipeCache {
        fn capacity(&self) -> usize {
            self.capacity
        }
        fn set_capacity(&mut self, capacity: usize) {
            self.capacity = capacity;
        }
        fn entries(&self) -> &[(RecipeKey, Arc<ReconstructionRecipe>)] {
            &self.entries
        }
        fn entries_mut(&mut self) -> &mut Vec<(RecipeKey, Arc<ReconstructionRecipe>)> {
            &mut self.entries
        }
        fn last(&self) -> Option<&(RecipeKey, Arc<ReconstructionRecipe>)> {
            self.last.as_ref()
        }
        fn last_mut(&mut self) -> &mut Option<(RecipeKey, Arc<ReconstructionRecipe>)> {
            &mut self.last
        }
        fn reset_statistics(&mut self) {
            self.hits = 0;
            self.misses = 0;
        }
    }
}

/// Additive-FFT inspection and strip-width tuning wrappers.
pub mod afft {
    use crate::decode::{
        Gf8AfftDecodeScratch, Gf8AfftDecoder, Gf16AfftDecodeScratch, Gf16AfftDecoder,
    };
    use crate::encode::{AfftEncodeScratch, Gf8AfftEncoder, Gf16AfftEncoder};
    use crate::error::DecodeError;
    use crate::wire::{Gf256, Gf65536};

    /// Targeted-vs-locator erasure threshold for GF(256).
    #[must_use]
    pub fn gf8_targeted_max_missing(k: usize, transform_size: usize, symbol_len: usize) -> usize {
        crate::afft::crossover::targeted_max_missing::<Gf256>(k, transform_size, symbol_len)
    }

    /// Targeted-vs-locator erasure threshold for GF(65536).
    #[must_use]
    pub fn gf16_targeted_max_missing(k: usize, transform_size: usize, symbol_len: usize) -> usize {
        crate::afft::crossover::targeted_max_missing::<Gf65536>(k, transform_size, symbol_len)
    }

    /// Encode GF(256) additive-FFT repairs with an explicit column-strip width.
    pub fn gf8_encode_with_width(
        encoder: &Gf8AfftEncoder,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut AfftEncodeScratch,
        width: usize,
    ) {
        encoder
            .0
            .inner
            .encode_with_width(data, repairs, &mut scratch.0.inner, width);
    }

    /// Encode GF(65536) additive-FFT repairs with an explicit column-strip width.
    pub fn gf16_encode_with_width(
        encoder: &Gf16AfftEncoder,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut AfftEncodeScratch,
        width: usize,
    ) {
        encoder
            .0
            .inner
            .encode_with_width(data, repairs, &mut scratch.0.inner, width);
    }

    /// Force the GF(256) streaming decoder onto the targeted dense path.
    pub fn gf8_finalize_targeted_into(
        decoder: &Gf8AfftDecoder,
        output: &mut [u8],
        scratch: &mut Gf8AfftDecodeScratch,
    ) -> Result<(), DecodeError> {
        decoder.0.finalize_targeted_into(output, &mut scratch.0)
    }

    /// Force the GF(256) streaming decoder onto the domain locator path.
    pub fn gf8_finalize_locator_into(
        decoder: &Gf8AfftDecoder,
        output: &mut [u8],
        scratch: &mut Gf8AfftDecodeScratch,
    ) -> Result<(), DecodeError> {
        decoder.0.finalize_locator_into(output, &mut scratch.0)
    }

    /// Force the GF(65536) streaming decoder onto the targeted dense path.
    pub fn gf16_finalize_targeted_into(
        decoder: &Gf16AfftDecoder,
        output: &mut [u8],
        scratch: &mut Gf16AfftDecodeScratch,
    ) -> Result<(), DecodeError> {
        decoder.0.finalize_targeted_into(output, &mut scratch.0)
    }

    /// Force the GF(65536) streaming decoder onto the domain locator path.
    pub fn gf16_finalize_locator_into(
        decoder: &Gf16AfftDecoder,
        output: &mut [u8],
        scratch: &mut Gf16AfftDecodeScratch,
    ) -> Result<(), DecodeError> {
        decoder.0.finalize_locator_into(output, &mut scratch.0)
    }

    /// Populate `missing_data` inside a GF(256) streaming decode scratch via
    /// the standard dispatcher and return the chosen count.
    pub fn gf8_finalize_complete_into(
        decoder: &Gf8AfftDecoder,
        output: &mut [u8],
        scratch: &mut Gf8AfftDecodeScratch,
    ) -> Result<usize, DecodeError> {
        decoder.0.finalize_complete_into(output, &mut scratch.0)?;
        Ok(scratch.0.missing_data.len())
    }

    /// Populate `missing_data` inside a GF(65536) streaming decode scratch via
    /// the standard dispatcher and return the chosen count.
    pub fn gf16_finalize_complete_into(
        decoder: &Gf16AfftDecoder,
        output: &mut [u8],
        scratch: &mut Gf16AfftDecodeScratch,
    ) -> Result<usize, DecodeError> {
        decoder.0.finalize_complete_into(output, &mut scratch.0)?;
        Ok(scratch.0.missing_data.len())
    }

    /// Return the process-global GF(256) shared transform plan under `std`.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn shared_gf8_plan(
        size: usize,
    ) -> std::sync::Arc<butterfly_fft::transform::TransformPlan<Gf256>> {
        butterfly_fft::transform::TransformPlan::<Gf256>::shared(size)
    }

    /// Return the process-global GF(65536) shared transform plan under `std`.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn shared_gf16_plan(
        size: usize,
    ) -> std::sync::Arc<butterfly_fft::transform::TransformPlan<Gf65536>> {
        butterfly_fft::transform::TransformPlan::<Gf65536>::shared(size)
    }
}

/// GF(65536) Tower helper wrappers.
pub mod tower {
    use alloc::vec;
    use fgf::Elem;

    use crate::wire::Gf65536;

    /// In-place Montgomery batch inversion delegated to `fgf::ops`.
    pub fn batch_invert_assign(values: &mut [Elem<Gf65536>]) {
        if values.is_empty() {
            return;
        }
        let mut scratch = vec![Elem::<Gf65536>::ZERO; values.len()];
        fgf::ops::batch_invert_assign_scratch::<Gf65536>(values, &mut scratch);
    }
}
