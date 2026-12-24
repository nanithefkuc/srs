//! Additive-FFT Reed-Solomon coding over [`Gf256`] and [`Gf65536`].

pub(crate) mod batch;
pub(crate) mod crossover;
pub(crate) mod decoder;
#[cfg(test)]
mod differential;
pub(crate) mod encoder;
mod generator;
pub(crate) mod locator;
pub(crate) mod profile;
pub(crate) mod recovery;
pub(crate) mod strip;
pub(crate) mod tables;
mod targeted;

use alloc::sync::Arc;

use butterfly_fft::transform::TransformPlan;

use crate::wire::{Gf256, Gf65536};

/// Sealed field trait for additive-FFT coding.
pub(crate) trait Field: tables::RsField {
    /// Largest evaluation domain (`k + m <= MAX_TRANSFORM_SIZE`).
    const MAX_TRANSFORM_SIZE: usize;
}

impl Field for Gf256 {
    const MAX_TRANSFORM_SIZE: usize = 1 << 8;
}

impl Field for Gf65536 {
    const MAX_TRANSFORM_SIZE: usize = 1 << 16;
}

/// Resolve a transform plan from the process-global cache under `std`, or
/// construct a codec-owned plan under `no_std`.
pub(crate) fn resolve_plan<F: Field>(size: usize) -> Arc<TransformPlan<F>> {
    #[cfg(feature = "std")]
    {
        TransformPlan::<F>::shared(size)
    }
    #[cfg(not(feature = "std"))]
    {
        Arc::new(TransformPlan::<F>::new(size))
    }
}
