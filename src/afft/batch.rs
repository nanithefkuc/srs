//! Native block-final additive-FFT erasure decoder.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use butterfly_fft::transform::TransformPlan;
use fgf::{Elem, FieldElem};

use super::crossover::{RecoveryPath, recovery_path, targeted_max_missing};
use super::generator::generator_row;
use super::locator::{ErasureLocator, LocatorScratch};
use super::profile::Profile;
use super::tables::{LogExpHandle, LogExpTables};
use super::targeted::TargetedInverse;
use super::{Field, resolve_plan};
use crate::codec::{BatchDecoder as BatchDecoderTrait, Coded};
use crate::error::{ConfigError, DecodeError};

/// Native block-final additive-FFT decoder.
#[derive(Clone, Debug)]
pub(crate) struct BatchDecoder<F: Field> {
    profile: Profile<F>,
    plan: Arc<TransformPlan<F>>,
    tables: LogExpHandle<F>,
    #[cfg(feature = "std")]
    systematic_locator: std::sync::OnceLock<Arc<ErasureLocator<F>>>,
    #[cfg(not(feature = "std"))]
    systematic_locator: Arc<ErasureLocator<F>>,
}

/// Reusable workspace for allocation-free native AFFT batch decode.
#[derive(Debug)]
pub(crate) struct BatchDecodeScratch<F: Field> {
    k: usize,
    m: usize,
    symbol_len: usize,
    transform_size: usize,
    targeted_max: usize,
    missing_data: Vec<usize>,
    repair_indices: Vec<usize>,
    known: Vec<bool>,
    cached_missing: Vec<usize>,
    cached_repairs: Vec<usize>,
    cached: bool,
    locator: ErasureLocator<F>,
    locator_scratch: LocatorScratch,
    generator: Vec<Elem<F>>,
    system: Vec<Elem<F>>,
    inverse: Vec<Elem<F>>,
    targeted_inverse: TargetedInverse<F>,
    coefficients: Vec<Elem<F>>,
    residuals: Vec<u8>,
    recovered: Vec<u8>,
    product: Vec<u8>,
    derivative: Vec<u8>,
}

impl<F: Field> BatchDecodeScratch<F> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            k: 0,
            m: 0,
            symbol_len: 0,
            transform_size: 0,
            targeted_max: 0,
            missing_data: Vec::new(),
            repair_indices: Vec::new(),
            known: Vec::new(),
            cached_missing: Vec::new(),
            cached_repairs: Vec::new(),
            cached: false,
            locator: ErasureLocator::for_domain(0),
            locator_scratch: LocatorScratch::new(),
            generator: Vec::new(),
            system: Vec::new(),
            inverse: Vec::new(),
            targeted_inverse: TargetedInverse::new(0),
            coefficients: Vec::new(),
            residuals: Vec::new(),
            recovered: Vec::new(),
            product: Vec::new(),
            derivative: Vec::new(),
        }
    }

    fn memo_hits(&self) -> bool {
        self.cached
            && self.cached_missing == self.missing_data
            && self.cached_repairs == self.repair_indices
    }

    fn remember(&mut self) {
        self.cached_missing.clear();
        self.cached_missing.extend_from_slice(&self.missing_data);
        self.cached_repairs.clear();
        self.cached_repairs.extend_from_slice(&self.repair_indices);
        self.cached = true;
    }
}

impl<F: Field> Default for BatchDecodeScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// A prepared additive-FFT decode plan for one erasure pattern.
#[derive(Clone, Debug)]
pub(crate) struct DecodePlan<F: Field> {
    profile: Profile<F>,
    plan: Arc<TransformPlan<F>>,
    path: RecoveryPath,
    pattern: Vec<bool>,
    seen: Vec<bool>,
    missing_data: Vec<usize>,
    repair_indices: Vec<usize>,
    generator: Vec<Elem<F>>,
    inverse: Vec<Elem<F>>,
    coefficients: Vec<Elem<F>>,
    locator: Option<ErasureLocator<F>>,
    product: Vec<u8>,
    derivative: Vec<u8>,
    residuals: Vec<u8>,
    recovered: Vec<u8>,
}

impl<F: Field> DecodePlan<F> {
    #[must_use]
    pub(crate) const fn k(&self) -> usize {
        self.profile.k
    }

    #[must_use]
    pub(crate) const fn m(&self) -> usize {
        self.profile.m
    }

    #[must_use]
    pub(crate) const fn symbol_len(&self) -> usize {
        self.profile.symbol_len
    }

    #[must_use]
    pub(crate) fn erasure_count(&self) -> usize {
        self.missing_data.len()
    }

    #[must_use]
    pub(crate) fn missing_indices(&self) -> &[usize] {
        &self.missing_data
    }

    #[must_use]
    pub(crate) const fn path(&self) -> RecoveryPath {
        self.path
    }

    pub(crate) fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        let k = self.profile.k;
        let symbol_len = self.profile.symbol_len;
        if symbols.len() != k {
            return Err(DecodeError::WrongCount {
                expected: k,
                got: symbols.len(),
            });
        }
        let expected = k * symbol_len;
        if out.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: out.len(),
            });
        }
        self.seen[..self.profile.n].fill(false);
        for &(index, payload) in symbols {
            if index >= self.profile.n {
                return Err(DecodeError::IndexOutOfRange {
                    index,
                    n: self.profile.n,
                });
            }
            if !self.pattern[index] {
                return Err(DecodeError::UnexpectedIndex { index });
            }
            if self.seen[index] {
                return Err(DecodeError::DuplicateIndex { index });
            }
            self.seen[index] = true;
            if payload.len() != symbol_len {
                return Err(DecodeError::WrongPayloadLen {
                    expected: symbol_len,
                    got: payload.len(),
                });
            }
        }

        for &(index, payload) in symbols {
            if index < k {
                let start = index * symbol_len;
                out[start..start + symbol_len].copy_from_slice(payload);
            }
        }
        if self.missing_data.is_empty() {
            return Ok(());
        }
        match self.path {
            RecoveryPath::Targeted => apply_targeted::<F>(
                k,
                symbol_len,
                symbols,
                &self.missing_data,
                &self.repair_indices,
                &self.generator,
                &self.inverse,
                &mut self.coefficients,
                &mut self.residuals,
                &mut self.recovered,
                out,
            ),
            RecoveryPath::Locator => apply_locator::<F>(
                &self.plan,
                self.locator
                    .as_ref()
                    .expect("the locator path prepares a locator"),
                &self.profile,
                symbols,
                &self.missing_data,
                &mut self.product,
                &mut self.derivative,
                &mut self.recovered,
                out,
            ),
        }
        Ok(())
    }
}

impl<F: Field> BatchDecoder<F> {
    pub(crate) fn new(k: usize, m: usize, symbol_len: usize) -> Result<Self, ConfigError> {
        if k == 0 || m == 0 {
            return Err(ConfigError::ZeroDimension);
        }
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        if !symbol_len.is_multiple_of(F::BYTES) {
            return Err(ConfigError::OddSymbolLen);
        }
        let cap = F::MAX_TRANSFORM_SIZE;
        let profile = Profile::new(k, m, symbol_len).ok_or(ConfigError::TooManySymbols { cap })?;
        let plan = resolve_plan::<F>(profile.transform_size);
        let tables = LogExpHandle::<F>::load();
        #[cfg(not(feature = "std"))]
        let systematic_locator = {
            let known: Vec<bool> = (0..profile.transform_size)
                .map(|index| index >= profile.k)
                .collect();
            Arc::new(ErasureLocator::new(&plan, &known, tables.get()))
        };
        Ok(Self {
            profile,
            plan,
            tables,
            #[cfg(feature = "std")]
            systematic_locator: std::sync::OnceLock::new(),
            #[cfg(not(feature = "std"))]
            systematic_locator,
        })
    }

    #[must_use]
    pub(crate) const fn k(&self) -> usize {
        self.profile.k
    }

    #[must_use]
    pub(crate) const fn m(&self) -> usize {
        self.profile.m
    }

    #[must_use]
    pub(crate) const fn n(&self) -> usize {
        self.profile.n
    }

    #[must_use]
    pub(crate) const fn symbol_len(&self) -> usize {
        self.profile.symbol_len
    }

    #[must_use]
    pub(crate) const fn transform_size(&self) -> usize {
        self.profile.transform_size
    }

    #[must_use]
    pub(crate) fn targeted_max_missing(&self) -> usize {
        targeted_max_missing::<F>(
            self.profile.k,
            self.profile.transform_size,
            self.profile.symbol_len,
        )
        .min(self.profile.m)
    }

    #[must_use]
    pub(crate) fn decode_scratch(&self) -> BatchDecodeScratch<F> {
        let k = self.profile.k;
        let targeted = self.targeted_max_missing();
        let _ = self.systematic_locator();
        BatchDecodeScratch {
            k,
            m: self.profile.m,
            symbol_len: self.profile.symbol_len,
            transform_size: self.profile.transform_size,
            targeted_max: targeted,
            missing_data: Vec::with_capacity(k),
            repair_indices: Vec::with_capacity(self.profile.m),
            known: vec![false; self.profile.transform_size],
            cached_missing: Vec::with_capacity(k),
            cached_repairs: Vec::with_capacity(self.profile.m),
            cached: false,
            locator: ErasureLocator::for_domain(self.profile.transform_size),
            locator_scratch: LocatorScratch::for_domain(self.profile.transform_size),
            generator: vec![Elem::<F>::ZERO; targeted * k],
            system: vec![Elem::<F>::ZERO; targeted * targeted],
            inverse: vec![Elem::<F>::ZERO; targeted * targeted],
            targeted_inverse: TargetedInverse::new(targeted),
            coefficients: vec![Elem::<F>::ZERO; targeted],
            residuals: vec![0u8; targeted * self.profile.symbol_len],
            recovered: vec![0u8; k * self.profile.symbol_len],
            product: vec![0u8; self.profile.transform_size * self.profile.symbol_len],
            derivative: vec![0u8; self.profile.transform_size * self.profile.symbol_len],
        }
    }

    pub(crate) fn prepare_decode(&self, indices: &[usize]) -> Result<DecodePlan<F>, DecodeError> {
        self.prepare_decode_inner(indices, None)
    }

    pub(crate) fn prepare_decode_with_path(
        &self,
        indices: &[usize],
        path: RecoveryPath,
    ) -> Result<DecodePlan<F>, DecodeError> {
        self.prepare_decode_inner(indices, Some(path))
    }

    fn prepare_decode_inner(
        &self,
        indices: &[usize],
        forced: Option<RecoveryPath>,
    ) -> Result<DecodePlan<F>, DecodeError> {
        let (k, n) = (self.profile.k, self.profile.n);
        let symbol_len = self.profile.symbol_len;
        if indices.len() != k {
            return Err(DecodeError::WrongCount {
                expected: k,
                got: indices.len(),
            });
        }
        let mut pattern = vec![false; self.profile.transform_size];
        for &index in indices {
            if index >= n {
                return Err(DecodeError::IndexOutOfRange { index, n });
            }
            if pattern[index] {
                return Err(DecodeError::DuplicateIndex { index });
            }
            pattern[index] = true;
        }
        let missing_data: Vec<usize> = (0..k).filter(|&index| !pattern[index]).collect();
        let repair_indices: Vec<usize> = (k..n).filter(|&index| pattern[index]).collect();
        debug_assert_eq!(missing_data.len(), repair_indices.len());
        let r = missing_data.len();

        let path = forced
            .unwrap_or_else(|| recovery_path::<F>(k, self.profile.transform_size, symbol_len, r));
        let mut plan = DecodePlan {
            profile: self.profile,
            plan: Arc::clone(&self.plan),
            path,
            pattern,
            seen: vec![false; self.profile.transform_size],
            missing_data,
            repair_indices,
            generator: Vec::new(),
            inverse: Vec::new(),
            coefficients: Vec::new(),
            locator: None,
            product: Vec::new(),
            derivative: Vec::new(),
            residuals: Vec::new(),
            recovered: vec![0u8; r * symbol_len],
        };
        if r == 0 {
            return Ok(plan);
        }
        match path {
            RecoveryPath::Targeted => {
                plan.generator = vec![Elem::<F>::ZERO; r * k];
                plan.inverse = vec![Elem::<F>::ZERO; r * r];
                plan.coefficients = vec![Elem::<F>::ZERO; r];
                plan.residuals = vec![0u8; r * symbol_len];
                let mut system = vec![Elem::<F>::ZERO; r * r];
                let mut targeted_inverse = TargetedInverse::<F>::new(r);
                build_targeted_system::<F>(
                    &self.plan,
                    self.systematic_locator(),
                    self.tables.get(),
                    k,
                    &plan.missing_data,
                    &plan.repair_indices,
                    &mut plan.generator,
                    &mut system,
                    &mut targeted_inverse,
                    &mut plan.inverse,
                );
            }
            RecoveryPath::Locator => {
                let transform_bytes = self.profile.transform_size * symbol_len;
                let mut locator = ErasureLocator::for_domain(self.profile.transform_size);
                let mut locator_scratch = LocatorScratch::for_domain(self.profile.transform_size);
                locator.recompute(
                    &self.plan,
                    &plan.pattern,
                    self.tables.get(),
                    &mut locator_scratch,
                );
                plan.locator = Some(locator);
                plan.product = vec![0u8; transform_bytes];
                plan.derivative = vec![0u8; transform_bytes];
            }
        }
        Ok(plan)
    }

    fn systematic_locator(&self) -> &Arc<ErasureLocator<F>> {
        #[cfg(feature = "std")]
        {
            self.systematic_locator.get_or_init(|| {
                super::locator::systematic_locators::<F>().get(&self.plan, self.profile.k)
            })
        }
        #[cfg(not(feature = "std"))]
        {
            &self.systematic_locator
        }
    }

    fn ensure_scratch(&self, scratch: &mut BatchDecodeScratch<F>) -> Result<(), DecodeError> {
        if scratch.k == 0 {
            *scratch = self.decode_scratch();
            return Ok(());
        }
        if (
            scratch.k,
            scratch.m,
            scratch.symbol_len,
            scratch.transform_size,
        ) != (
            self.profile.k,
            self.profile.m,
            self.profile.symbol_len,
            self.profile.transform_size,
        ) {
            return Err(DecodeError::ScratchMismatch);
        }
        Ok(())
    }

    fn validate_symbols(
        &self,
        symbols: &[(usize, &[u8])],
        scratch: &mut BatchDecodeScratch<F>,
    ) -> Result<(), DecodeError> {
        let (k, n) = (self.profile.k, self.profile.n);
        if symbols.len() != k {
            return Err(DecodeError::WrongCount {
                expected: k,
                got: symbols.len(),
            });
        }
        scratch.known[..n].fill(false);
        for &(index, payload) in symbols {
            if index >= n {
                return Err(DecodeError::IndexOutOfRange { index, n });
            }
            if payload.len() != self.profile.symbol_len {
                return Err(DecodeError::WrongPayloadLen {
                    expected: self.profile.symbol_len,
                    got: payload.len(),
                });
            }
            if scratch.known[index] {
                return Err(DecodeError::DuplicateIndex { index });
            }
            scratch.known[index] = true;
        }
        scratch.missing_data.clear();
        scratch
            .missing_data
            .extend((0..k).filter(|&index| !scratch.known[index]));
        scratch.repair_indices.clear();
        scratch
            .repair_indices
            .extend((k..n).filter(|&index| scratch.known[index]));
        debug_assert_eq!(scratch.missing_data.len(), scratch.repair_indices.len());
        Ok(())
    }

    pub(crate) fn decode_complete_into(
        &self,
        symbols: &[(usize, &[u8])],
        output: &mut [u8],
        scratch: &mut BatchDecodeScratch<F>,
    ) -> Result<(), DecodeError> {
        self.ensure_scratch(scratch)?;
        self.validate_symbols(symbols, scratch)?;
        let symbol_len = self.profile.symbol_len;
        let expected = self.profile.k * symbol_len;
        if output.len() != expected {
            return Err(DecodeError::WrongOutputLen {
                expected,
                got: output.len(),
            });
        }

        for &(index, payload) in symbols {
            if index < self.profile.k {
                let start = index * symbol_len;
                output[start..start + symbol_len].copy_from_slice(payload);
            }
        }
        let r = scratch.missing_data.len();
        if r == 0 {
            return Ok(());
        }
        if r <= scratch.targeted_max {
            self.decode_targeted_into(symbols, output, scratch);
        } else {
            self.decode_locator_into(symbols, output, scratch);
        }
        Ok(())
    }

    fn decode_targeted_into(
        &self,
        symbols: &[(usize, &[u8])],
        output: &mut [u8],
        scratch: &mut BatchDecodeScratch<F>,
    ) {
        let k = self.profile.k;
        let symbol_len = self.profile.symbol_len;
        let r = scratch.missing_data.len();
        if !scratch.memo_hits() {
            build_targeted_system::<F>(
                &self.plan,
                self.systematic_locator(),
                self.tables.get(),
                k,
                &scratch.missing_data,
                &scratch.repair_indices,
                &mut scratch.generator[..r * k],
                &mut scratch.system[..r * r],
                &mut scratch.targeted_inverse,
                &mut scratch.inverse[..r * r],
            );
            scratch.remember();
        }
        apply_targeted::<F>(
            k,
            symbol_len,
            symbols,
            &scratch.missing_data,
            &scratch.repair_indices,
            &scratch.generator[..r * k],
            &scratch.inverse[..r * r],
            &mut scratch.coefficients[..r],
            &mut scratch.residuals[..r * symbol_len],
            &mut scratch.recovered[..r * symbol_len],
            output,
        );
    }

    fn decode_locator_into(
        &self,
        symbols: &[(usize, &[u8])],
        output: &mut [u8],
        scratch: &mut BatchDecodeScratch<F>,
    ) {
        let symbol_len = self.profile.symbol_len;
        let r = scratch.missing_data.len();
        if !scratch.memo_hits() {
            scratch.locator.recompute(
                &self.plan,
                &scratch.known,
                self.tables.get(),
                &mut scratch.locator_scratch,
            );
            scratch.remember();
        }
        apply_locator::<F>(
            &self.plan,
            &scratch.locator,
            &self.profile,
            symbols,
            &scratch.missing_data,
            &mut scratch.product,
            &mut scratch.derivative,
            &mut scratch.recovered[..r * symbol_len],
            output,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn build_targeted_system<F: Field>(
    plan: &TransformPlan<F>,
    systematic_locator: &ErasureLocator<F>,
    tables: &LogExpTables<F>,
    k: usize,
    missing: &[usize],
    repair_indices: &[usize],
    generator: &mut [Elem<F>],
    system: &mut [Elem<F>],
    targeted_inverse: &mut TargetedInverse<F>,
    inverse: &mut [Elem<F>],
) {
    let r = missing.len();
    debug_assert_eq!(repair_indices.len(), r);
    for (row, &wire_index) in repair_indices.iter().enumerate() {
        generator_row(
            plan,
            systematic_locator,
            tables,
            wire_index,
            &mut generator[row * k..(row + 1) * k],
        );
    }
    for row in 0..r {
        for (column, &data_index) in missing.iter().enumerate() {
            system[row * r + column] = generator[row * k + data_index];
        }
    }
    assert!(
        targeted_inverse.invert_into(system, r, inverse),
        "every supported AFFT erasure pattern is invertible"
    );
}

#[allow(clippy::too_many_arguments)]
fn apply_targeted<F: Field>(
    k: usize,
    symbol_len: usize,
    symbols: &[(usize, &[u8])],
    missing: &[usize],
    repair_indices: &[usize],
    generator: &[Elem<F>],
    inverse: &[Elem<F>],
    coefficients: &mut [Elem<F>],
    residuals: &mut [u8],
    recovered: &mut [u8],
    output: &mut [u8],
) {
    let r = missing.len();
    for &(index, payload) in symbols {
        if index < k {
            continue;
        }
        let row = repair_indices
            .binary_search(&index)
            .expect("validated repair index is one of the prepared rows");
        residuals[row * symbol_len..(row + 1) * symbol_len].copy_from_slice(payload);
    }
    for &(index, payload) in symbols {
        if index >= k {
            continue;
        }
        for row in 0..r {
            coefficients[row] = generator[row * k + index];
        }
        fgf::ops::mul_add_scatter::<F>(residuals, symbol_len, coefficients, payload);
    }

    recovered.fill(0);
    for residual_row in 0..r {
        for output_row in 0..r {
            coefficients[output_row] = inverse[output_row * r + residual_row];
        }
        let source = residual_row * symbol_len;
        fgf::ops::mul_add_scatter::<F>(
            recovered,
            symbol_len,
            coefficients,
            &residuals[source..source + symbol_len],
        );
    }
    scatter_recovered(missing, symbol_len, recovered, output);
}

#[allow(clippy::too_many_arguments)]
fn apply_locator<F: Field>(
    plan: &TransformPlan<F>,
    locator: &ErasureLocator<F>,
    profile: &Profile<F>,
    symbols: &[(usize, &[u8])],
    missing: &[usize],
    product: &mut [u8],
    derivative: &mut [u8],
    recovered: &mut [u8],
    output: &mut [u8],
) {
    let symbol_len = profile.symbol_len;
    product.fill(0);
    for &(index, payload) in symbols {
        let point = profile.evaluation_index(index);
        let value = locator.values()[point];
        debug_assert!(!value.is_zero());
        let start = point * symbol_len;
        fgf::ops::mul_add::<F>(&mut product[start..start + symbol_len], value, payload);
    }
    plan.inverse_bytes(product, symbol_len);
    plan.derivative_into_bytes(derivative, symbol_len, product);
    plan.forward_bytes_selected(derivative, symbol_len, missing);

    recovered.fill(0);
    for (row, &point) in missing.iter().enumerate() {
        let source = point * symbol_len;
        let destination = row * symbol_len;
        fgf::ops::mul_add::<F>(
            &mut recovered[destination..destination + symbol_len],
            locator.derivatives()[point].inv(),
            &derivative[source..source + symbol_len],
        );
    }
    scatter_recovered(missing, symbol_len, recovered, output);
}

fn scatter_recovered(missing: &[usize], symbol_len: usize, recovered: &[u8], output: &mut [u8]) {
    for (row, &data_index) in missing.iter().enumerate() {
        let destination = data_index * symbol_len;
        output[destination..destination + symbol_len]
            .copy_from_slice(&recovered[row * symbol_len..(row + 1) * symbol_len]);
    }
}

impl<F: Field> Coded for BatchDecoder<F> {
    fn k(&self) -> usize {
        self.profile.k
    }

    fn m(&self) -> usize {
        self.profile.m
    }

    fn symbol_len(&self) -> usize {
        self.profile.symbol_len
    }

    fn n(&self) -> usize {
        self.profile.n
    }
}

impl<F: Field> BatchDecoderTrait for BatchDecoder<F> {
    type Scratch = BatchDecodeScratch<F>;

    fn scratch(&self) -> Self::Scratch {
        self.decode_scratch()
    }

    fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        output: &mut [u8],
    ) -> Result<(), DecodeError> {
        let mut scratch = BatchDecodeScratch::new();
        self.decode_complete_into(symbols, output, &mut scratch)
    }

    fn decode_into_with(
        &mut self,
        symbols: &[(usize, &[u8])],
        output: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        self.decode_complete_into(symbols, output, scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::afft::encoder::SystematicEncoder;
    use crate::codec::BatchEncoder as _;
    use crate::wire::{Gf256, Gf65536};

    struct Case {
        data: Vec<u8>,
        word: Vec<u8>,
        k: usize,
        symbol_len: usize,
    }

    impl Case {
        fn new<F: Field>(k: usize, m: usize, symbol_len: usize) -> Self {
            let data: Vec<u8> = (0..k * symbol_len)
                .map(|index| (index.wrapping_mul(131) + 7) as u8)
                .collect();
            let encoder = SystematicEncoder::<F>::new(k, m, symbol_len).unwrap();
            let mut word = data.clone();
            word.resize((k + m) * symbol_len, 0);
            let (data_rows, repairs) = word.split_at_mut(k * symbol_len);
            encoder.encode_into(data_rows, repairs).unwrap();
            Self {
                data,
                word,
                k,
                symbol_len,
            }
        }

        fn symbol(&self, index: usize) -> &[u8] {
            &self.word[index * self.symbol_len..(index + 1) * self.symbol_len]
        }

        fn received(&self, missing: usize) -> Vec<(usize, &[u8])> {
            let mut indices: Vec<usize> =
                (missing..self.k).chain(self.k..self.k + missing).collect();
            indices.reverse();
            indices
                .into_iter()
                .map(|index| (index, self.symbol(index)))
                .collect()
        }
    }

    #[test]
    fn every_path_reconstructs_and_memo_tracks_patterns() {
        fn check<F: Field>(k: usize, m: usize, symbol_len: usize) {
            let case = Case::new::<F>(k, m, symbol_len);
            let mut decoder = BatchDecoder::<F>::new(k, m, symbol_len).unwrap();
            let mut scratch = decoder.decode_scratch();
            for missing in 0..=m.min(k) {
                let received = case.received(missing);
                let indices: Vec<usize> = received.iter().map(|&(index, _)| index).collect();
                let mut output = vec![0xA5; k * symbol_len];
                decoder
                    .decode_into_with(&received, &mut output, &mut scratch)
                    .unwrap();
                assert_eq!(output, case.data);

                for path in [RecoveryPath::Targeted, RecoveryPath::Locator] {
                    let mut plan = decoder.prepare_decode_with_path(&indices, path).unwrap();
                    assert_eq!(plan.k(), k);
                    assert_eq!(plan.m(), m);
                    assert_eq!(plan.symbol_len(), symbol_len);
                    assert_eq!(plan.erasure_count(), missing);
                    assert_eq!(plan.path(), path);
                    let mut planned = vec![0x5A; k * symbol_len];
                    plan.decode_into(&received, &mut planned).unwrap();
                    assert_eq!(planned, case.data);
                }
            }
        }

        check::<Gf256>(16, 8, 63);
        check::<Gf256>(64, 32, 257);
        check::<Gf65536>(16, 8, 64);
        check::<Gf65536>(64, 32, 258);
    }

    #[test]
    fn rejects_invalid_inputs_for_batch_and_plan() {
        assert!(BatchDecoder::<Gf256>::new(0, 2, 8).is_err());
        assert!(BatchDecoder::<Gf256>::new(2, 2, 0).is_err());
        assert!(BatchDecoder::<Gf65536>::new(2, 2, 3).is_err());
        let mut decoder = BatchDecoder::<Gf256>::new(4, 2, 8).unwrap();
        let mut scratch = decoder.decode_scratch();
        let payload = [0u8; 8];
        let short = [0u8; 7];
        let mut output = [0u8; 32];
        assert!(matches!(
            decoder.decode_into_with(&[(0, &payload)], &mut output, &mut scratch),
            Err(DecodeError::WrongCount { .. })
        ));
        assert!(matches!(
            decoder.decode_into_with(
                &[(0, &payload), (1, &payload), (2, &payload), (6, &payload)],
                &mut output,
                &mut scratch,
            ),
            Err(DecodeError::IndexOutOfRange { .. })
        ));
        assert!(matches!(
            decoder.decode_into_with(
                &[(0, &payload), (1, &payload), (1, &payload), (4, &payload)],
                &mut output,
                &mut scratch,
            ),
            Err(DecodeError::DuplicateIndex { .. })
        ));
        assert!(matches!(
            decoder.decode_into_with(
                &[(0, &payload), (1, &short), (2, &payload), (4, &payload)],
                &mut output,
                &mut scratch,
            ),
            Err(DecodeError::WrongPayloadLen { .. })
        ));
        assert!(matches!(
            decoder.decode_into_with(
                &[(0, &payload), (1, &payload), (2, &payload), (4, &payload)],
                &mut output[..31],
                &mut scratch,
            ),
            Err(DecodeError::WrongOutputLen { .. })
        ));
        let other = BatchDecoder::<Gf256>::new(5, 2, 8).unwrap();
        let mut wrong_scratch = other.decode_scratch();
        assert_eq!(
            decoder.decode_into_with(
                &[(0, &payload), (1, &payload), (2, &payload), (4, &payload)],
                &mut output,
                &mut wrong_scratch,
            ),
            Err(DecodeError::ScratchMismatch)
        );
        let mut plan = decoder.prepare_decode(&[2, 3, 4, 5]).unwrap();
        assert!(matches!(
            plan.decode_into(
                &[(0, &payload), (3, &payload), (4, &payload), (5, &payload)],
                &mut output,
            ),
            Err(DecodeError::UnexpectedIndex { index: 0 })
        ));
    }
}
