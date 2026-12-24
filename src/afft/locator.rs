//! Erasure-locator evaluation over a transform domain.

use alloc::vec;
use alloc::vec::Vec;

use butterfly_fft::transform::TransformPlan;
use fgf::{Elem, FieldElem};

use super::tables::{LogExpTables, RsField, mod_pow, mul_mod};

/// Locator evaluations over one transform domain and one erasure pattern.
#[derive(Clone, Debug)]
pub(crate) struct ErasureLocator<F: RsField> {
    values: Vec<Elem<F>>,
    derivatives: Vec<Elem<F>>,
}

/// Exponent-domain workspace for [`ErasureLocator::recompute`].
#[derive(Clone, Debug, Default)]
pub(crate) struct LocatorScratch {
    indicator: Vec<u32>,
    logarithms: Vec<u32>,
}

impl LocatorScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn for_domain(size: usize) -> Self {
        Self {
            indicator: vec![0; size],
            logarithms: vec![0; size],
        }
    }

    fn ensure(&mut self, size: usize) {
        if self.indicator.len() != size {
            self.indicator.clear();
            self.indicator.resize(size, 0);
            self.logarithms.clear();
            self.logarithms.resize(size, 0);
        }
    }
}

impl<F: RsField> ErasureLocator<F> {
    pub(crate) fn for_domain(size: usize) -> Self {
        Self {
            values: vec![Elem::<F>::ZERO; size],
            derivatives: vec![Elem::<F>::ZERO; size],
        }
    }

    pub(crate) fn new(plan: &TransformPlan<F>, known: &[bool], tables: &LogExpTables<F>) -> Self {
        let mut locator = Self::for_domain(plan.size());
        let mut scratch = LocatorScratch::for_domain(plan.size());
        locator.recompute(plan, known, tables, &mut scratch);
        locator
    }

    pub(crate) fn recompute(
        &mut self,
        plan: &TransformPlan<F>,
        known: &[bool],
        tables: &LogExpTables<F>,
        scratch: &mut LocatorScratch,
    ) {
        let size = plan.size();
        assert_eq!(
            known.len(),
            size,
            "ErasureLocator::recompute: expected {size} points, got {}",
            known.len()
        );
        if self.values.len() != size {
            *self = Self::for_domain(size);
        }
        scratch.ensure(size);

        let modulus = tables.order();
        let indicator = &mut scratch.indicator[..size];
        let logarithms = &mut scratch.logarithms[..size];
        for (index, (slot, logarithm)) in
            indicator.iter_mut().zip(logarithms.iter_mut()).enumerate()
        {
            *slot = u32::from(!known[index]);
            // Subtract the coset shift (XOR in char 2) so differences
            // `point(x) ^ point(e) = span(x ^ e)` remain shift-invariant.
            *logarithm = tables.log(plan.point_element(index).add(plan.shift()));
        }

        walsh_hadamard(indicator, modulus);
        walsh_hadamard(logarithms, modulus);
        for (slot, &logarithm) in indicator.iter_mut().zip(logarithms.iter()) {
            *slot = mul_mod(*slot, logarithm, modulus);
        }
        walsh_hadamard(indicator, modulus);
        let inverse_two = modulus / 2 + 1;
        let log_size = u32::try_from(plan.log_size()).expect("a plan dimension fits u32");
        let inverse_size = mod_pow(inverse_two, log_size, modulus);
        for slot in indicator.iter_mut() {
            *slot = mul_mod(*slot, inverse_size, modulus);
        }

        self.values.fill(Elem::<F>::ZERO);
        self.derivatives.fill(Elem::<F>::ZERO);
        for (index, &is_known) in known.iter().enumerate() {
            let product = tables.exp(indicator[index]);
            if is_known {
                self.values[index] = product;
            } else {
                self.derivatives[index] = product;
            }
        }
    }

    #[must_use]
    pub(crate) fn values(&self) -> &[Elem<F>] {
        &self.values
    }

    #[must_use]
    pub(crate) fn derivatives(&self) -> &[Elem<F>] {
        &self.derivatives
    }

    #[must_use]
    pub(crate) fn size(&self) -> usize {
        self.values.len()
    }
}

/// Walsh-Hadamard transform over `Z_modulus`, in place.
pub(crate) fn walsh_hadamard(values: &mut [u32], modulus: u32) {
    assert!(
        values.len().is_power_of_two(),
        "Walsh-Hadamard length must be a power of two"
    );
    let mut half = 1;
    while half < values.len() {
        for block in values.chunks_exact_mut(half * 2) {
            let (low, high) = block.split_at_mut(half);
            for (left, right) in low.iter_mut().zip(high.iter_mut()) {
                let sum = *left + *right;
                let difference = if *left >= *right {
                    *left - *right
                } else {
                    *left + modulus - *right
                };
                *left = if sum >= modulus { sum - modulus } else { sum };
                *right = difference;
            }
        }
        half *= 2;
    }
}

#[cfg(feature = "std")]
mod shared {
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

    use butterfly_fft::transform::TransformPlan;

    use super::ErasureLocator;
    use crate::afft::tables::{RsField, element_bits};
    use crate::wire::{Gf256, Gf65536};

    const SYSTEMATIC_LOCATOR_CAPACITY: usize = 32;
    type LocatorKey = (usize, Vec<u64>);

    pub(crate) static GF8_LOCATORS: LazyLock<SystematicLocators<Gf256>> =
        LazyLock::new(SystematicLocators::new);
    pub(crate) static GF16_LOCATORS: LazyLock<SystematicLocators<Gf65536>> =
        LazyLock::new(SystematicLocators::new);

    pub(crate) fn systematic_locators<F: RsField>() -> &'static SystematicLocators<F> {
        let any: &dyn core::any::Any =
            if core::any::TypeId::of::<F>() == core::any::TypeId::of::<Gf256>() {
                &*GF8_LOCATORS
            } else {
                &*GF16_LOCATORS
            };
        any.downcast_ref()
            .expect("afft::Field is implemented only for Gf256 and Gf65536")
    }

    #[derive(Debug)]
    struct Cache<F: RsField> {
        map: HashMap<LocatorKey, Arc<ErasureLocator<F>>>,
        order: VecDeque<LocatorKey>,
    }

    #[derive(Debug)]
    pub(crate) struct SystematicLocators<F: RsField> {
        entries: Mutex<Cache<F>>,
    }

    impl<F: RsField> SystematicLocators<F> {
        pub(crate) fn new() -> Self {
            Self {
                entries: Mutex::new(Cache {
                    map: HashMap::new(),
                    order: VecDeque::new(),
                }),
            }
        }

        pub(crate) fn get(
            &self,
            plan: &TransformPlan<F>,
            systematic: usize,
        ) -> Arc<ErasureLocator<F>> {
            assert!(
                systematic <= plan.size(),
                "SystematicLocators::get: systematic {systematic} exceeds domain {}",
                plan.size()
            );
            let key: LocatorKey = (
                systematic,
                plan.basis()
                    .iter()
                    .map(|&element| element_bits::<F>(element))
                    .collect(),
            );
            {
                let cache = self.lock();
                if let Some(locator) = cache.map.get(&key) {
                    return Arc::clone(locator);
                }
            }
            let known: Vec<bool> = (0..plan.size()).map(|index| index >= systematic).collect();
            let computed = Arc::new(ErasureLocator::new(plan, &known, F::log_exp()));

            let mut cache = self.lock();
            if let Some(locator) = cache.map.get(&key) {
                return Arc::clone(locator);
            }
            if cache.map.len() == SYSTEMATIC_LOCATOR_CAPACITY {
                let evicted = cache
                    .order
                    .pop_front()
                    .expect("a full locator cache has an insertion");
                cache.map.remove(&evicted);
            }
            cache.order.push_back(key.clone());
            cache.map.insert(key, Arc::clone(&computed));
            computed
        }

        fn lock(&self) -> MutexGuard<'_, Cache<F>> {
            self.entries.lock().unwrap_or_else(PoisonError::into_inner)
        }
    }
}

#[cfg(feature = "std")]
pub(crate) use shared::systematic_locators;

#[cfg(test)]
mod tests {
    use butterfly_fft::basis::{BitBasis, CantorBasis, OrderedBasis};
    use fgf::FieldElem;

    use super::*;
    use crate::afft::tables::LogExpHandle;
    use crate::wire::{Gf256, Gf65536};

    fn naive<F: RsField>(plan: &TransformPlan<F>, known: &[bool]) -> (Vec<Elem<F>>, Vec<Elem<F>>) {
        let size = plan.size();
        let mut values = vec![Elem::<F>::ZERO; size];
        let mut derivatives = vec![Elem::<F>::ZERO; size];
        for point in 0..size {
            let mut product = Elem::<F>::ONE;
            for (erased, &is_known) in known.iter().enumerate() {
                if is_known || erased == point {
                    continue;
                }
                product = product.mul(plan.point_element(point ^ erased));
            }
            if known[point] {
                values[point] = product;
            } else {
                derivatives[point] = product;
            }
        }
        (values, derivatives)
    }

    fn check_pattern<F: RsField>(
        plan: &TransformPlan<F>,
        known: &[bool],
        tables: &LogExpTables<F>,
    ) {
        let locator = ErasureLocator::new(plan, known, tables);
        let (values, derivatives) = naive(plan, known);
        assert_eq!(locator.values(), &values[..]);
        assert_eq!(locator.derivatives(), &derivatives[..]);
    }

    #[test]
    fn matches_product_definition_and_shift_invariance() {
        let handle16 = LogExpHandle::<Gf65536>::load();
        let tables16 = handle16.get();
        let handle8 = LogExpHandle::<Gf256>::load();
        let tables8 = handle8.get();
        for log_size in 0..=5 {
            let size = 1usize << log_size;
            let plan = TransformPlan::<Gf65536>::new(size);
            for erased_count in 0..=size {
                let known: Vec<bool> = (0..size).map(|i| i >= erased_count).collect();
                check_pattern(&plan, &known, tables16);
            }
        }
        let plan = TransformPlan::<Gf65536>::new(8);
        let shifted = TransformPlan::<Gf65536>::new_shifted(8, Elem::<Gf65536>::from_raw(0x9e3f));
        let known: Vec<bool> = (0..8).map(|i| i % 4 != 1).collect();
        let direct = ErasureLocator::new(&plan, &known, tables16);
        let coset = ErasureLocator::new(&shifted, &known, tables16);
        assert_eq!(direct.values(), coset.values());
        assert_eq!(direct.derivatives(), coset.derivatives());

        let gf8_plan = TransformPlan::<Gf256>::with_basis(8, &BitBasis.prefix(3)).unwrap();
        check_pattern(&gf8_plan, &known, tables8);
        let cantor = CantorBasis::<Gf65536>::build().unwrap();
        let cantor_plan = TransformPlan::<Gf65536>::with_basis(8, &cantor.prefix(3)).unwrap();
        check_pattern(&cantor_plan, &known, tables16);
    }

    #[cfg(feature = "std")]
    #[test]
    fn systematic_cache_reuses_and_evicts() {
        use std::sync::Arc;
        let plan = TransformPlan::<Gf65536>::new(64);
        let cache = shared::SystematicLocators::<Gf65536>::new();
        let first = cache.get(&plan, 1);
        assert!(Arc::ptr_eq(&first, &cache.get(&plan, 1)));
        for systematic in 2..=33 {
            let _ = cache.get(&plan, systematic);
        }
        assert!(!Arc::ptr_eq(&first, &cache.get(&plan, 1)));
    }

    #[test]
    fn walsh_hadamard_inverts_itself() {
        let modulus = 65_535u32;
        let mut values: Vec<u32> = (0..16).map(|index| index * 4_097 % modulus).collect();
        let original = values.clone();
        walsh_hadamard(&mut values, modulus);
        walsh_hadamard(&mut values, modulus);
        let inverse_size = mod_pow(modulus / 2 + 1, 4, modulus);
        for (value, expected) in values.iter().zip(original.iter()) {
            assert_eq!(mul_mod(*value, inverse_size, modulus), *expected);
        }
    }
}
