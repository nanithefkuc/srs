//! Forney-style row recovery through the novel-basis formal derivative.

use alloc::vec;
use alloc::vec::Vec;

use butterfly_fft::transform::TransformPlan;
use fgf::FieldElem;

use super::locator::ErasureLocator;
use super::tables::RsField;

/// Byte-row workspace for [`recover_rows`]: two full-domain buffers.
#[derive(Clone, Debug, Default)]
pub(crate) struct RecoveryScratch {
    product: Vec<u8>,
    derivative: Vec<u8>,
}

impl RecoveryScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn for_domain(bytes: usize) -> Self {
        Self {
            product: vec![0u8; bytes],
            derivative: vec![0u8; bytes],
        }
    }

    pub(crate) fn required_bytes(size: usize, row_len: usize) -> usize {
        size.checked_mul(row_len)
            .expect("recovery byte length overflow")
    }

    fn ensure(&mut self, bytes: usize) {
        if self.product.len() != bytes {
            self.product.clear();
            self.product.resize(bytes, 0);
            self.derivative.clear();
            self.derivative.resize(bytes, 0);
        }
    }
}

pub(crate) fn recover_rows<F: RsField>(
    plan: &TransformPlan<F>,
    locator: &ErasureLocator<F>,
    received: &[u8],
    row_len: usize,
    missing: &[usize],
    scratch: &mut RecoveryScratch,
    recovered: &mut [u8],
) {
    let size = plan.size();
    assert_eq!(locator.size(), size, "locator covers another domain");
    let expected = RecoveryScratch::required_bytes(size, row_len);
    assert_eq!(received.len(), expected, "received buffer length mismatch");
    let expected_out = missing
        .len()
        .checked_mul(row_len)
        .expect("recovery byte length overflow");
    assert_eq!(
        recovered.len(),
        expected_out,
        "recovered buffer length mismatch"
    );
    assert!(missing.iter().all(|&point| point < size));
    assert!(missing.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(
        missing
            .iter()
            .all(|&point| locator.values()[point].is_zero())
    );
    if missing.is_empty() {
        return;
    }
    scratch.ensure(expected);

    let product = &mut scratch.product[..expected];
    product.fill(0);
    for (point, &value) in locator.values().iter().enumerate() {
        if value.is_zero() {
            continue;
        }
        let start = point * row_len;
        fgf::ops::mul_add::<F>(
            &mut product[start..start + row_len],
            value,
            &received[start..start + row_len],
        );
    }

    plan.inverse_bytes(product, row_len);
    let derivative = &mut scratch.derivative[..expected];
    plan.derivative_into_bytes(derivative, row_len, product);
    plan.forward_bytes_selected(derivative, row_len, missing);

    recovered.fill(0);
    for (row, &point) in missing.iter().enumerate() {
        let source = point * row_len;
        let destination = row * row_len;
        fgf::ops::mul_add::<F>(
            &mut recovered[destination..destination + row_len],
            locator.derivatives()[point].inv(),
            &derivative[source..source + row_len],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::afft::tables::LogExpHandle;
    use crate::wire::{Gf256, Gf65536};

    fn check_recovery<F: RsField>(log_size: usize, row_len: usize, erased: &[usize]) {
        let tables_handle = LogExpHandle::<F>::load();
        let tables = tables_handle.get();
        let plan = TransformPlan::<F>::new(1 << log_size);
        let size = plan.size();
        let active = size - erased.len();
        let mut original = vec![0u8; size * row_len];
        let mut state = 0x1234_5678_9abc_def0u64;
        for byte in &mut original[..active * row_len] {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            *byte = state.to_le_bytes()[5];
        }
        plan.forward_bytes(&mut original, row_len);

        let known: Vec<bool> = (0..size).map(|p| !erased.contains(&p)).collect();
        let locator = ErasureLocator::new(&plan, &known, tables);
        let mut received = original.clone();
        for &point in erased {
            received[point * row_len..(point + 1) * row_len].fill(0xA5);
        }
        let mut scratch = RecoveryScratch::new();
        let mut recovered = vec![0u8; erased.len() * row_len];
        recover_rows(
            &plan,
            &locator,
            &received,
            row_len,
            erased,
            &mut scratch,
            &mut recovered,
        );
        for (row, &point) in erased.iter().enumerate() {
            assert_eq!(
                &recovered[row * row_len..(row + 1) * row_len],
                &original[point * row_len..(point + 1) * row_len]
            );
        }
    }

    #[test]
    fn recovers_erased_evaluations() {
        check_recovery::<Gf256>(3, 1, &[0, 3]);
        check_recovery::<Gf256>(4, 5, &[1, 2, 7, 15]);
        check_recovery::<Gf65536>(4, 6, &[0, 1, 2, 15]);
        check_recovery::<Gf65536>(5, 64, &[4, 9, 30]);
    }
}
