//! Strip-blocked systematic encoding over a power-of-two additive domain.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use butterfly_fft::transform::TransformPlan;

use super::{Field, resolve_plan};

const SMALL_TRANSFORM_STRIP_BYTES: usize = 768 * 1024;
const LARGE_TRANSFORM_STRIP_BYTES: usize = 512 * 1024;

#[must_use]
pub(crate) fn strip_width<F: Field>(rows_per_strip: usize, row_len: usize) -> usize {
    assert_ne!(rows_per_strip, 0, "a strip holds at least one row");
    assert_ne!(row_len, 0, "row length must be nonzero");
    assert_eq!(row_len % F::BYTES, 0, "partial trailing element");
    let target = if rows_per_strip >= 1024 {
        LARGE_TRANSFORM_STRIP_BYTES
    } else {
        SMALL_TRANSFORM_STRIP_BYTES
    };
    let elements = (target / rows_per_strip / F::BYTES).max(1);
    (elements * F::BYTES).min(row_len)
}

#[derive(Clone, Debug, Default)]
pub(crate) struct EncodeScratch {
    workspace: Vec<u8>,
}

#[cfg(test)]
impl EncodeScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct StripEncoder<F: Field> {
    interpolation: Arc<TransformPlan<F>>,
    evaluation: Arc<TransformPlan<F>>,
    data_points: usize,
    repair_points: usize,
    row_len: usize,
    fused: bool,
}

impl<F: Field> StripEncoder<F> {
    pub(crate) fn new(data_points: usize, repair_points: usize, row_len: usize) -> Option<Self> {
        if data_points == 0
            || repair_points == 0
            || row_len == 0
            || !row_len.is_multiple_of(F::BYTES)
        {
            return None;
        }
        let sum = data_points.checked_add(repair_points)?;
        if sum > F::MAX_TRANSFORM_SIZE {
            return None;
        }
        let total = sum.checked_next_power_of_two()?;
        let padded = data_points.checked_next_power_of_two()?;
        total.checked_mul(row_len)?;
        let interpolation = resolve_plan::<F>(padded);
        let evaluation = resolve_plan::<F>(total);
        Some(Self {
            interpolation,
            evaluation,
            data_points,
            repair_points,
            row_len,
            fused: padded == data_points && total == 2 * data_points && data_points >= 2,
        })
    }

    fn strip_geometry(&self) -> (usize, usize) {
        let rows = if self.fused {
            self.data_points
        } else {
            self.evaluation.size()
        };
        (
            rows,
            self.interpolation
                .inverse_bytes_truncated_scratch_rows(self.data_points),
        )
    }

    #[must_use]
    pub(crate) fn scratch(&self) -> EncodeScratch {
        let (rows, temporaries) = self.strip_geometry();
        let width = strip_width::<F>(rows, self.row_len);
        EncodeScratch {
            workspace: vec![0u8; (rows + temporaries) * width],
        }
    }

    pub(crate) fn encode(&self, data: &[u8], repairs: &mut [u8], scratch: &mut EncodeScratch) {
        let (rows, _) = self.strip_geometry();
        self.encode_with_width(data, repairs, scratch, strip_width::<F>(rows, self.row_len));
    }

    pub(crate) fn encode_with_width(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut EncodeScratch,
        width: usize,
    ) {
        let row_len = self.row_len;
        assert_eq!(data.len(), self.data_points * row_len);
        assert_eq!(repairs.len(), self.repair_points * row_len);
        assert_ne!(width, 0, "strip width must be nonzero");
        assert_eq!(width % F::BYTES, 0, "partial trailing element");
        assert!(width <= row_len, "strip wider than a row");

        let data_points = self.data_points;
        let repair_points = self.repair_points;
        let transmitted = data_points + repair_points;
        let padded = self.interpolation.size();
        let (rows, temporaries) = self.strip_geometry();

        let workspace = &mut scratch.workspace;
        let capacity = (rows + temporaries) * width;
        if workspace.len() != capacity {
            workspace.clear();
            workspace.resize(capacity, 0);
        }

        let mut column = 0;
        while column < row_len {
            let w = width.min(row_len - column);
            let used = &mut workspace[..(rows + temporaries) * w];
            let (strip, temporary) = used.split_at_mut(rows * w);
            for row in 0..data_points {
                let source = row * row_len + column;
                strip[row * w..row * w + w].copy_from_slice(&data[source..source + w]);
            }

            if self.fused {
                self.interpolation.inverse_bytes_truncated_scratch(
                    strip,
                    w,
                    data_points,
                    temporary,
                );
                self.evaluation
                    .forward_bytes_high_coset_range(strip, w, 0..repair_points);
                for row in 0..repair_points {
                    let destination = row * row_len + column;
                    repairs[destination..destination + w]
                        .copy_from_slice(&strip[row * w..row * w + w]);
                }
            } else {
                strip[data_points * w..].fill(0);
                self.interpolation.inverse_bytes_truncated_scratch(
                    &mut strip[..padded * w],
                    w,
                    data_points,
                    temporary,
                );
                self.evaluation.forward_bytes_truncated_range(
                    strip,
                    w,
                    data_points,
                    data_points..transmitted,
                );
                for row in data_points..transmitted {
                    let destination = (row - data_points) * row_len + column;
                    repairs[destination..destination + w]
                        .copy_from_slice(&strip[row * w..row * w + w]);
                }
            }
            column += w;
        }
    }
}

#[cfg(test)]
mod tests {
    use fgf::{Elem, FieldElem};

    use super::*;
    use crate::afft::generator::generator_row;
    use crate::afft::locator::ErasureLocator;
    use crate::afft::tables::LogExpHandle;
    use crate::wire::{Gf256, Gf65536};

    fn bytes(len: usize) -> Vec<u8> {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[5]
            })
            .collect()
    }

    fn reference<F: Field>(k: usize, m: usize, row_len: usize, data: &[u8]) -> Vec<u8> {
        let total = (k + m).next_power_of_two();
        let lanes = row_len / F::BYTES;
        let plan = TransformPlan::<F>::new(total);
        let tables_handle = LogExpHandle::<F>::load();
        let tables = tables_handle.get();
        let known: Vec<bool> = (0..total).map(|i| i >= k).collect();
        let locator = ErasureLocator::new(&plan, &known, tables);
        let mut coefficients = vec![Elem::<F>::ZERO; k];
        let mut repairs = vec![0u8; m * row_len];
        for row in 0..m {
            generator_row(&plan, &locator, tables, k + row, &mut coefficients);
            for lane in 0..lanes {
                let mut value = Elem::<F>::ZERO;
                for (source, &coefficient) in coefficients.iter().enumerate() {
                    let start = source * row_len + lane * F::BYTES;
                    value = value.add(coefficient.mul(F::decode(&data[start..start + F::BYTES])));
                }
                let start = row * row_len + lane * F::BYTES;
                F::encode(&mut repairs[start..start + F::BYTES], value);
            }
        }
        repairs
    }

    #[test]
    fn repairs_match_reference_and_width_invariance() {
        for (k, m, row_len) in [
            (1usize, 1usize, 2usize),
            (4, 4, 4),
            (5, 3, 2),
            (9, 7, 6),
            (17, 15, 2),
        ] {
            let data = bytes(k * row_len);
            let encoder = StripEncoder::<Gf65536>::new(k, m, row_len).unwrap();
            let mut repairs = vec![0u8; m * row_len];
            let mut scratch = encoder.scratch();
            encoder.encode(&data, &mut repairs, &mut scratch);
            assert_eq!(repairs, reference::<Gf65536>(k, m, row_len, &data));
        }

        let (k, m, row_len) = (5, 3, 64);
        let data = bytes(k * row_len);
        let encoder = StripEncoder::<Gf256>::new(k, m, row_len).unwrap();
        let mut single = vec![0u8; m * row_len];
        let mut scratch = EncodeScratch::new();
        encoder.encode_with_width(&data, &mut single, &mut scratch, row_len);
        for width in [1, 3, 17, 32] {
            let mut narrow = vec![0u8; m * row_len];
            encoder.encode_with_width(&data, &mut narrow, &mut scratch, width);
            assert_eq!(single, narrow);
        }
        assert_eq!(single, reference::<Gf256>(k, m, row_len, &data));
    }

    #[test]
    fn fused_and_padded_agree() {
        let (k, m, row_len) = (8, 8, 8);
        let data = bytes(k * row_len);
        let fused = StripEncoder::<Gf65536>::new(k, m, row_len).unwrap();
        assert!(fused.fused);
        let mut unfused = fused.clone();
        unfused.fused = false;
        let mut a = vec![0u8; m * row_len];
        let mut b = vec![0u8; m * row_len];
        fused.encode(&data, &mut a, &mut fused.scratch());
        unfused.encode(&data, &mut b, &mut unfused.scratch());
        assert_eq!(a, b);
    }
}
