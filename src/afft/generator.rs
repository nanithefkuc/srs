//! Generator rows for targeted additive-FFT recovery.

use butterfly_fft::transform::TransformPlan;
use fgf::Elem;

use super::Field;
use super::locator::ErasureLocator;
use super::tables::LogExpTables;

/// Coefficients expressing the evaluation at `point` as a linear combination of
/// the systematic points `0..row.len()`.
pub(super) fn generator_row<F: Field>(
    plan: &TransformPlan<F>,
    locator: &ErasureLocator<F>,
    tables: &LogExpTables<F>,
    point: usize,
    row: &mut [Elem<F>],
) {
    assert_eq!(locator.size(), plan.size(), "locator covers another domain");
    assert!(point < plan.size(), "evaluation point out of range");
    assert!(
        row.len() <= point,
        "the evaluation point must lie outside the systematic prefix"
    );
    let modulus = tables.order();
    let numerator = tables.log(locator.values()[point]);
    for (data, coefficient) in row.iter_mut().enumerate() {
        let difference = tables.log(plan.point_element(point ^ data));
        let derivative = tables.log(locator.derivatives()[data]);
        let exponent = (numerator + 2 * modulus - difference - derivative) % modulus;
        *coefficient = tables.exp(exponent);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use fgf::FieldBuffer;

    use super::*;
    use crate::afft::tables::LogExpHandle;
    use crate::wire::{Gf256, Gf65536};

    #[test]
    fn generator_rows_reproduce_systematic_encoding() {
        let tables_handle = LogExpHandle::<Gf65536>::load();
        let tables = tables_handle.get();
        for (log_size, systematic) in [(3usize, 5usize), (4, 9), (5, 20), (6, 33)] {
            let size = 1usize << log_size;
            let plan = TransformPlan::<Gf65536>::new(size);
            let known: alloc::vec::Vec<bool> = (0..size).map(|i| i >= systematic).collect();
            let locator = ErasureLocator::new(&plan, &known, tables);

            let mut evaluations = vec![Elem::<Gf65536>::ZERO; size];
            for (index, slot) in evaluations[..systematic].iter_mut().enumerate() {
                let seed = u16::try_from(index).expect("small index");
                *slot = Gf65536::decode(&seed.wrapping_mul(7_919).wrapping_add(3).to_le_bytes());
            }
            plan.forward(&mut evaluations);
            let data = evaluations[..systematic].to_vec();

            let mut row = vec![Elem::<Gf65536>::ZERO; systematic];
            for (point, &expected) in evaluations.iter().enumerate().skip(systematic) {
                generator_row(&plan, &locator, tables, point, &mut row);
                let combined = row
                    .iter()
                    .zip(data.iter())
                    .fold(Elem::<Gf65536>::ZERO, |acc, (&coeff, &value)| {
                        acc.add(coeff.mul(value))
                    });
                assert_eq!(combined, expected, "point {point} of {size}");
            }
        }
    }

    #[test]
    fn generator_rows_work_over_gf256() {
        let tables_handle = LogExpHandle::<Gf256>::load();
        let tables = tables_handle.get();
        let plan = TransformPlan::<Gf256>::new(8);
        let known: alloc::vec::Vec<bool> = (0..8).map(|i| i >= 5).collect();
        let locator = ErasureLocator::new(&plan, &known, tables);
        let mut row = vec![Elem::<Gf256>::ZERO; 5];
        for point in 5..8 {
            generator_row(&plan, &locator, tables, point, &mut row);
            assert!(row.iter().all(|c| !c.is_zero()));
        }
    }
}
