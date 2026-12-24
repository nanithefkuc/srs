//! Reusable `gfm` adapter for targeted additive-FFT recovery.

use fgf::Elem;
use gfm::dense::{Matrix, Ple};

use super::Field;

/// Fixed-capacity square inversion workspace.
#[derive(Debug)]
pub(super) struct TargetedInverse<F: Field> {
    order: usize,
    ple: Option<Ple<F>>,
    inverse: Option<Matrix<F>>,
}

impl<F: Field> TargetedInverse<F> {
    pub(super) fn new(order: usize) -> Self {
        let (ple, inverse) = if order == 0 {
            (None, None)
        } else {
            let identity = Matrix::<F>::identity(order).expect("targeted geometry is validated");
            (
                Some(Ple::decompose(identity)),
                Some(Matrix::zeros(order, order).expect("targeted geometry is validated")),
            )
        };
        Self {
            order,
            ple,
            inverse,
        }
    }

    pub(super) fn invert_into(
        &mut self,
        system: &[Elem<F>],
        size: usize,
        output: &mut [Elem<F>],
    ) -> bool {
        assert!(
            size > 0 && size <= self.order,
            "targeted system exceeds capacity"
        );
        assert!(system.len() >= size * size, "targeted system is too small");
        assert_eq!(
            output.len(),
            size * size,
            "targeted inverse has the wrong size"
        );

        let ple = self
            .ple
            .as_mut()
            .expect("positive capacity has a decomposition");
        ple.redecompose(|matrix| {
            for row in 0..size {
                for column in 0..size {
                    matrix.set(row, column, system[row * size + column]);
                }
            }
            for diagonal in size..self.order {
                matrix.set(diagonal, diagonal, Elem::<F>::ONE);
            }
        });
        if ple.rank() != self.order {
            return false;
        }

        let inverse = self
            .inverse
            .as_mut()
            .expect("positive capacity has inverse storage");
        ple.inverse_into(inverse)
            .expect("the rank check established invertibility");
        for row in 0..size {
            for column in 0..size {
                output[row * size + column] = inverse.get(row, column);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use fgf::FieldBuffer;

    use super::*;
    use crate::wire::Gf65536;

    #[test]
    fn inverse_times_matrix_is_identity_and_singular_preserves_output() {
        let mut solver = TargetedInverse::<Gf65536>::new(4);
        let mut state = 0x9e37_79b9u32;
        for size in 1..=4 {
            let mut matrix = vec![Elem::<Gf65536>::ZERO; size * size];
            loop {
                for entry in &mut matrix {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *entry = Gf65536::decode(&state.to_le_bytes()[1..3]);
                }
                let mut inverse = vec![Elem::<Gf65536>::ZERO; size * size];
                if !solver.invert_into(&matrix, size, &mut inverse) {
                    continue;
                }
                for row in 0..size {
                    for col in 0..size {
                        let actual = (0..size).fold(Elem::<Gf65536>::ZERO, |acc, idx| {
                            acc.add(matrix[row * size + idx].mul(inverse[idx * size + col]))
                        });
                        let expected = if row == col {
                            Elem::<Gf65536>::ONE
                        } else {
                            Elem::<Gf65536>::ZERO
                        };
                        assert_eq!(actual, expected);
                    }
                }
                break;
            }
        }

        let e = |raw: u16| Gf65536::decode(&raw.to_le_bytes());
        let singular = [e(1), e(2), e(3), e(4), e(8), e(12), e(5), e(10), e(15)];
        let mut out = vec![Elem::<Gf65536>::ONE; 9];
        assert!(!solver.invert_into(&singular, 3, &mut out));
        assert_eq!(out, vec![Elem::<Gf65536>::ONE; 9]);
    }
}
