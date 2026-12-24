//! Recipe types for decoder memoization and reconstruction.

use alloc::vec::Vec;

use fgf::Elem;

use super::pattern::PatternKey;
use crate::profile::Engine;
use crate::wire::Gf256;

/// Key used by [`super::cache::RecipeCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecipeKey {
    /// Number of data symbols the recipe was built for.
    pub k: usize,
    /// Number of repair symbols the recipe was built for.
    pub m: usize,
    /// Coding engine that produced the coefficients.
    pub engine: Engine,
    /// 256-bit receipt pattern the recipe reconstructs from.
    pub pattern: PatternKey,
}

/// A decoded reconstruction plan for a single erasure pattern.
#[derive(Clone)]
pub struct ReconstructionRecipe {
    /// Ascending data indices to rebuild; its length is the erasure count `r`.
    pub missing_data: Vec<usize>,
    /// Ascending data indices received verbatim, copied straight to the output.
    pub present_data: Vec<usize>,
    /// One entry per contributing symbol: every received repair, then every
    /// present data symbol whose contribution must be cancelled.
    pub source_terms: Vec<SourceTerm>,
}

/// One received symbol and its coefficients for every missing output.
#[derive(Clone)]
pub struct SourceTerm {
    /// Codeword index in the decoder payload buffer.
    pub source_idx: usize,
    /// Coefficient bytes in the same order as `ReconstructionRecipe::missing_data`.
    pub coefficients: Vec<Elem<Gf256>>,
}

impl ReconstructionRecipe {
    /// Heap bytes this recipe holds, counting reserved capacity.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self.missing_data.capacity() * core::mem::size_of::<usize>()
            + self.present_data.capacity() * core::mem::size_of::<usize>()
            + self.source_terms.capacity() * core::mem::size_of::<SourceTerm>()
            + self
                .source_terms
                .iter()
                .map(|term| term.coefficients.capacity() * core::mem::size_of::<Elem<Gf256>>())
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use alloc::vec;

    use super::*;
    use crate::streaming_decoder::cache::RecipeCache;

    fn synthetic_recipe(k: usize, r: usize) -> Arc<ReconstructionRecipe> {
        Arc::new(ReconstructionRecipe {
            missing_data: (0..r).collect(),
            present_data: (r..k).collect(),
            source_terms: (0..k)
                .map(|source_idx| SourceTerm {
                    source_idx,
                    coefficients: vec![Elem::<Gf256>::from_raw(0x53); r],
                })
                .collect(),
        })
    }

    #[test]
    fn cache_hits_and_eviction_behave() {
        let mut key_a = RecipeKey {
            k: 4,
            m: 3,
            engine: Engine::GoodCauchy,
            pattern: PatternKey::empty(),
        };
        key_a.pattern.set(0);
        let mut key_b = key_a;
        key_b.pattern = PatternKey::empty();
        key_b.pattern.set(1);

        let recipe_a = synthetic_recipe(4, 2);
        let recipe_b = synthetic_recipe(4, 1);
        let mut cache = RecipeCache::new(2);
        assert!(cache.is_empty());
        cache.insert(key_a, Arc::clone(&recipe_a));
        cache.insert(key_b, Arc::clone(&recipe_b));
        assert_eq!(cache.len(), 2);

        for _ in 0..3 {
            assert!(Arc::ptr_eq(&cache.get(key_b).unwrap(), &recipe_b));
        }
        assert!(Arc::ptr_eq(&cache.get(key_a).unwrap(), &recipe_a));
        assert!(Arc::ptr_eq(&cache.get(key_a).unwrap(), &recipe_a));
        let mut key_c = key_a;
        key_c.pattern.set(2);
        assert!(cache.get(key_c).is_none());
        assert_eq!(cache.hits(), 5);

        let mut zero = RecipeCache::new(0);
        zero.insert(key_a, recipe_a);
        assert!(zero.is_empty());
    }

    #[test]
    fn recipe_memory_stays_bounded() {
        let (k, r) = (128, 64);
        let mut cache = RecipeCache::new(1);
        cache.insert(
            RecipeKey {
                k,
                m: 64,
                engine: Engine::GoodCauchy,
                pattern: PatternKey::empty(),
            },
            synthetic_recipe(k, r),
        );
        const SCALE_TABLE_BYTES: usize = 1 + 16 + 16;
        let embedded_table_bytes = k * r * SCALE_TABLE_BYTES;
        assert_eq!(cache.recipe_bytes(), 13_384);
        assert!(cache.recipe_bytes() * 20 < embedded_table_bytes);
    }
}
