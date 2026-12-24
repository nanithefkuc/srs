//! Reconstruction-recipe cache.

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::recipe::{RecipeKey, ReconstructionRecipe};

/// Fixed-capacity LRU cache for GF(256) streaming reconstruction recipes.
///
/// The cache key includes `(engine, k, m, pattern)` so one cache can safely be
/// shared across decoder configurations and Cauchy constructions.
pub struct RecipeCache {
    pub(crate) capacity: usize,
    pub(crate) entries: Vec<(RecipeKey, Arc<ReconstructionRecipe>)>,
    pub(crate) last: Option<(RecipeKey, Arc<ReconstructionRecipe>)>,
    pub(crate) hits: usize,
    pub(crate) misses: usize,
}

impl RecipeCache {
    /// Create an LRU cache that stores up to `capacity` recipes.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Vec::new(),
            last: None,
            hits: 0,
            misses: 0,
        }
    }

    /// Number of recipes currently cached.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache contains no recipes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of cache hits since construction.
    #[must_use]
    pub const fn hits(&self) -> usize {
        self.hits
    }

    /// Number of cache misses since construction.
    #[must_use]
    pub const fn misses(&self) -> usize {
        self.misses
    }

    /// Estimated bytes allocated for cached recipe payloads.
    #[must_use]
    pub fn recipe_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|(_, recipe)| recipe.allocated_bytes())
            .sum()
    }

    pub(crate) fn get(&mut self, key: RecipeKey) -> Option<Arc<ReconstructionRecipe>> {
        if let Some((last_key, last_recipe)) = &self.last
            && *last_key == key
        {
            self.hits += 1;
            return Some(Arc::clone(last_recipe));
        }
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        self.hits += 1;
        let entry = self.entries.remove(pos);
        let recipe = Arc::clone(&entry.1);
        self.last = Some((entry.0, Arc::clone(&entry.1)));
        self.entries.insert(0, entry);
        Some(recipe)
    }

    pub(crate) fn insert(&mut self, key: RecipeKey, recipe: Arc<ReconstructionRecipe>) {
        self.misses += 1;
        if self.capacity == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        self.last = Some((key, Arc::clone(&recipe)));
        self.entries.insert(0, (key, recipe));
        if self.entries.len() > self.capacity {
            self.entries.pop();
        }
    }
}
