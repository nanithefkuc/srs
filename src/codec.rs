//! Unified field-agnostic codec trait family.
//!
//! Concrete engines stay separate types, but all share one surface:
//!
//! - [`Coded`] — dimension accessors (`k`, `m`, `n`, `symbol_len`);
//! - [`IncrementalEncoder`] — data sendable immediately, per-source repair
//!   updates (GF(256) Good Cauchy, GF(65536) Tower);
//! - [`BatchEncoder`] — block-final encode with reusable scratch;
//! - [`BatchDecoder`] — block-final decode from exactly `k` indexed symbols;
//! - [`Decoder`] — reusable payload-deferred streaming decode.

use crate::error::{DecodeError, EncodeError};
use crate::transport::{PushOutcome, SymbolSink};

/// Dimension accessors shared by every codec.
pub trait Coded {
    /// Number of data symbols `k`.
    fn k(&self) -> usize;
    /// Number of repair symbols `m`.
    fn m(&self) -> usize;
    /// Per-symbol byte length.
    fn symbol_len(&self) -> usize;
    /// Codeword length `n = k + m`.
    fn n(&self) -> usize {
        self.k() + self.m()
    }
}

/// Incremental (streaming) encoder: data symbols are sendable immediately and
/// each source arrival updates every repair. Implemented by GF(256) Good
/// Cauchy and GF(65536) Tower.
pub trait IncrementalEncoder: Coded {
    /// Add one data symbol's contribution to every repair.
    fn feed(&mut self, index: usize, data: &[u8]) -> Result<(), EncodeError>;
    /// Borrow a finished repair symbol (`index` in `0..m`).
    fn repair(&self, index: usize) -> Result<&[u8], EncodeError>;
    /// Number of distinct data symbols fed so far.
    fn fed_count(&self) -> usize;
    /// Clear fed state for reuse, retaining allocations.
    fn reset(&mut self);
}

/// Block-final encoder: all data present, compute every repair. A reusable
/// [`Scratch`](BatchEncoder::Scratch) enables zero-alloc steady state.
pub trait BatchEncoder: Coded {
    /// Reusable, caller-owned encode workspace (`()` where none is needed).
    type Scratch;
    /// Allocate a scratch sized for this codec.
    fn scratch(&self) -> Self::Scratch;
    /// Encode `data` (`k * symbol_len`) into `repairs` (`m * symbol_len`),
    /// using a throwaway scratch.
    fn encode_into(&self, data: &[u8], repairs: &mut [u8]) -> Result<(), EncodeError>;
    /// Zero-alloc steady state: the caller owns and reuses `scratch`.
    fn encode_into_with(
        &self,
        data: &[u8],
        repairs: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), EncodeError>;
}

/// Block-final decoder: exactly `k` indexed symbols are submitted together and
/// the `k` systematic symbols are reconstructed into caller-owned memory.
///
/// Implementations retain no per-block receipt state. A reusable
/// [`Scratch`](BatchDecoder::Scratch) keeps steady-state decoding
/// allocation-free.
pub trait BatchDecoder: Coded {
    /// Reusable, caller-owned decode workspace.
    type Scratch;
    /// Allocate scratch sized for this codec.
    fn scratch(&self) -> Self::Scratch;
    /// Decode into `out` using a throwaway scratch.
    fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError>;
    /// Zero-allocation steady state with caller-owned scratch and output.
    fn decode_into_with(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError>;
}

/// Lazy, payload-deferred streaming decoder. `push`/`is_complete`/`finalize`
/// come from [`SymbolSink`]; this trait adds progress accessors and the
/// canonical reconstruct-into-buffer methods with a reusable scratch.
pub trait Decoder: Coded + SymbolSink {
    /// Reusable, caller-owned decode workspace (recipe cache or transform
    /// scratch).
    type Scratch;
    /// Allocate a scratch sized for this codec.
    fn scratch(&self) -> Self::Scratch;
    /// Distinct independent symbols received (capped by `k` at completion).
    fn rank(&self) -> usize;
    /// Total symbols received, including duplicates/dependents.
    fn received(&self) -> usize;
    /// Clear receipt state for another block while retaining allocations.
    fn reset(&mut self);
    /// Reconstruct `k * symbol_len` bytes into `out`, using a throwaway
    /// scratch. Non-consuming; the decoder remains usable.
    fn finalize_into(&mut self, out: &mut [u8]) -> Result<(), DecodeError>;
    /// Zero-alloc steady state: the caller owns and reuses `scratch`.
    fn finalize_into_with(
        &mut self,
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError>;
}

impl<T: Decoder> BatchDecoder for T {
    type Scratch = T::Scratch;

    fn scratch(&self) -> Self::Scratch {
        Decoder::scratch(self)
    }

    fn decode_into(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
    ) -> Result<(), DecodeError> {
        let mut scratch = Decoder::scratch(self);
        <Self as BatchDecoder>::decode_into_with(self, symbols, out, &mut scratch)
    }

    fn decode_into_with(
        &mut self,
        symbols: &[(usize, &[u8])],
        out: &mut [u8],
        scratch: &mut Self::Scratch,
    ) -> Result<(), DecodeError> {
        if symbols.len() != self.k() {
            return Err(DecodeError::WrongCount {
                expected: self.k(),
                got: symbols.len(),
            });
        }
        self.reset();
        for &(index, payload) in symbols {
            if self.push(index, payload)? == PushOutcome::Dependent {
                return Err(DecodeError::DuplicateIndex { index });
            }
        }
        self.finalize_into_with(out, scratch)
    }
}
