//! Systematic Reed-Solomon erasure coding for streaming transports.
//!
//! `streaming-rs-codec` provides systematic erasure coding and a lazy,
//! payload-deferred streaming decoder over GF(256) and GF(65536). Received
//! symbols are recorded as they arrive and payload reconstruction is deferred
//! until `k` independent symbols are available.
//!
//! Field arithmetic comes from `fgf`, structured Cauchy matrices and
//! closed-form inverses from `structmat`, additive transforms from
//! `butterfly-fft`, and dense linear algebra from `gfm`. This crate owns the
//! wire format, codec shells, RS-specific additive-FFT algorithms, and erasure
//! recipes.
//!
//! # The systematic guarantee
//!
//! **For every engine and every geometry, transmitted symbols `0..k` are the
//! input data verbatim.** A receiver that loses nothing performs no field
//! arithmetic, and a receiver that loses `r` data symbols reconstructs only
//! those `r` symbols. `tests/systematic.rs` verifies this across all five
//! engines.
//!
//! # Coding profiles
//!
//! Peers must agree on the engine: their coding matrices are unrelated, so a
//! codeword is only meaningful to the engine that produced it.
//! [`profile::Profile::recommended`] derives a deterministic choice from
//! `(field, k, m)`.
//!
//! | field | engine | capacity `k + m` | encode | `symbol_len` |
//! |---|---|--:|---|---|
//! | GF(256) | [`profile::Engine::GoodCauchy`] | 255 | incremental or block-final | any |
//! | GF(256) | [`profile::Engine::StandardCauchy`] | 256 | block-final | any |
//! | GF(256) | [`profile::Engine::Gf8Afft`] | 256 | block-final | any |
//! | GF(65536) | [`profile::Engine::Tower`] | 65535 | incremental only | even |
//! | GF(65536) | [`profile::Engine::Gf16Afft`] | 65536 | block-final | even |
//!
//! Every engine decodes both ways (streaming or block-final); the column is the
//! encode model. [`encode::batch_encoder`] rejects [`profile::Engine::Tower`]
//! and [`encode::incremental_encoder`] rejects the block-final engines, both
//! with [`error::ConfigError::UnsupportedMode`].
//!
//! The even-length requirement belongs to the field rather than the transform:
//! GF(65536) wire elements are two interleaved little-endian bytes.
//!
//! [`profile::Engine::Gf8Afft`] is never auto-recommended; see
//! [`profile::recommended_gf8_engine`] for the decision rationale and
//! `BENCHMARKS.md` for native measurements.
//!
//! # Features
//!
//! - `std` (default) — enables standard-library support, process-global
//!   transform-plan caches, and systematic-locator caches. Disabling yields a
//!   `#![no_std]` + `alloc` build where decoders own their plans and tables.
//! - `simd` (default) — enables runtime-dispatched vector kernels (implies
//!   `std`). Disabling leaves portable scalar backends; output bytes are
//!   identical.
//! - `simd512` — enables opt-in 512-bit vector tiers where supported (implies
//!   `simd`).
//! - `internals` — exposes unstable implementation wrappers inside
//!   [`internals`] only; exempt from compatibility guarantees and activates no
//!   upstream `internals` features.
//!
//! # Public modules
//!
//! All stable items live in a single canonical module with zero root
//! re-exports: [`error`], [`wire`], [`profile`], [`codec`], [`transport`],
//! [`encode`], and [`decode`].
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]

extern crate alloc;

pub mod codec;
pub mod decode;
pub mod encode;
pub mod error;
#[cfg(feature = "internals")]
pub mod internals;
pub mod profile;
pub mod transport;
pub mod wire;

mod afft;
mod batch;
mod matrices;
mod payload;
mod streaming_decoder;
mod streaming_encoder;
mod tower;
