# AGENTS.md — `streaming-rs-codec`

Contributor contract for `streaming-rs-codec` (`[lib] name = "streaming_rs"`).

## Crate Purpose & Closed Module Surface (`A1`)

Systematic Reed-Solomon erasure coding for streaming transports over GF(256) and
GF(65536), `#![no_std]` + `alloc` by default without `std`, and
`#![forbid(unsafe_code)]`.

Zero root re-exports. Flat `src/<mod>.rs` layout (no `mod.rs`).

| Module | Contents |
| --- | --- |
| `error` | `ConfigError`, `EncodeError`, `DecodeError` (`#[non_exhaustive]`, `core::error::Error`) |
| `wire` | `Gf256` (`FiniteField<2, 8, Polynomial<AES>>`), `Gf65536` (`FiniteField<2, 16, Extension<Rijndael16, 2>>`) |
| `profile` | `Field`, `Engine`, `Profile`, `Gf8Engine`, `Gf16Engine`, `recommended_gf8_engine`, `recommended_gf16_engine` |
| `codec` | `Coded`, `IncrementalEncoder`, `BatchEncoder`, `BatchDecoder`, `Decoder` |
| `transport` | `SymbolSink`, `PushOutcome` |
| `encode` | `AnyIncrementalEncoder`, `AnyBatchEncoder`, `AnyEncodeScratch`, `incremental_encoder`, `batch_encoder`, concrete engine encoders |
| `decode` | `AnyDecoder`, `AnyBatchDecoder`, `AnyDecodeScratch`, `AnyBatchDecodeScratch`, `decoder`, `batch_decoder`, `RecipeCache`, `PatternKey`, `RecoveryPath`, concrete engine decoders |
| `internals` | `#[cfg(feature = "internals")]` sole unstable facade (`src/internals.rs`) |

## Error Table

- `ConfigError`: `ZeroDimension`, `TooManySymbols { cap }`, `ZeroSymbolLen`, `OddSymbolLen`, `UnsupportedMode { engine }`.
- `EncodeError`: `WrongInputLen`, `IndexOutOfRange`, `WrongPayloadLen`, `DuplicateData`, `WrongOutputLen`, `ScratchMismatch`.
- `DecodeError`: `WrongCount`, `IndexOutOfRange`, `DuplicateIndex`, `UnexpectedIndex`, `WrongPayloadLen`, `TooManySymbols`, `InsufficientRank`, `WrongOutputLen`, `ScratchMismatch`.

## Feature Matrix

| Feature | Activates |
| --- | --- |
| `default` | `std`, `simd` |
| `std` | `fgf/std`, `butterfly-fft/std`, `gfm/std`, `structmat/std`; enables global transform-plan and systematic-locator caches |
| `simd` | `std`, `fgf/simd`, `butterfly-fft/simd`, `gfm/simd` |
| `simd512` | `simd`, `fgf/simd512`, `butterfly-fft/simd512`, `gfm/simd512` |
| `internals` | empty (`[]`); activates no upstream `internals` features |

## Domain Invariants

- **Frozen wire format (`X7`).** `tests/wire_fixtures.rs` pins exact repair
  bytes from `srs 0.3.0` for all 5 engines. Never edit a fixture vector.
- **Frozen field bases.** `tests/field_basis.rs` pins `Gf256` (`0x11B`, gen
  `0x03`) and `Gf65536` (`t^2 + t + 0x20`, gen `0x0108`, `[a, b]` LE).
- **Systematic guarantee.** Symbols `0..k` are transmitted verbatim
  (`tests/systematic.rs`).
- **Recommendation boundary.** `recommended_gf16_engine` uses
  `m.saturating_mul(3) >= k` (not `m >= k / 3`) and `k.saturating_add(m) > 256`.
  `Profile::resolve` uses `k.checked_add(m)`. `recommended_gf8_engine` never
  returns `Afft`.
- **Zero-alloc steady state.** Warm repeated patterns allocate nothing across
  all 5 engines; unseen patterns allocate nothing with max-prepared scratch on
  Cauchy batch, Tower, and AFFT (`tests/zero_alloc.rs`). Cold `RecipeCache`
  insertion on GF(256) streaming decoders allocates the cached recipe entry.
- **Algebra delegation (`X4`).** Use `fgf::ops::batch_invert_assign_scratch`,
  `structmat::Cauchy` / `cauchy_inverse_coefficients_into_scratch`,
  `butterfly_fft::transform::TransformPlan`, and `gfm::dense::Ple`.
- **No `unsafe` in `src/`, `benches/`, or `examples/`.** See `UNSAFE.md`.
- **No timings in prose or docs (`B5`).** Keep measurements in `BENCHMARKS.md`.

## Build & Validation (remote compute nodes only)

```sh
just doctor
just test
just test tiers-strict
just validate lint
just validate deps
just validate doc
just validate features
just validate msrv
just validate cross
just validate api
just validate coverage
just validate package
```

MSRV `1.93`, edition `2024`.
