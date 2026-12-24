> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things may break. Audit the code yourself, or with
> your own agent before using.

# `streaming-rs-codec`

Systematic Reed-Solomon erasure coding for Rust, covering **GF(256)** and
**GF(65536)** behind one unified API. Built for streaming transports: data
symbols go on the wire before any repair is computed, received symbols are
recorded cheaply as they arrive, and payload reconstruction is deferred until
`k` independent symbols are present.

The crate name is `streaming-rs-codec` with library import name `streaming_rs`.
It is `#![no_std]` + `alloc` when default features are disabled and enforces
`#![forbid(unsafe_code)]`.

## What it does

A codeword has `n = k + m` symbols: `k` systematic data symbols (`0..k`) and
`m` repair symbols (`k..n`), each `symbol_len` bytes. Any `k` distinct symbols
recover the original `k` data symbols when both peers select the same engine.

- **Systematic guarantee:** transmitted symbols `0..k` are always the input
  data verbatim (`tests/systematic.rs`).
- **Frozen wire compatibility:** repair bytes across all five engines match
  prior `srs 0.3.0` bit-for-bit (`tests/wire_fixtures.rs`).
- **Field & algebra delegation:** arithmetic and SIMD kernels come from `fgf`,
  Cauchy descriptors and closed-form inverses from `structmat`, additive
  transforms from `butterfly-fft`, and dense elimination from `gfm`.

## Fields and engines

Peers must agree on the engine; their coding matrices are unrelated.

| Field | Engine | Capacity (`k + m <=`) | Encode model | `symbol_len` |
| --- | --- | ---: | --- | --- |
| GF(256) | `StandardCauchy` | 256 | block-final | any |
| GF(256) | `GoodCauchy` | 255 | incremental or block-final | any |
| GF(256) | `Gf8Afft` | 256 | block-final | any |
| GF(65536) | `Tower` | 65535 | incremental only | even |
| GF(65536) | `Gf16Afft` | 65536 | block-final | even |

Every engine decodes both ways (streaming or block-final). `batch_encoder`
rejects `Tower` and `incremental_encoder` rejects the block-final engines with
`ConfigError::UnsupportedMode`.

### Choosing an engine

```rust
use streaming_rs::profile::{Engine, Field, Profile};

let explicit = Profile::resolve(Engine::Tower, 32, 4, 1024)?;
let derived = Profile::recommended(Field::Gf65536, 32, 4, 1024)?;
# Ok::<(), streaming_rs::error::ConfigError>(())
```

- For **GF(65536)**, `Profile::recommended` chooses `Tower` for small,
  low-redundancy blocks and `Gf16Afft` when `k + m > 256` or `3 * m >= k`.
- For **GF(256)**, `Profile::recommended` chooses `GoodCauchy` when
  `k + m <= 255` (keeping incremental encoding available) and `StandardCauchy`
  at `k + m == 256`. It deliberately never auto-recommends `Gf8Afft` because
  the erasure count `r` is unknown at encode time and the default optimizes for
  the common low-erasure receive path. Select `Engine::Gf8Afft` explicitly when
  the workload is encode-bound or routinely consumes most of the redundancy
  budget. See [`BENCHMARKS.md`](BENCHMARKS.md) for native measurements.

## Quick start

```rust
use streaming_rs::codec::{BatchDecoder, BatchEncoder, Decoder};
use streaming_rs::decode::{batch_decoder, decoder};
use streaming_rs::encode::batch_encoder;
use streaming_rs::profile::{Field, Profile};
use streaming_rs::transport::SymbolSink;

let profile = Profile::recommended(Field::Gf65536, 8, 4, 64)?;
let data = vec![0x42u8; 8 * 64];
let enc = batch_encoder(&profile)?;
let mut esc = enc.scratch();
let mut repairs = vec![0u8; 4 * 64];
enc.encode_into_with(&data, &mut repairs, &mut esc)?;

let rx: Vec<(usize, &[u8])> = (2..8)
    .map(|i| (i, &data[i * 64..(i + 1) * 64]))
    .chain((0..2).map(|j| (8 + j, &repairs[j * 64..(j + 1) * 64])))
    .collect();

let mut bdec = batch_decoder(&profile)?;
let mut bsc = bdec.scratch();
let mut out = vec![0u8; 8 * 64];
bdec.decode_into_with(&rx, &mut out, &mut bsc)?;
assert_eq!(out, data);

let mut sdec = decoder(&profile)?;
let mut ssc = Decoder::scratch(&sdec);
for &(idx, sym) in &rx {
    sdec.push(idx, sym)?;
}
sdec.finalize_into_with(&mut out, &mut ssc)?;
assert_eq!(out, data);
# Ok::<(), Box<dyn core::error::Error>>(())
```

## Public modules

There are zero root re-exports. Stable items live in:

- `error` — `ConfigError`, `EncodeError`, `DecodeError` (`#[non_exhaustive]`)
- `wire` — `Gf256`, `Gf65536`
- `profile` — `Field`, `Engine`, `Profile`, `Gf8Engine`, `Gf16Engine`,
  `recommended_gf8_engine`, `recommended_gf16_engine`
- `codec` — `Coded`, `IncrementalEncoder`, `BatchEncoder`, `BatchDecoder`,
  `Decoder`
- `transport` — `SymbolSink`, `PushOutcome`
- `encode` — `AnyIncrementalEncoder`, `AnyBatchEncoder`, `AnyEncodeScratch`,
  `incremental_encoder`, `batch_encoder`, concrete engine encoders
- `decode` — `AnyDecoder`, `AnyBatchDecoder`, `AnyDecodeScratch`,
  `AnyBatchDecodeScratch`, `decoder`, `batch_decoder`, `RecipeCache`,
  `PatternKey`, `RecoveryPath`, concrete engine decoders
- `internals` (`feature = "internals"`) — sole unstable facade; exempt from
  compatibility guarantees

## Features

- `default = ["std", "simd"]`
- `std` — enables global plan/locator caches and `std` support in dependencies
  (disabling builds `#![no_std]` + `alloc` with decoder-owned plans/tables)
- `simd` — runtime-dispatched vector kernels (implies `std`)
- `simd512` — opt-in 512-bit vector tiers where supported (implies `simd`)
- `internals` — empty feature enabling `streaming_rs::internals` only (zero
  upstream `internals` features)

## License & MSRV

MIT License — see [`LICENSE`](LICENSE). Rust `1.93` or newer, edition `2024`.
