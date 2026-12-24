# Benchmarks

## How to Read These Results
- Host order: `Intel Core i7-12700K (Golden Cove) / Intel Core i5-1135G7 (Willow Cove) / ARMv9-A` (`-` means not measured).
- Direction: higher throughput (`GiB/s`) is better.
- Geometry & byte accounting: systematic RS `(k, m)` encoding `k * symbol_len` source bytes (`symbol_len = 1400 B` in `benches/codec.rs` and `GF(2^8)` competitors; `symbol_len = 1024 B` in `GF(2^16)` competitors) and decoding `r` erased source symbols from `k` surviving symbols.
- Aggregation: 3-round medians under `etale-bench` (`precision`, `RAYON_NUM_THREADS=1`, `setarch -R`, pinned to `ETALE_CORE`, `--warm-up-time 0.5 --measurement-time 1.5 --sample-size 30`).
- Zero hostnames or SSH aliases appear here (`U2`).

## Hosts & Provenance

| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | `v3_gfni_crypto` | Linux x86_64 | `rustc 1.100.1` | `0.1.0` (`v0`) |
| Intel Core i5-1135G7 | Willow Cove | `v4x` | Linux x86_64 | `rustc 1.100.1` | `0.1.0` (`v0`) |
| ARMv9-A | - | - | - | - | - |

## Encode Throughput (`benches/codec.rs`, `symbol_len = 1400 B`, Native Best Tier)

| Field | Geometry (`k/m`) | `StandardCauchy` (`GiB/s`) | `GoodCauchy` (`GiB/s`) | `Gf8Afft` (`GiB/s`) | `Tower` (`GiB/s`) | `Gf16Afft` (`GiB/s`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `GF(2^8)` | `16/8` | 10.386 / 7.396 / - | 10.262 / 7.070 / - | 11.490 / 4.529 / - | - | - |
| `GF(2^8)` | `64/32` | 2.800 / 2.057 / - | 2.792 / 2.044 / - | 8.383 / 3.598 / - | - | - |
| `GF(2^8)` | `160/80` | 1.141 / 0.796 / - | 1.126 / 0.796 / - | 4.584 / 2.642 / - | - | - |
| `GF(2^16)` | `64/32` | - | - | - | 1.294 / 0.772 / - | 6.611 / 3.221 / - [^u_g16e64] |
| `GF(2^16)` | `128/64` | - | - | - | 0.592 / 0.369 / - | 6.099 / 3.127 / - |
| `GF(2^16)` | `256/128` | - | - | - | 0.297 / 0.185 / - | 5.539 / 2.794 / - |

[^u_g16e64]: Golden Cove spread `> 5.0%`; see **Unstable Cells**.

## Decode Throughput (`benches/codec.rs`, `symbol_len = 1400 B`, Native Best Tier)

### `GF(2^8)`

| Geometry (`k/m`) | Erasures `r` | `StandardCauchy` (`GiB/s`) | `GoodCauchy` (`GiB/s`) | `Gf8Afft` (`GiB/s`) |
| --- | ---: | ---: | ---: | ---: |
| `16/8` | 1 | 22.759 / 13.840 / - | 22.851 / 13.938 / - | 26.009 / 14.861 / - [^u_w] |
| `16/8` | 4 | 14.132 / 9.357 / - | 14.302 / 9.421 / - | 10.386 / 6.708 / - [^u_g] |
| `16/8` | 8 | 8.776 / 6.126 / - | 8.794 / 6.009 / - | 6.038 / 4.140 / - |
| `64/32` | 1 | 24.919 / 15.176 / - | 24.828 / 15.178 / - | 23.818 / 14.912 / - |
| `64/32` | 4 | 14.708 / 10.362 / - | 14.864 / 10.308 / - | 11.572 / 7.494 / - |
| `64/32` | 16 | 4.886 / 3.624 / - | 4.884 / 3.601 / - | 3.532 / 2.333 / - [^u_both] |
| `64/32` | 32 | 2.616 / 1.939 / - | 2.612 / 1.922 / - | 2.344 / 1.388 / - |
| `160/80` | 1 | 26.245 / 15.594 / - | 26.222 / 15.595 / - | 23.553 / 14.982 / - [^u_g] |
| `160/80` | 4 | 15.310 / 10.432 / - | 15.345 / 10.436 / - | 11.046 / 8.153 / - |
| `160/80` | 40 | 2.194 / 1.518 / - | 2.178 / 1.516 / - | 2.591 / 1.513 / - [^u_g] |
| `160/80` | 80 | 1.111 / 0.774 / - | 1.110 / 0.772 / - | 2.418 / 1.398 / - [^u_g] |

### `GF(2^16)`

| Geometry (`k/m`) | Erasures `r` | `Tower` (`GiB/s`) | `Gf16Afft` (`GiB/s`) |
| --- | ---: | ---: | ---: |
| `64/32` | 1 | 11.235 / 6.723 / - | 21.337 / 11.459 / - |
| `64/32` | 4 | 3.491 / 2.143 / - | 8.383 / 4.734 / - |
| `64/32` | 16 | 0.917 / 0.575 / - | 2.381 / 1.405 / - |
| `64/32` | 32 | 0.448 / 0.283 / - | 2.248 / 1.315 / - |
| `128/64` | 1 | 11.092 / 6.810 / - | 22.060 / 12.162 / - |
| `128/64` | 4 | 3.482 / 2.153 / - | 8.384 / 4.670 / - [^u_w] |
| `128/64` | 32 | 0.463 / 0.293 / - | 2.111 / 1.263 / - |
| `128/64` | 64 | 0.224 / 0.141 / - | 1.987 / 1.163 / - |
| `256/128` | 1 | 10.588 / 6.666 / - | 21.640 / 12.390 / - |
| `256/128` | 4 | 3.440 / 2.150 / - | 8.418 / 4.898 / - |
| `256/128` | 64 | 0.233 / 0.146 / - | 1.681 / 1.106 / - |
| `256/128` | 128 | 0.113 / 0.071 / - | 1.579 / 1.035 / - |

[^u_g]: Golden Cove spread `> 5.0%`; see **Unstable Cells**.
[^u_w]: Willow Cove spread `> 5.0%`; see **Unstable Cells**.
[^u_both]: Spread `> 5.0%` on both Golden Cove and Willow Cove; see **Unstable Cells**.

## Competitor Matrix (`benches/competitors.rs`, Native Best Tier)

Non-copyleft in-process baselines (`dev-dependencies` only):
`grs-codec 0.1.0` (`MIT`),
`reed-solomon-erasure 6.0.0` (`MIT`, `simd-accel`),
`reed-solomon-turbo 0.1.2` (`MIT OR Apache-2.0`), and
`reed-solomon-simd 3.1.0` (`MIT AND BSD-3-Clause`).

### `GF(2^8)` (`k = 64, m = 32, symbol_len = 1400 B, r = 8`)

| Implementation | Encode (`GiB/s`) | Decode (`GiB/s`) |
| --- | ---: | ---: |
| `GoodCauchy` | 2.780 / 2.039 / - | 8.937 / 6.434 / - |
| `Gf8Afft` | 8.336 / 3.623 / - | 6.158 / 4.186 / - |
| `grs-codec 0.1.0` | 7.789 / 3.984 / - | 11.253 / 7.924 / - |
| `reed-solomon-erasure 6.0.0` | 1.151 / 0.604 / - | 4.247 / 2.564 / - |
| `reed-solomon-turbo 0.1.2` | 11.633 / 3.860 / - [^u_w] | 8.658 / 14.564 / - |

### `GF(2^16)` (`k = 64, m = 32, symbol_len = 1024 B, r = 8`)

| Implementation | Encode (`GiB/s`) | Decode (`GiB/s`) |
| --- | ---: | ---: |
| `Gf16Afft` | 7.625 / 6.049 / - | 5.802 / 3.441 / - [^u_w] |
| `grs-codec 0.1.0` | 7.649 / 6.772 / - [^u_w] | - |
| `reed-solomon-simd 3.1.0` (Leopard) | 6.131 / 4.346 / - [^u_w] | 0.371 / 0.206 / - |
| `reed-solomon-erasure 6.0.0` | 0.089 / 0.042 / - | 0.356 / 0.176 / - |

## Unstable Cells

Cells with `> 5.0%` 3-round `(max - min) / median` spread:

| Host | Benchmark | 3-Round Spread |
| --- | --- | ---: |
| Intel Core i7-12700K (Golden Cove) | `gf256_decode/Gf8Afft/k16_m8_r4` | 5.72% |
| Intel Core i7-12700K (Golden Cove) | `gf256_decode/Gf8Afft/k64_m32_r16` | 12.23% |
| Intel Core i7-12700K (Golden Cove) | `gf256_decode/Gf8Afft/k160_m80_r1` | 5.54% |
| Intel Core i7-12700K (Golden Cove) | `gf256_decode/Gf8Afft/k160_m80_r40` | 8.35% |
| Intel Core i7-12700K (Golden Cove) | `gf256_decode/Gf8Afft/k160_m80_r80` | 7.85% |
| Intel Core i7-12700K (Golden Cove) | `gf65536_encode/Gf16Afft/k64_m32` | 7.34% |
| Intel Core i5-1135G7 (Willow Cove) | `gf256_decode/Gf8Afft/k16_m8_r1` | 5.23% |
| Intel Core i5-1135G7 (Willow Cove) | `gf256_decode/Gf8Afft/k64_m32_r16` | 8.43% |
| Intel Core i5-1135G7 (Willow Cove) | `gf65536_decode/Gf16Afft/k128_m64_r4` | 5.40% |
| Intel Core i5-1135G7 (Willow Cove) | `competitors_gf256_encode_k64_m32_s1400/reed_solomon_turbo` | 7.18% |
| Intel Core i5-1135G7 (Willow Cove) | `competitors_gf16_encode_k64_m32_s1024/grs_codec` | 13.00% |
| Intel Core i5-1135G7 (Willow Cove) | `competitors_gf16_encode_k64_m32_s1024/reed_solomon_simd_leopard` | 7.43% |
| Intel Core i5-1135G7 (Willow Cove) | `competitors_gf16_decode_k64_m32_r8_s1024/gf16_afft` | 6.48% |

All Golden Cove competitor cells had `<= 1.02%` spread.

## Caveats & Measurement Details

- `STREAMING_RS_REQUIRE_TIER` verified `v3_gfni_crypto` on Golden Cove and `v4x` on Willow Cove.
- Setup, matrix/plan construction, and scratch buffer allocation occur outside Criterion's timed loops.
- `benches/codec.rs` deduplicates `[1, 4, m/2, m]` so `(k=16, m=8)` runs `r in {1, 4, 8}`.
- ARMv9-A measurements are omitted (`-`) because no ARMv9-A compute node was reachable during this run.
- AFFT crossover calibration (`src/afft/crossover.rs`): re-run when changing transform or payload schedules.
- Reproduction:
  ```sh
  cargo bench --all-features --no-run
  etale-bench --wait --profile precision --cwd <repo> --label "streaming-rs-codec" -- \
    env RAYON_NUM_THREADS=1 setarch -R cargo bench --all-features -- --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --noplot
  ```
