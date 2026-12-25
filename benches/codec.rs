//! Native Criterion benchmark suite across all five `streaming-rs-codec` engines.

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use streaming_rs::codec::{BatchDecoder, BatchEncoder, Decoder, IncrementalEncoder};
use streaming_rs::decode::{
    GoodCauchyBatchDecoder, GoodCauchyDecoder, StandardCauchyBatchDecoder, StandardCauchyDecoder,
    TowerDecoder, batch_decoder,
};
use streaming_rs::encode::{batch_encoder, incremental_encoder};
use streaming_rs::profile::{Engine, Profile};
use streaming_rs::transport::SymbolSink;

const SYMBOL_LEN: usize = 1400;
const COLD_SYMBOL_LENS: &[usize] = &[64, 1400];

fn sample_data(k: usize, symbol_len: usize) -> Vec<u8> {
    (0..k * symbol_len)
        .map(|i| ((i as u8).wrapping_mul(0x9d)) ^ 0x5a)
        .collect()
}

fn bench_engine_group(
    c: &mut Criterion,
    group_name: &str,
    engines: &[Engine],
    configs: &[(usize, usize)],
) {
    let mut enc_group = c.benchmark_group(format!("{group_name}_encode"));
    for &(k, m) in configs {
        let data = sample_data(k, SYMBOL_LEN);
        enc_group.throughput(Throughput::Bytes((k * SYMBOL_LEN) as u64));
        for &engine in engines {
            let profile = Profile::resolve(engine, k, m, SYMBOL_LEN).unwrap();
            let mut repairs = vec![0u8; m * SYMBOL_LEN];
            if let Ok(enc) = batch_encoder(&profile) {
                let mut scratch = enc.scratch();
                enc.encode_into_with(&data, &mut repairs, &mut scratch)
                    .unwrap();
                enc_group.bench_with_input(
                    BenchmarkId::new(format!("{engine:?}"), format!("k{k}_m{m}")),
                    &(),
                    |b, _| {
                        b.iter(|| {
                            enc.encode_into_with(
                                black_box(&data),
                                black_box(&mut repairs),
                                &mut scratch,
                            )
                            .unwrap();
                            black_box(&repairs);
                        });
                    },
                );
            } else {
                let mut inc = incremental_encoder(&profile).unwrap();
                for i in 0..k {
                    inc.feed(i, &data[i * SYMBOL_LEN..(i + 1) * SYMBOL_LEN])
                        .unwrap();
                }
                for j in 0..m {
                    repairs[j * SYMBOL_LEN..(j + 1) * SYMBOL_LEN]
                        .copy_from_slice(inc.repair(j).unwrap());
                }
                enc_group.bench_with_input(
                    BenchmarkId::new(format!("{engine:?}"), format!("k{k}_m{m}")),
                    &(),
                    |b, _| {
                        b.iter(|| {
                            inc.reset();
                            for i in 0..k {
                                inc.feed(i, black_box(&data[i * SYMBOL_LEN..(i + 1) * SYMBOL_LEN]))
                                    .unwrap();
                            }
                            black_box(inc.repair(m - 1).unwrap());
                        });
                    },
                );
            }
        }
    }
    enc_group.finish();

    let mut dec_group = c.benchmark_group(format!("{group_name}_decode"));
    for &(k, m) in configs {
        let data = sample_data(k, SYMBOL_LEN);
        dec_group.throughput(Throughput::Bytes((k * SYMBOL_LEN) as u64));
        for &engine in engines {
            let profile = Profile::resolve(engine, k, m, SYMBOL_LEN).unwrap();
            let mut repairs = vec![0u8; m * SYMBOL_LEN];
            if let Ok(enc) = batch_encoder(&profile) {
                let mut scratch = enc.scratch();
                enc.encode_into_with(&data, &mut repairs, &mut scratch)
                    .unwrap();
            } else {
                let mut inc = incremental_encoder(&profile).unwrap();
                for i in 0..k {
                    inc.feed(i, &data[i * SYMBOL_LEN..(i + 1) * SYMBOL_LEN])
                        .unwrap();
                }
                for j in 0..m {
                    repairs[j * SYMBOL_LEN..(j + 1) * SYMBOL_LEN]
                        .copy_from_slice(inc.repair(j).unwrap());
                }
            }
            let mut dec = batch_decoder(&profile).unwrap();
            let mut dscratch = dec.scratch();
            let mut out = vec![0u8; k * SYMBOL_LEN];
            let mut r_vals = vec![1usize, 4, m / 2, m];
            r_vals.retain(|&r| r > 0 && r <= m.min(k));
            r_vals.sort_unstable();
            r_vals.dedup();
            for r in r_vals {
                let rx: Vec<(usize, &[u8])> = (r..k)
                    .map(|i| (i, &data[i * SYMBOL_LEN..(i + 1) * SYMBOL_LEN]))
                    .chain((0..r).map(|j| (k + j, &repairs[j * SYMBOL_LEN..(j + 1) * SYMBOL_LEN])))
                    .collect();
                dec.decode_into_with(&rx, &mut out, &mut dscratch).unwrap();
                assert_eq!(out, data);
                dec_group.bench_with_input(
                    BenchmarkId::new(format!("{engine:?}"), format!("k{k}_m{m}_r{r}")),
                    &(),
                    |b, _| {
                        b.iter(|| {
                            dec.decode_into_with(
                                black_box(&rx),
                                black_box(&mut out),
                                &mut dscratch,
                            )
                            .unwrap();
                            black_box(&out);
                        });
                    },
                );
            }
        }
    }
    dec_group.finish();
}

fn encode_repairs(profile: &Profile, data: &[u8]) -> Vec<u8> {
    let (k, m, symbol_len) = (profile.k(), profile.m(), profile.symbol_len());
    let mut repairs = vec![0u8; m * symbol_len];
    if let Ok(enc) = batch_encoder(profile) {
        let mut scratch = enc.scratch();
        enc.encode_into_with(data, &mut repairs, &mut scratch)
            .unwrap();
    } else {
        let mut inc = incremental_encoder(profile).unwrap();
        for i in 0..k {
            inc.feed(i, &data[i * symbol_len..(i + 1) * symbol_len])
                .unwrap();
        }
        for j in 0..m {
            repairs[j * symbol_len..(j + 1) * symbol_len].copy_from_slice(inc.repair(j).unwrap());
        }
    }
    repairs
}

fn erasure_pair(k: usize, m: usize, r: usize) -> (Vec<usize>, Vec<usize>) {
    let a: Vec<usize> = (r..k).chain(k..k + r).collect();
    let b: Vec<usize> = (0..k - r).chain(k + m - r..k + m).collect();
    assert_ne!(a, b);
    (a, b)
}

fn cold_r_vals(k: usize, m: usize) -> Vec<usize> {
    let mut r_vals = vec![m / 2, m];
    r_vals.retain(|&r| r > 0 && r <= m.min(k));
    r_vals.sort_unstable();
    r_vals.dedup();
    r_vals
}

fn rx_for<'a>(
    indices: &[usize],
    data: &'a [u8],
    repairs: &'a [u8],
    k: usize,
    symbol_len: usize,
) -> Vec<(usize, &'a [u8])> {
    indices
        .iter()
        .map(|&idx| {
            let slice = if idx < k {
                &data[idx * symbol_len..(idx + 1) * symbol_len]
            } else {
                let j = idx - k;
                &repairs[j * symbol_len..(j + 1) * symbol_len]
            };
            (idx, slice)
        })
        .collect()
}

fn bench_cold_cauchy(c: &mut Criterion) {
    let gf256_configs = [(16, 8), (64, 32), (160, 80)];
    let gf256_engines = [Engine::StandardCauchy, Engine::GoodCauchy];

    let mut batch_cold = c.benchmark_group("gf256_decode_cold");
    for &symbol_len in COLD_SYMBOL_LENS {
        for &(k, m) in &gf256_configs {
            let data = sample_data(k, symbol_len);
            batch_cold.throughput(Throughput::Bytes((k * symbol_len) as u64));
            for &engine in &gf256_engines {
                let profile = Profile::resolve(engine, k, m, symbol_len).unwrap();
                let repairs = encode_repairs(&profile, &data);
                let mut dec = batch_decoder(&profile).unwrap();
                let mut dscratch = dec.scratch();
                let mut out = vec![0u8; k * symbol_len];
                for r in cold_r_vals(k, m) {
                    let (idx_a, idx_b) = erasure_pair(k, m, r);
                    let rx_a = rx_for(&idx_a, &data, &repairs, k, symbol_len);
                    let rx_b = rx_for(&idx_b, &data, &repairs, k, symbol_len);
                    dec.decode_into_with(&rx_a, &mut out, &mut dscratch)
                        .unwrap();
                    assert_eq!(out, data);
                    dec.decode_into_with(&rx_b, &mut out, &mut dscratch)
                        .unwrap();
                    assert_eq!(out, data);
                    let mut flip = false;
                    batch_cold.bench_with_input(
                        BenchmarkId::new(
                            format!("{engine:?}"),
                            format!("s{symbol_len}_k{k}_m{m}_r{r}"),
                        ),
                        &(),
                        |b, _| {
                            b.iter(|| {
                                flip = !flip;
                                let rx = if flip { &rx_a } else { &rx_b };
                                dec.decode_into_with(
                                    black_box(rx),
                                    black_box(&mut out),
                                    &mut dscratch,
                                )
                                .unwrap();
                                black_box(&out);
                            });
                        },
                    );
                }
            }
        }
    }
    batch_cold.finish();

    let mut prep_group = c.benchmark_group("gf256_prepare_decode");
    for &symbol_len in COLD_SYMBOL_LENS {
        for &(k, m) in &gf256_configs {
            for r in cold_r_vals(k, m) {
                let (idx_a, idx_b) = erasure_pair(k, m, r);
                let std_dec = StandardCauchyBatchDecoder::new(k, m, symbol_len).unwrap();
                let mut flip_s = false;
                prep_group.bench_with_input(
                    BenchmarkId::new("StandardCauchy", format!("s{symbol_len}_k{k}_m{m}_r{r}")),
                    &(),
                    |b, _| {
                        b.iter(|| {
                            flip_s = !flip_s;
                            let idx = if flip_s { &idx_a } else { &idx_b };
                            black_box(std_dec.prepare_decode(black_box(idx)).unwrap());
                        });
                    },
                );
                let good_dec = GoodCauchyBatchDecoder::new(k, m, symbol_len).unwrap();
                let mut flip_g = false;
                prep_group.bench_with_input(
                    BenchmarkId::new("GoodCauchy", format!("s{symbol_len}_k{k}_m{m}_r{r}")),
                    &(),
                    |b, _| {
                        b.iter(|| {
                            flip_g = !flip_g;
                            let idx = if flip_g { &idx_a } else { &idx_b };
                            black_box(good_dec.prepare_decode(black_box(idx)).unwrap());
                        });
                    },
                );
            }
        }
    }
    prep_group.finish();

    let mut finalize_cold = c.benchmark_group("gf256_finalize_cold");
    for &symbol_len in COLD_SYMBOL_LENS {
        for &(k, m) in &gf256_configs {
            let data = sample_data(k, symbol_len);
            finalize_cold.throughput(Throughput::Bytes((k * symbol_len) as u64));
            let mut out = vec![0u8; k * symbol_len];
            for &engine in &gf256_engines {
                let profile = Profile::resolve(engine, k, m, symbol_len).unwrap();
                let repairs = encode_repairs(&profile, &data);
                for r in cold_r_vals(k, m) {
                    let (idx_a, idx_b) = erasure_pair(k, m, r);
                    let rx_a = rx_for(&idx_a, &data, &repairs, k, symbol_len);
                    let rx_b = rx_for(&idx_b, &data, &repairs, k, symbol_len);
                    match engine {
                        Engine::StandardCauchy => {
                            let mut dec_a = StandardCauchyDecoder::new(k, m, symbol_len).unwrap();
                            let mut dec_b = StandardCauchyDecoder::new(k, m, symbol_len).unwrap();
                            for &(idx, payload) in &rx_a {
                                dec_a.push(idx, payload).unwrap();
                            }
                            for &(idx, payload) in &rx_b {
                                dec_b.push(idx, payload).unwrap();
                            }
                            dec_a.finalize_into(&mut out).unwrap();
                            assert_eq!(out, data);
                            dec_b.finalize_into(&mut out).unwrap();
                            assert_eq!(out, data);
                            let mut flip = false;
                            finalize_cold.bench_with_input(
                                BenchmarkId::new(
                                    "StandardCauchy",
                                    format!("s{symbol_len}_k{k}_m{m}_r{r}"),
                                ),
                                &(),
                                |b, _| {
                                    b.iter(|| {
                                        flip = !flip;
                                        if flip {
                                            dec_a.finalize_into(black_box(&mut out)).unwrap();
                                        } else {
                                            dec_b.finalize_into(black_box(&mut out)).unwrap();
                                        }
                                        black_box(&out);
                                    });
                                },
                            );
                        }
                        Engine::GoodCauchy => {
                            let mut dec_a = GoodCauchyDecoder::new(k, m, symbol_len).unwrap();
                            let mut dec_b = GoodCauchyDecoder::new(k, m, symbol_len).unwrap();
                            for &(idx, payload) in &rx_a {
                                dec_a.push(idx, payload).unwrap();
                            }
                            for &(idx, payload) in &rx_b {
                                dec_b.push(idx, payload).unwrap();
                            }
                            dec_a.finalize_into(&mut out).unwrap();
                            assert_eq!(out, data);
                            dec_b.finalize_into(&mut out).unwrap();
                            assert_eq!(out, data);
                            let mut flip = false;
                            finalize_cold.bench_with_input(
                                BenchmarkId::new(
                                    "GoodCauchy",
                                    format!("s{symbol_len}_k{k}_m{m}_r{r}"),
                                ),
                                &(),
                                |b, _| {
                                    b.iter(|| {
                                        flip = !flip;
                                        if flip {
                                            dec_a.finalize_into(black_box(&mut out)).unwrap();
                                        } else {
                                            dec_b.finalize_into(black_box(&mut out)).unwrap();
                                        }
                                        black_box(&out);
                                    });
                                },
                            );
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
    }
    finalize_cold.finish();

    let tower_configs = [(64, 32), (128, 64), (256, 128)];
    let mut tower_cold = c.benchmark_group("gf65536_decode_cold");
    for &symbol_len in COLD_SYMBOL_LENS {
        for &(k, m) in &tower_configs {
            let data = sample_data(k, symbol_len);
            tower_cold.throughput(Throughput::Bytes((k * symbol_len) as u64));
            let profile = Profile::resolve(Engine::Tower, k, m, symbol_len).unwrap();
            let repairs = encode_repairs(&profile, &data);
            let mut out = vec![0u8; k * symbol_len];
            for r in cold_r_vals(k, m) {
                let (idx_a, idx_b) = erasure_pair(k, m, r);
                let rx_a = rx_for(&idx_a, &data, &repairs, k, symbol_len);
                let rx_b = rx_for(&idx_b, &data, &repairs, k, symbol_len);
                let mut dec_a = TowerDecoder::new(k, m, symbol_len).unwrap();
                let mut dec_b = TowerDecoder::new(k, m, symbol_len).unwrap();
                for &(idx, payload) in &rx_a {
                    dec_a.push(idx, payload).unwrap();
                }
                for &(idx, payload) in &rx_b {
                    dec_b.push(idx, payload).unwrap();
                }
                let mut dscratch = Decoder::scratch(&dec_a);
                dec_a.finalize_into_with(&mut out, &mut dscratch).unwrap();
                assert_eq!(out, data);
                dec_b.finalize_into_with(&mut out, &mut dscratch).unwrap();
                assert_eq!(out, data);
                let mut flip = false;
                tower_cold.bench_with_input(
                    BenchmarkId::new("Tower", format!("s{symbol_len}_k{k}_m{m}_r{r}")),
                    &(),
                    |b, _| {
                        b.iter(|| {
                            flip = !flip;
                            if flip {
                                dec_a
                                    .finalize_into_with(black_box(&mut out), &mut dscratch)
                                    .unwrap();
                            } else {
                                dec_b
                                    .finalize_into_with(black_box(&mut out), &mut dscratch)
                                    .unwrap();
                            }
                            black_box(&out);
                        });
                    },
                );
            }
        }
    }
    tower_cold.finish();
}

fn bench_codec(c: &mut Criterion) {
    bench_engine_group(
        c,
        "gf256",
        &[Engine::StandardCauchy, Engine::GoodCauchy, Engine::Gf8Afft],
        &[(16, 8), (64, 32), (160, 80)],
    );
    bench_engine_group(
        c,
        "gf65536",
        &[Engine::Tower, Engine::Gf16Afft],
        &[(64, 32), (128, 64), (256, 128)],
    );
    bench_cold_cauchy(c);
}

criterion_group!(benches, bench_codec);
criterion_main!(benches);
