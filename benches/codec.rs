//! Native Criterion benchmark suite across all five `streaming-rs-codec` engines.

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use streaming_rs::codec::{BatchDecoder, BatchEncoder, IncrementalEncoder};
use streaming_rs::decode::batch_decoder;
use streaming_rs::encode::{batch_encoder, incremental_encoder};
use streaming_rs::profile::{Engine, Profile};

const SYMBOL_LEN: usize = 1400;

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
}

criterion_group!(benches, bench_codec);
criterion_main!(benches);
