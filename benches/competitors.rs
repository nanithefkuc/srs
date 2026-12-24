//! Out-of-tree and in-ecosystem competitor comparison benchmarks (`B4`):
//! - `streaming-rs-codec` (`GoodCauchy`, `Gf8Afft`, `Tower`, `Gf16Afft`)
//! - `grs-codec` (in-ecosystem GRS shard baseline)
//! - `reed-solomon-erasure` (`galois_8` and `galois_16`, `simd-accel`)
//! - `reed-solomon-simd` (Leopard GF(2^16))
//! - `reed-solomon-turbo` (GF(2^8))

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fgf::FiniteField;
use fgf::binary::{AES, Polynomial, Rijndael16};
use fgf::extension::Extension;
use grs_codec::batch::{BatchWorkspace, ShardEncoder};
use grs_codec::code::GrsCode;
use streaming_rs::codec::{BatchDecoder, BatchEncoder};
use streaming_rs::decode::batch_decoder;
use streaming_rs::encode::batch_encoder;
use streaming_rs::profile::{Engine, Profile};

type Gf256 = FiniteField<2, 8, Polynomial<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

fn bench_gf256_competitors(c: &mut Criterion) {
    let (k, m, s) = (64usize, 32usize, 1400usize);
    let data: Vec<u8> = (0..k * s).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    let sources: Vec<&[u8]> = data.chunks_exact(s).collect();
    let erasures = 8usize;

    let gc_profile = Profile::resolve(Engine::GoodCauchy, k, m, s).unwrap();
    let gc_enc = batch_encoder(&gc_profile).unwrap();
    let mut gc_esc = gc_enc.scratch();
    let mut gc_repairs = vec![0u8; m * s];
    gc_enc
        .encode_into_with(&data, &mut gc_repairs, &mut gc_esc)
        .unwrap();
    let mut gc_dec = batch_decoder(&gc_profile).unwrap();
    let mut gc_dsc = gc_dec.scratch();
    let mut gc_out = vec![0u8; k * s];
    let gc_rx: Vec<(usize, &[u8])> = (erasures..k)
        .map(|i| (i, sources[i]))
        .chain((0..erasures).map(|j| (k + j, &gc_repairs[j * s..(j + 1) * s])))
        .collect();
    gc_dec
        .decode_into_with(&gc_rx, &mut gc_out, &mut gc_dsc)
        .unwrap();
    assert_eq!(gc_out, data);

    let afft_profile = Profile::resolve(Engine::Gf8Afft, k, m, s).unwrap();
    let afft_enc = batch_encoder(&afft_profile).unwrap();
    let mut afft_esc = afft_enc.scratch();
    let mut afft_repairs = vec![0u8; m * s];
    afft_enc
        .encode_into_with(&data, &mut afft_repairs, &mut afft_esc)
        .unwrap();
    let mut afft_dec = batch_decoder(&afft_profile).unwrap();
    let mut afft_dsc = afft_dec.scratch();
    let mut afft_out = vec![0u8; k * s];
    let afft_rx: Vec<(usize, &[u8])> = (erasures..k)
        .map(|i| (i, sources[i]))
        .chain((0..erasures).map(|j| (k + j, &afft_repairs[j * s..(j + 1) * s])))
        .collect();
    afft_dec
        .decode_into_with(&afft_rx, &mut afft_out, &mut afft_dsc)
        .unwrap();
    assert_eq!(afft_out, data);

    // grs-codec baseline
    let grs = GrsCode::<Gf256>::indexed(k + m, k, false);
    let info: Vec<usize> = (0..k).collect();
    let sys = grs.systematic(&info).unwrap();
    let shard_enc = ShardEncoder::new_binary(&sys).unwrap();
    let mut grs_encoded: Vec<Vec<u8>> = (0..k + m).map(|_| vec![0u8; s]).collect();
    {
        let mut refs: Vec<&mut [u8]> = grs_encoded.iter_mut().map(Vec::as_mut_slice).collect();
        shard_enc.encode_into(&sources, &mut refs);
    }
    let erased_idx: Vec<usize> = (0..erasures).collect();
    let grs_plan = grs.recovery_plan(&erased_idx, false).unwrap();
    let mut grs_ws = BatchWorkspace::new_binary(&grs).unwrap();
    let grs_refs: Vec<&[u8]> = grs_encoded.iter().map(Vec::as_slice).collect();
    let mut grs_parity = vec![0u8; m * s];
    let mut grs_missing = vec![0u8; erasures * s];
    shard_enc.encode_parity_contiguous_into(&sources, &mut grs_parity);
    grs_plan
        .recover_missing_contiguous_into(&grs_refs, &mut grs_missing, &mut grs_ws)
        .unwrap();
    assert_eq!(grs_missing, data[..erasures * s]);

    // reed-solomon-erasure::galois_8
    let rse = reed_solomon_erasure::galois_8::ReedSolomon::new(k, m).unwrap();
    let mut rse_shards: Vec<Vec<u8>> = sources.iter().map(|x| x.to_vec()).collect();
    rse_shards.extend((0..m).map(|_| vec![0u8; s]));
    rse.encode(&mut rse_shards).unwrap();
    let mut rse_opt: Vec<Option<Vec<u8>>> = rse_shards.iter().cloned().map(Some).collect();
    for slot in rse_opt.iter_mut().take(erasures) {
        *slot = None;
    }
    rse.reconstruct(&mut rse_opt).unwrap();

    // reed-solomon-turbo
    let rst = reed_solomon_turbo::ReedSolomon::new(k, m).unwrap();
    let mut rst_shards: Vec<Vec<u8>> = sources.iter().map(|x| x.to_vec()).collect();
    rst_shards.extend((0..m).map(|_| vec![0u8; s]));
    rst.encode(&mut rst_shards).unwrap();
    let mut rst_rec: Vec<(Vec<u8>, bool)> = rst_shards.iter().cloned().map(|x| (x, true)).collect();
    for item in rst_rec.iter_mut().take(erasures) {
        item.1 = false;
    }
    rst.reconstruct(&mut rst_rec).unwrap();

    let mut enc_g = c.benchmark_group("competitors_gf256_encode_k64_m32_s1400");
    enc_g.throughput(Throughput::Bytes((k * s) as u64));
    let mut gc_enc_repairs = vec![0u8; m * s];
    enc_g.bench_function("good_cauchy", |b| {
        b.iter(|| {
            gc_enc
                .encode_into_with(
                    black_box(&data),
                    black_box(&mut gc_enc_repairs),
                    &mut gc_esc,
                )
                .unwrap();
        });
    });
    let mut afft_enc_repairs = vec![0u8; m * s];
    enc_g.bench_function("gf8_afft", |b| {
        b.iter(|| {
            afft_enc
                .encode_into_with(
                    black_box(&data),
                    black_box(&mut afft_enc_repairs),
                    &mut afft_esc,
                )
                .unwrap();
        });
    });
    enc_g.bench_function("grs_codec", |b| {
        b.iter(|| {
            shard_enc.encode_parity_contiguous_into(black_box(&sources), &mut grs_parity);
        });
    });
    enc_g.bench_function("reed_solomon_erasure_g8", |b| {
        b.iter(|| {
            rse.encode(black_box(&mut rse_shards)).unwrap();
        });
    });
    enc_g.bench_function("reed_solomon_turbo", |b| {
        b.iter(|| {
            rst.encode(black_box(&mut rst_shards)).unwrap();
        });
    });
    enc_g.finish();

    let mut dec_g = c.benchmark_group("competitors_gf256_decode_k64_m32_r8_s1400");
    dec_g.throughput(Throughput::Bytes((k * s) as u64));
    dec_g.bench_function("good_cauchy", |b| {
        b.iter(|| {
            gc_dec
                .decode_into_with(black_box(&gc_rx), black_box(&mut gc_out), &mut gc_dsc)
                .unwrap();
        });
    });
    dec_g.bench_function("gf8_afft", |b| {
        b.iter(|| {
            afft_dec
                .decode_into_with(black_box(&afft_rx), black_box(&mut afft_out), &mut afft_dsc)
                .unwrap();
        });
    });
    dec_g.bench_function("grs_codec", |b| {
        b.iter(|| {
            grs_plan
                .recover_missing_contiguous_into(
                    black_box(&grs_refs),
                    &mut grs_missing,
                    &mut grs_ws,
                )
                .unwrap();
        });
    });
    dec_g.bench_function("reed_solomon_erasure_g8", |b| {
        b.iter(|| {
            for slot in rse_opt.iter_mut().take(erasures) {
                *slot = None;
            }
            rse.reconstruct(black_box(&mut rse_opt)).unwrap();
        });
    });
    dec_g.bench_function("reed_solomon_turbo", |b| {
        b.iter(|| {
            for item in rst_rec.iter_mut().take(erasures) {
                item.1 = false;
            }
            rst.reconstruct(black_box(&mut rst_rec)).unwrap();
        });
    });
    dec_g.finish();
}

fn bench_gf16_competitors(c: &mut Criterion) {
    let (k, m, s) = (64usize, 32usize, 1024usize);
    let data: Vec<u8> = (0..k * s).map(|i| ((i * 29 + 3) & 0xFF) as u8).collect();
    let sources: Vec<&[u8]> = data.chunks_exact(s).collect();
    let erasures = 8usize;

    let afft_profile = Profile::resolve(Engine::Gf16Afft, k, m, s).unwrap();
    let afft_enc = batch_encoder(&afft_profile).unwrap();
    let mut afft_esc = afft_enc.scratch();
    let mut afft_repairs = vec![0u8; m * s];
    afft_enc
        .encode_into_with(&data, &mut afft_repairs, &mut afft_esc)
        .unwrap();
    let mut afft_dec = batch_decoder(&afft_profile).unwrap();
    let mut afft_dsc = afft_dec.scratch();
    let mut afft_out = vec![0u8; k * s];
    let afft_rx: Vec<(usize, &[u8])> = (erasures..k)
        .map(|i| (i, sources[i]))
        .chain((0..erasures).map(|j| (k + j, &afft_repairs[j * s..(j + 1) * s])))
        .collect();
    afft_dec
        .decode_into_with(&afft_rx, &mut afft_out, &mut afft_dsc)
        .unwrap();
    assert_eq!(afft_out, data);

    // grs-codec GF(2^16) baseline
    let grs = GrsCode::<Gf16>::indexed(k + m, k, false);
    let info: Vec<usize> = (0..k).collect();
    let sys = grs.systematic(&info).unwrap();
    let shard_enc = ShardEncoder::new_binary(&sys).unwrap();
    let mut grs_parity = vec![0u8; m * s];
    shard_enc.encode_parity_contiguous_into(&sources, &mut grs_parity);

    // reed-solomon-simd (Leopard GF(2^16))
    let mut rss_enc = reed_solomon_simd::ReedSolomonEncoder::new(k, m, s).unwrap();
    let mut rss_dec = reed_solomon_simd::ReedSolomonDecoder::new(k, m, s).unwrap();
    for src in &sources {
        rss_enc.add_original_shard(src).unwrap();
    }
    let rss_parity: Vec<Vec<u8>> = rss_enc
        .encode()
        .unwrap()
        .recovery_iter()
        .map(<[u8]>::to_vec)
        .collect();

    // reed-solomon-erasure::galois_16
    let rse = reed_solomon_erasure::galois_16::ReedSolomon::new(k, m).unwrap();
    let mut rse_shards: Vec<Vec<[u8; 2]>> = sources
        .iter()
        .map(|x| x.as_chunks::<2>().0.to_vec())
        .collect();
    rse_shards.extend((0..m).map(|_| vec![[0u8; 2]; s / 2]));
    rse.encode(&mut rse_shards).unwrap();
    let mut rse_opt: Vec<Option<Vec<[u8; 2]>>> = rse_shards.iter().cloned().map(Some).collect();

    let mut enc_g = c.benchmark_group("competitors_gf16_encode_k64_m32_s1024");
    enc_g.throughput(Throughput::Bytes((k * s) as u64));
    let mut afft_enc_repairs = vec![0u8; m * s];
    enc_g.bench_function("gf16_afft", |b| {
        b.iter(|| {
            afft_enc
                .encode_into_with(
                    black_box(&data),
                    black_box(&mut afft_enc_repairs),
                    &mut afft_esc,
                )
                .unwrap();
        });
    });
    enc_g.bench_function("grs_codec", |b| {
        b.iter(|| {
            shard_enc.encode_parity_contiguous_into(black_box(&sources), &mut grs_parity);
        });
    });
    enc_g.bench_function("reed_solomon_simd_leopard", |b| {
        b.iter(|| {
            for src in black_box(&sources) {
                rss_enc.add_original_shard(src).unwrap();
            }
            let res = rss_enc.encode().unwrap();
            black_box(res.recovery_iter().count());
        });
    });
    enc_g.bench_function("reed_solomon_erasure_g16", |b| {
        b.iter(|| {
            rse.encode(black_box(&mut rse_shards)).unwrap();
        });
    });
    enc_g.finish();

    let mut dec_g = c.benchmark_group("competitors_gf16_decode_k64_m32_r8_s1024");
    dec_g.throughput(Throughput::Bytes((k * s) as u64));
    dec_g.bench_function("gf16_afft", |b| {
        b.iter(|| {
            afft_dec
                .decode_into_with(black_box(&afft_rx), black_box(&mut afft_out), &mut afft_dsc)
                .unwrap();
        });
    });
    dec_g.bench_function("reed_solomon_simd_leopard", |b| {
        b.iter(|| {
            for (idx, src) in sources.iter().enumerate().take(k).skip(erasures) {
                rss_dec.add_original_shard(idx, black_box(src)).unwrap();
            }
            for (idx, par) in rss_parity.iter().enumerate().take(erasures) {
                rss_dec.add_recovery_shard(idx, black_box(par)).unwrap();
            }
            let res = rss_dec.decode().unwrap();
            black_box(res.restored_original_iter().count());
        });
    });
    dec_g.bench_function("reed_solomon_erasure_g16", |b| {
        b.iter(|| {
            for slot in rse_opt.iter_mut().take(erasures) {
                *slot = None;
            }
            rse.reconstruct(black_box(&mut rse_opt)).unwrap();
        });
    });
    dec_g.finish();
}

criterion_group!(benches, bench_gf256_competitors, bench_gf16_competitors);
criterion_main!(benches);
