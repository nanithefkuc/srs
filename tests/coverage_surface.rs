//! Comprehensive public-surface coverage across all concrete wrappers,
//! type-erased `Any*` dispatch arms, accessors, and error paths.

use streaming_rs::codec::{BatchDecoder, BatchEncoder, Coded, Decoder, IncrementalEncoder};
use streaming_rs::decode::{
    AnyBatchDecodeScratch, AnyBatchDecoder, AnyDecodeScratch, AnyDecoder,
    Gf8AfftBatchDecodeScratch, Gf8AfftBatchDecoder, Gf8AfftDecodeScratch, Gf8AfftDecoder,
    Gf16AfftBatchDecodeScratch, Gf16AfftBatchDecoder, Gf16AfftDecodeScratch, Gf16AfftDecoder,
    GoodCauchyBatchDecoder, GoodCauchyDecoder, RecipeCache, StandardCauchyBatchDecoder,
    StandardCauchyDecoder, TowerDecoder, batch_decoder, decoder,
};
use streaming_rs::encode::{
    AfftEncodeScratch, AnyBatchEncoder, AnyEncodeScratch, AnyIncrementalEncoder, Gf8AfftEncoder,
    Gf16AfftEncoder, GoodCauchyBatchEncoder, GoodCauchyIncrementalEncoder,
    StandardCauchyBatchEncoder, TowerIncrementalEncoder, batch_encoder, incremental_encoder,
};
use streaming_rs::error::DecodeError;
use streaming_rs::profile::{Engine, Profile};
use streaming_rs::transport::SymbolSink;

fn sample_data(k: usize, s: usize) -> Vec<u8> {
    (0..k * s).map(|i| (i * 41 + 13) as u8).collect()
}

fn check_coded<T: Coded>(c: &T, k: usize, m: usize, s: usize) {
    assert_eq!(c.k(), k);
    assert_eq!(c.m(), m);
    assert_eq!(c.symbol_len(), s);
    assert_eq!(c.n(), k + m);
}

#[test]
fn concrete_encoders_and_decoders_full_surface() {
    let (k, m, s) = (8usize, 4usize, 64usize);
    let data = sample_data(k, s);

    // 1. GoodCauchy incremental + batch + streaming
    let mut gci = GoodCauchyIncrementalEncoder::new(k, m, s).unwrap();
    check_coded(&gci, k, m, s);
    for i in 0..k {
        gci.feed(i, &data[i * s..(i + 1) * s]).unwrap();
    }
    assert_eq!(gci.fed_count(), k);
    let mut gc_repairs = vec![0u8; m * s];
    for j in 0..m {
        gc_repairs[j * s..(j + 1) * s].copy_from_slice(gci.repair(j).unwrap());
    }
    gci.reset();
    assert_eq!(gci.fed_count(), 0);

    let gcb_enc = GoodCauchyBatchEncoder::new(k, m, s).unwrap();
    check_coded(&gcb_enc, k, m, s);
    let mut gcb_repairs = vec![0u8; m * s];
    gcb_enc.scratch();
    gcb_enc.encode_into(&data, &mut gcb_repairs).unwrap();
    assert_eq!(gcb_repairs, gc_repairs);
    gcb_enc
        .encode_into_with(&data, &mut gcb_repairs, &mut ())
        .unwrap();
    assert_eq!(gcb_repairs, gc_repairs);

    let rx: Vec<(usize, &[u8])> = (2..k)
        .map(|i| (i, &data[i * s..(i + 1) * s]))
        .chain((0..2).map(|j| (k + j, &gc_repairs[j * s..(j + 1) * s])))
        .collect();
    let indices: Vec<usize> = rx.iter().map(|&(i, _)| i).collect();

    let mut gcd = GoodCauchyDecoder::new(k, m, s).unwrap();
    check_coded(&gcd, k, m, s);
    let mut cache: RecipeCache = Decoder::scratch(&gcd);
    for &(i, p) in &rx {
        gcd.push(i, p).unwrap();
    }
    assert!(gcd.is_complete());
    assert_eq!(gcd.rank(), k);
    assert_eq!(gcd.received(), k);
    assert!(gcd.pattern_key().get(k));
    let mut out = vec![0u8; k * s];
    gcd.finalize_into(&mut out).unwrap();
    assert_eq!(out, data);
    gcd.finalize_into_with(&mut out, &mut cache).unwrap();
    assert_eq!(out, data);
    gcd.reset();
    assert_eq!(gcd.rank(), 0);
    // Blanket BatchDecoder on Decoder:
    let mut gcd_batch_out = vec![0u8; k * s];
    BatchDecoder::decode_into(&mut gcd, &rx, &mut gcd_batch_out).unwrap();
    assert_eq!(gcd_batch_out, data);
    assert!(matches!(
        BatchDecoder::decode_into(&mut gcd, &rx[..k - 1], &mut gcd_batch_out),
        Err(DecodeError::WrongCount { .. })
    ));
    let mut dup_rx = rx.clone();
    dup_rx[k - 1] = dup_rx[0];
    assert!(matches!(
        BatchDecoder::decode_into(&mut gcd, &dup_rx, &mut gcd_batch_out),
        Err(DecodeError::DuplicateIndex { .. })
    ));
    gcd.reset();
    for &(i, p) in &rx {
        gcd.push(i, p).unwrap();
    }
    assert_eq!(gcd.finalize().unwrap(), data);

    let mut gcb_dec = GoodCauchyBatchDecoder::new(k, m, s).unwrap();
    check_coded(&gcb_dec, k, m, s);
    let mut gcb_sc = gcb_dec.scratch();
    gcb_dec.decode_into(&rx, &mut out).unwrap();
    assert_eq!(out, data);
    gcb_dec
        .decode_into_with(&rx, &mut out, &mut gcb_sc)
        .unwrap();
    assert_eq!(out, data);
    let mut miss = vec![0u8; 2 * s];
    gcb_dec.reconstruct_missing_into(&rx, &mut miss).unwrap();
    assert_eq!(miss, data[..2 * s]);
    gcb_dec
        .reconstruct_missing_into_with(&rx, &mut miss, &mut gcb_sc)
        .unwrap();
    let mut gplan = gcb_dec.prepare_decode(&indices).unwrap();
    assert_eq!((gplan.k(), gplan.m(), gplan.symbol_len()), (k, m, s));
    assert_eq!(gplan.erasure_count(), 2);
    assert_eq!(gplan.missing_indices(), &[0, 1]);
    gplan.reconstruct_missing_into(&rx, &mut miss).unwrap();
    assert_eq!(miss, data[..2 * s]);
    gplan.decode_into(&rx, &mut out).unwrap();
    assert_eq!(out, data);

    // 2. StandardCauchy batch + streaming
    let scb_enc = StandardCauchyBatchEncoder::new(k, m, s).unwrap();
    check_coded(&scb_enc, k, m, s);
    let mut sc_repairs = vec![0u8; m * s];
    scb_enc.scratch();
    scb_enc.encode_into(&data, &mut sc_repairs).unwrap();
    scb_enc
        .encode_into_with(&data, &mut sc_repairs, &mut ())
        .unwrap();
    let sc_rx: Vec<(usize, &[u8])> = (2..k)
        .map(|i| (i, &data[i * s..(i + 1) * s]))
        .chain((0..2).map(|j| (k + j, &sc_repairs[j * s..(j + 1) * s])))
        .collect();

    let mut scd = StandardCauchyDecoder::new(k, m, s).unwrap();
    check_coded(&scd, k, m, s);
    let mut sc_cache = Decoder::scratch(&scd);
    for &(i, p) in &sc_rx {
        scd.push(i, p).unwrap();
    }
    assert!(scd.is_complete());
    assert_eq!(scd.rank(), k);
    assert_eq!(scd.received(), k);
    assert!(scd.pattern_key().get(k));
    scd.finalize_into(&mut out).unwrap();
    assert_eq!(out, data);
    scd.finalize_into_with(&mut out, &mut sc_cache).unwrap();
    assert_eq!(out, data);
    scd.reset();
    assert_eq!(scd.rank(), 0);
    for &(i, p) in &sc_rx {
        scd.push(i, p).unwrap();
    }
    assert_eq!(scd.finalize().unwrap(), data);

    let mut scb_dec = StandardCauchyBatchDecoder::new(k, m, s).unwrap();
    check_coded(&scb_dec, k, m, s);
    let mut scb_sc = scb_dec.scratch();
    scb_dec.decode_into(&sc_rx, &mut out).unwrap();
    assert_eq!(out, data);
    scb_dec
        .decode_into_with(&sc_rx, &mut out, &mut scb_sc)
        .unwrap();
    assert_eq!(out, data);
    scb_dec.reconstruct_missing_into(&sc_rx, &mut miss).unwrap();
    assert_eq!(miss, data[..2 * s]);
    scb_dec
        .reconstruct_missing_into_with(&sc_rx, &mut miss, &mut scb_sc)
        .unwrap();
    let mut splan = scb_dec.prepare_decode(&indices).unwrap();
    assert_eq!((splan.k(), splan.m(), splan.symbol_len()), (k, m, s));
    assert_eq!(splan.erasure_count(), 2);
    assert_eq!(splan.missing_indices(), &[0, 1]);
    splan.reconstruct_missing_into(&sc_rx, &mut miss).unwrap();
    splan.decode_into(&sc_rx, &mut out).unwrap();
    assert_eq!(out, data);

    // 3. Tower incremental + streaming
    let mut tw_enc = TowerIncrementalEncoder::new(k, m, s).unwrap();
    check_coded(&tw_enc, k, m, s);
    for i in 0..k {
        tw_enc.feed(i, &data[i * s..(i + 1) * s]).unwrap();
    }
    assert_eq!(tw_enc.fed_count(), k);
    let mut tw_repairs = vec![0u8; m * s];
    for j in 0..m {
        tw_repairs[j * s..(j + 1) * s].copy_from_slice(tw_enc.repair(j).unwrap());
    }
    tw_enc.reset();
    assert_eq!(tw_enc.fed_count(), 0);
    let tw_rx: Vec<(usize, &[u8])> = (2..k)
        .map(|i| (i, &data[i * s..(i + 1) * s]))
        .chain((0..2).map(|j| (k + j, &tw_repairs[j * s..(j + 1) * s])))
        .collect();

    let mut tw_dec = TowerDecoder::new(k, m, s).unwrap();
    check_coded(&tw_dec, k, m, s);
    let mut tw_sc = Decoder::scratch(&tw_dec);
    for &(i, p) in &tw_rx {
        tw_dec.push(i, p).unwrap();
    }
    assert!(tw_dec.is_complete());
    assert!(tw_dec.has_symbol(k));
    assert_eq!(tw_dec.rank(), k);
    assert_eq!(tw_dec.received(), k);
    tw_dec.finalize_into(&mut out).unwrap();
    assert_eq!(out, data);
    tw_dec.finalize_into_with(&mut out, &mut tw_sc).unwrap();
    assert_eq!(out, data);
    tw_dec.reset();
    assert_eq!(tw_dec.rank(), 0);
    for &(i, p) in &tw_rx {
        tw_dec.push(i, p).unwrap();
    }
    assert_eq!(tw_dec.finalize().unwrap(), data);

    // 4. GF8 and GF16 AFFT concrete encoders, streaming decoders, batch decoders, plans
    let a8_enc = Gf8AfftEncoder::new(k, m, s).unwrap();
    check_coded(&a8_enc, k, m, s);
    assert_eq!((a8_enc.padded_k(), a8_enc.transform_size()), (8, 16));
    let mut a8_repairs = vec![0u8; m * s];
    let mut a8_esc = AfftEncodeScratch::new();
    a8_enc.encode_into(&data, &mut a8_repairs).unwrap();
    a8_enc
        .encode_into_with(&data, &mut a8_repairs, &mut a8_esc)
        .unwrap();
    let a8_rx: Vec<(usize, &[u8])> = (2..k)
        .map(|i| (i, &data[i * s..(i + 1) * s]))
        .chain((0..2).map(|j| (k + j, &a8_repairs[j * s..(j + 1) * s])))
        .collect();

    let mut a8_dec = Gf8AfftDecoder::new(k, m, s).unwrap();
    check_coded(&a8_dec, k, m, s);
    assert_eq!((a8_dec.padded_k(), a8_dec.transform_size()), (8, 16));
    let mut a8_dsc = Gf8AfftDecodeScratch::new();
    for &(i, p) in &a8_rx {
        a8_dec.push(i, p).unwrap();
    }
    assert!(a8_dec.is_complete());
    assert!(a8_dec.has_symbol(k));
    assert_eq!(a8_dec.rank(), k);
    assert_eq!(a8_dec.received(), k);
    a8_dec.finalize_into(&mut out).unwrap();
    assert_eq!(out, data);
    a8_dec.finalize_into_with(&mut out, &mut a8_dsc).unwrap();
    assert_eq!(out, data);
    a8_dec.reset();
    for &(i, p) in &a8_rx {
        a8_dec.push(i, p).unwrap();
    }
    assert_eq!(a8_dec.finalize().unwrap(), data);

    let mut a8_bdec = Gf8AfftBatchDecoder::new(k, m, s).unwrap();
    check_coded(&a8_bdec, k, m, s);
    assert_eq!(a8_bdec.transform_size(), 16);
    assert!(a8_bdec.targeted_max_missing() >= 1);
    let mut a8_bsc = Gf8AfftBatchDecodeScratch::new();
    a8_bdec.decode_into(&a8_rx, &mut out).unwrap();
    assert_eq!(out, data);
    a8_bdec
        .decode_into_with(&a8_rx, &mut out, &mut a8_bsc)
        .unwrap();
    assert_eq!(out, data);
    let mut a8_plan = a8_bdec.prepare_decode(&indices).unwrap();
    assert_eq!((a8_plan.k(), a8_plan.m(), a8_plan.symbol_len()), (k, m, s));
    assert_eq!(a8_plan.erasure_count(), 2);
    assert_eq!(a8_plan.missing_indices(), &[0, 1]);
    let _ = a8_plan.path();
    a8_plan.decode_into(&a8_rx, &mut out).unwrap();
    assert_eq!(out, data);

    let a16_enc = Gf16AfftEncoder::new(k, m, s).unwrap();
    check_coded(&a16_enc, k, m, s);
    assert_eq!((a16_enc.padded_k(), a16_enc.transform_size()), (8, 16));
    let mut a16_repairs = vec![0u8; m * s];
    let mut a16_esc = a16_enc.scratch();
    a16_enc.encode_into(&data, &mut a16_repairs).unwrap();
    a16_enc
        .encode_into_with(&data, &mut a16_repairs, &mut a16_esc)
        .unwrap();
    let a16_rx: Vec<(usize, &[u8])> = (2..k)
        .map(|i| (i, &data[i * s..(i + 1) * s]))
        .chain((0..2).map(|j| (k + j, &a16_repairs[j * s..(j + 1) * s])))
        .collect();

    let mut a16_dec = Gf16AfftDecoder::new(k, m, s).unwrap();
    check_coded(&a16_dec, k, m, s);
    assert_eq!((a16_dec.padded_k(), a16_dec.transform_size()), (8, 16));
    let mut a16_dsc = Gf16AfftDecodeScratch::new();
    for &(i, p) in &a16_rx {
        a16_dec.push(i, p).unwrap();
    }
    assert!(a16_dec.is_complete());
    assert!(a16_dec.has_symbol(k));
    assert_eq!(a16_dec.rank(), k);
    assert_eq!(a16_dec.received(), k);
    a16_dec.finalize_into(&mut out).unwrap();
    assert_eq!(out, data);
    a16_dec.finalize_into_with(&mut out, &mut a16_dsc).unwrap();
    assert_eq!(out, data);
    a16_dec.reset();
    for &(i, p) in &a16_rx {
        a16_dec.push(i, p).unwrap();
    }
    assert_eq!(a16_dec.finalize().unwrap(), data);

    let mut a16_bdec = Gf16AfftBatchDecoder::new(k, m, s).unwrap();
    check_coded(&a16_bdec, k, m, s);
    assert_eq!(a16_bdec.transform_size(), 16);
    assert!(a16_bdec.targeted_max_missing() >= 1);
    let mut a16_bsc = Gf16AfftBatchDecodeScratch::new();
    a16_bdec.decode_into(&a16_rx, &mut out).unwrap();
    assert_eq!(out, data);
    a16_bdec
        .decode_into_with(&a16_rx, &mut out, &mut a16_bsc)
        .unwrap();
    assert_eq!(out, data);
    let mut a16_plan = a16_bdec.prepare_decode(&indices).unwrap();
    assert_eq!(
        (a16_plan.k(), a16_plan.m(), a16_plan.symbol_len()),
        (k, m, s)
    );
    assert_eq!(a16_plan.erasure_count(), 2);
    assert_eq!(a16_plan.missing_indices(), &[0, 1]);
    let _ = a16_plan.path();
    a16_plan.decode_into(&a16_rx, &mut out).unwrap();
    assert_eq!(out, data);
}

#[test]
fn any_enums_exercise_all_arms_and_accessors() {
    let (k, m, s) = (8usize, 4usize, 16usize);
    let data = sample_data(k, s);
    let mut out = vec![0u8; k * s];
    let mut repairs = vec![0u8; m * s];

    for engine in [
        Engine::StandardCauchy,
        Engine::GoodCauchy,
        Engine::Tower,
        Engine::Gf8Afft,
        Engine::Gf16Afft,
    ] {
        let profile = Profile::resolve(engine, k, m, s).unwrap();
        if let Ok(enc) = batch_encoder(&profile) {
            let _: &AnyBatchEncoder = &enc;
            check_coded(&enc, k, m, s);
            let mut sc: AnyEncodeScratch = enc.scratch();
            enc.encode_into(&data, &mut repairs).unwrap();
            enc.encode_into_with(&data, &mut repairs, &mut sc).unwrap();
        }
        if let Ok(mut inc) = incremental_encoder(&profile) {
            let _: &AnyIncrementalEncoder = &inc;
            check_coded(&inc, k, m, s);
            for i in 0..k {
                inc.feed(i, &data[i * s..(i + 1) * s]).unwrap();
            }
            assert_eq!(inc.fed_count(), k);
            for j in 0..m {
                repairs[j * s..(j + 1) * s].copy_from_slice(inc.repair(j).unwrap());
            }
            inc.reset();
            assert_eq!(inc.fed_count(), 0);
        }

        let rx: Vec<(usize, &[u8])> = (1..k)
            .map(|i| (i, &data[i * s..(i + 1) * s]))
            .chain(core::iter::once((k, &repairs[..s])))
            .collect();

        let mut dec: AnyDecoder = decoder(&profile).unwrap();
        check_coded(&dec, k, m, s);
        let mut dsc: AnyDecodeScratch = Decoder::scratch(&dec);
        for &(i, p) in &rx {
            dec.push(i, p).unwrap();
        }
        assert!(dec.is_complete());
        assert_eq!(dec.rank(), k);
        assert_eq!(dec.received(), k);
        dec.finalize_into(&mut out).unwrap();
        assert_eq!(out, data);
        dec.finalize_into_with(&mut out, &mut dsc).unwrap();
        assert_eq!(out, data);
        dec.reset();
        assert_eq!(dec.rank(), 0);
        for &(i, p) in &rx {
            dec.push(i, p).unwrap();
        }
        assert_eq!(dec.finalize().unwrap(), data);

        let mut bdec: AnyBatchDecoder = batch_decoder(&profile).unwrap();
        check_coded(&bdec, k, m, s);
        let mut bsc: AnyBatchDecodeScratch = bdec.scratch();
        bdec.decode_into(&rx, &mut out).unwrap();
        assert_eq!(out, data);
        bdec.decode_into_with(&rx, &mut out, &mut bsc).unwrap();
        assert_eq!(out, data);
    }
}

#[test]
fn afft_and_batch_edge_error_paths() {
    // Exercise locator-path streaming decode on a large erasure count and
    // error branches for AFFT and Cauchy decoders.
    let (k, m, s) = (16usize, 16usize, 64usize);
    let data = sample_data(k, s);
    let enc = Gf8AfftEncoder::new(k, m, s).unwrap();
    let mut repairs = vec![0u8; m * s];
    enc.encode_into(&data, &mut repairs).unwrap();

    let mut dec = Gf8AfftDecoder::new(k, m, s).unwrap();
    assert!(matches!(
        dec.push(k + m, &data[..s]),
        Err(DecodeError::IndexOutOfRange { .. })
    ));
    assert!(matches!(
        dec.push(0, &data[..s - 1]),
        Err(DecodeError::WrongPayloadLen { .. })
    ));
    assert!(matches!(
        dec.finalize_into(&mut vec![0u8; k * s]),
        Err(DecodeError::InsufficientRank { .. })
    ));
    // All data symbols erased -> forces locator path in finalize_complete_into.
    for j in 0..m {
        dec.push(k + j, &repairs[j * s..(j + 1) * s]).unwrap();
    }
    let mut out = vec![0u8; k * s];
    dec.finalize_into(&mut out).unwrap();
    assert_eq!(out, data);
    assert!(matches!(
        dec.finalize_into(&mut out[..k * s - 1]),
        Err(DecodeError::WrongOutputLen { .. })
    ));
    // Push duplicates until TooManySymbols cap.
    for _ in 0..k {
        let _ = dec.push(k, &repairs[..s]).unwrap();
    }
    assert!(matches!(
        dec.push(k, &repairs[..s]),
        Err(DecodeError::TooManySymbols { .. })
    ));

    let other = Gf8AfftDecoder::new(8, 4, s).unwrap();
    let mut wrong_sc = Decoder::scratch(&other);
    assert_eq!(
        dec.finalize_into_with(&mut out, &mut wrong_sc),
        Err(DecodeError::ScratchMismatch)
    );

    // Zero-erasure fast path on Cauchy batch + prepared plan.
    let mut gcb = GoodCauchyBatchDecoder::new(8, 4, 16).unwrap();
    let d8 = sample_data(8, 16);
    let rx8: Vec<(usize, &[u8])> = (0..8).map(|i| (i, &d8[i * 16..(i + 1) * 16])).collect();
    let mut o8 = vec![0u8; 8 * 16];
    gcb.decode_into(&rx8, &mut o8).unwrap();
    assert_eq!(o8, d8);
    gcb.reconstruct_missing_into(&rx8, &mut []).unwrap();
    let mut p0 = gcb.prepare_decode(&[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
    p0.reconstruct_missing_into(&rx8, &mut []).unwrap();
    p0.decode_into(&rx8, &mut o8).unwrap();
    assert_eq!(o8, d8);
    assert!(matches!(
        gcb.prepare_decode(&[0, 1]),
        Err(DecodeError::WrongCount { .. })
    ));
    assert!(matches!(
        gcb.prepare_decode(&[0, 1, 2, 3, 4, 5, 6, 12]),
        Err(DecodeError::IndexOutOfRange { .. })
    ));
    assert!(matches!(
        gcb.prepare_decode(&[0, 1, 2, 3, 4, 5, 6, 6]),
        Err(DecodeError::DuplicateIndex { .. })
    ));
    // Single-erasure fast path in DecodePlan::decode_into + batch.
    let enc8 = GoodCauchyBatchEncoder::new(8, 4, 16).unwrap();
    let mut rep8 = vec![0u8; 4 * 16];
    enc8.encode_into(&d8, &mut rep8).unwrap();
    let rx1: Vec<(usize, &[u8])> = (1..8)
        .map(|i| (i, &d8[i * 16..(i + 1) * 16]))
        .chain(core::iter::once((8, &rep8[..16])))
        .collect();
    let mut p1 = gcb.prepare_decode(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    p1.decode_into(&rx1, &mut o8).unwrap();
    assert_eq!(o8, d8);
    assert!(matches!(
        p1.decode_into(&rx1[..7], &mut o8),
        Err(DecodeError::WrongCount { .. })
    ));
    assert!(matches!(
        p1.decode_into(&rx1, &mut o8[..127]),
        Err(DecodeError::WrongOutputLen { .. })
    ));
    assert!(matches!(
        p1.decode_into(
            &[
                (12, &d8[..16]),
                (2, &d8[32..48]),
                (3, &d8[48..64]),
                (4, &d8[64..80]),
                (5, &d8[80..96]),
                (6, &d8[96..112]),
                (7, &d8[112..128]),
                (8, &rep8[..16]),
            ],
            &mut o8,
        ),
        Err(DecodeError::IndexOutOfRange { .. })
    ));
    assert!(matches!(
        p1.decode_into(
            &[
                (1, &d8[16..32]),
                (1, &d8[16..32]),
                (3, &d8[48..64]),
                (4, &d8[64..80]),
                (5, &d8[80..96]),
                (6, &d8[96..112]),
                (7, &d8[112..128]),
                (8, &rep8[..16]),
            ],
            &mut o8,
        ),
        Err(DecodeError::DuplicateIndex { .. })
    ));
    assert!(matches!(
        p1.decode_into(
            &[
                (1, &d8[16..31]),
                (2, &d8[32..48]),
                (3, &d8[48..64]),
                (4, &d8[64..80]),
                (5, &d8[80..96]),
                (6, &d8[96..112]),
                (7, &d8[112..128]),
                (8, &rep8[..16]),
            ],
            &mut o8,
        ),
        Err(DecodeError::WrongPayloadLen { .. })
    ));
    assert!(matches!(
        p1.reconstruct_missing_into(&rx1[..7], &mut [0u8; 16]),
        Err(DecodeError::WrongCount { .. })
    ));
    assert!(matches!(
        gcb.decode_into(
            &[
                (12, &d8[..16]),
                (2, &d8[32..48]),
                (3, &d8[48..64]),
                (4, &d8[64..80]),
                (5, &d8[80..96]),
                (6, &d8[96..112]),
                (7, &d8[112..128]),
                (8, &rep8[..16]),
            ],
            &mut o8,
        ),
        Err(DecodeError::IndexOutOfRange { .. })
    ));
    assert!(matches!(
        gcb.decode_into(
            &[
                (1, &d8[16..32]),
                (1, &d8[16..32]),
                (3, &d8[48..64]),
                (4, &d8[64..80]),
                (5, &d8[80..96]),
                (6, &d8[96..112]),
                (7, &d8[112..128]),
                (8, &rep8[..16]),
            ],
            &mut o8,
        ),
        Err(DecodeError::DuplicateIndex { .. })
    ));
    assert!(matches!(
        gcb.decode_into(
            &[
                (1, &d8[16..31]),
                (2, &d8[32..48]),
                (3, &d8[48..64]),
                (4, &d8[64..80]),
                (5, &d8[80..96]),
                (6, &d8[96..112]),
                (7, &d8[112..128]),
                (8, &rep8[..16]),
            ],
            &mut o8,
        ),
        Err(DecodeError::WrongPayloadLen { .. })
    ));

    // Tower TooManySymbols branch.
    let mut tw = TowerDecoder::new(2, 1, 2).unwrap();
    tw.push(0, &[1, 2]).unwrap();
    tw.push(0, &[1, 2]).unwrap();
    tw.push(1, &[3, 4]).unwrap();
    assert!(matches!(
        tw.push(0, &[1, 2]),
        Err(DecodeError::TooManySymbols { .. })
    ));

    // AFFT batch plan error branches.
    let ab = Gf8AfftBatchDecoder::new(4, 2, 8).unwrap();
    assert!(matches!(
        ab.prepare_decode(&[0, 1]),
        Err(DecodeError::WrongCount { .. })
    ));
    assert!(matches!(
        ab.prepare_decode(&[0, 1, 2, 6]),
        Err(DecodeError::IndexOutOfRange { .. })
    ));
    assert!(matches!(
        ab.prepare_decode(&[0, 1, 1, 4]),
        Err(DecodeError::DuplicateIndex { .. })
    ));
    let mut ap = ab.prepare_decode(&[2, 3, 4, 5]).unwrap();
    let p8 = [0u8; 8];
    let mut o32 = [0u8; 32];
    assert!(matches!(
        ap.decode_into(&[(2, &p8)], &mut o32),
        Err(DecodeError::WrongCount { .. })
    ));
    assert!(matches!(
        ap.decode_into(&[(2, &p8), (3, &p8), (4, &p8), (5, &p8)], &mut o32[..31]),
        Err(DecodeError::WrongOutputLen { .. })
    ));
    assert!(matches!(
        ap.decode_into(&[(2, &p8), (3, &p8), (4, &p8), (6, &p8)], &mut o32),
        Err(DecodeError::IndexOutOfRange { .. })
    ));
    assert!(matches!(
        ap.decode_into(&[(2, &p8), (2, &p8), (4, &p8), (5, &p8)], &mut o32),
        Err(DecodeError::DuplicateIndex { .. })
    ));
    assert!(matches!(
        ap.decode_into(&[(2, &p8[..7]), (3, &p8), (4, &p8), (5, &p8)], &mut o32),
        Err(DecodeError::WrongPayloadLen { .. })
    ));
}
