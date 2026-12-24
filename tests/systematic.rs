//! Every engine produces systematic output: symbols `0..k` are the input data
//! verbatim, and only symbols `k..k + m` carry redundancy.

use streaming_rs::codec::{BatchDecoder, BatchEncoder, Decoder, IncrementalEncoder};
use streaming_rs::decode::{batch_decoder, decoder};
use streaming_rs::encode::{batch_encoder, incremental_encoder};
use streaming_rs::profile::{Engine, Field, Profile};
use streaming_rs::transport::SymbolSink;

const ENGINES: &[Engine] = &[
    Engine::StandardCauchy,
    Engine::GoodCauchy,
    Engine::Tower,
    Engine::Gf8Afft,
    Engine::Gf16Afft,
];

fn sample_data(k: usize, symbol_len: usize) -> Vec<u8> {
    (0..k * symbol_len)
        .map(|index| (index.wrapping_mul(167).wrapping_add(29)) as u8)
        .collect()
}

fn encode_repairs(profile: &Profile, data: &[u8]) -> Vec<u8> {
    let (k, m, symbol_len) = (profile.k(), profile.m(), profile.symbol_len());
    let mut repairs = vec![0u8; m * symbol_len];

    if let Ok(encoder) = batch_encoder(profile) {
        let mut scratch = BatchEncoder::scratch(&encoder);
        encoder
            .encode_into_with(data, &mut repairs, &mut scratch)
            .unwrap();
    } else if let Ok(mut encoder) = incremental_encoder(profile) {
        for index in 0..k {
            encoder
                .feed(index, &data[index * symbol_len..(index + 1) * symbol_len])
                .unwrap();
        }
        for index in 0..m {
            repairs[index * symbol_len..(index + 1) * symbol_len]
                .copy_from_slice(encoder.repair(index).unwrap());
        }
    } else {
        panic!("{:?} exposes no encode mode", profile.engine());
    }

    repairs
}

fn assert_data_passes_through(engine: Engine, k: usize, m: usize, symbol_len: usize) {
    let profile = Profile::resolve(engine, k, m, symbol_len).unwrap();
    let data = sample_data(k, symbol_len);
    let symbols: Vec<&[u8]> = data.chunks_exact(symbol_len).collect();
    let received: Vec<(usize, &[u8])> = (0..k).map(|index| (index, symbols[index])).collect();

    let mut streaming = decoder(&profile).unwrap();
    let mut stream_out = vec![0u8; k * symbol_len];
    for &(index, payload) in &received {
        streaming.push(index, payload).unwrap();
    }
    streaming.finalize_into(&mut stream_out).unwrap();
    assert_eq!(stream_out, data);

    let mut batch = batch_decoder(&profile).unwrap();
    let mut batch_out = vec![0u8; k * symbol_len];
    batch.decode_into(&received, &mut batch_out).unwrap();
    assert_eq!(batch_out, data);
}

fn assert_repairs_agree_with_data(engine: Engine, k: usize, m: usize, symbol_len: usize) {
    let profile = Profile::resolve(engine, k, m, symbol_len).unwrap();
    let data = sample_data(k, symbol_len);
    let repairs = encode_repairs(&profile, &data);

    let mut word: Vec<&[u8]> = data.chunks_exact(symbol_len).collect();
    word.extend(repairs.chunks_exact(symbol_len));

    for missing in 1..=m {
        let indices: Vec<usize> = (missing..k).chain(k..k + missing).collect();
        let received: Vec<(usize, &[u8])> =
            indices.iter().map(|&index| (index, word[index])).collect();

        let mut batch = batch_decoder(&profile).unwrap();
        let mut out = vec![0u8; k * symbol_len];
        batch.decode_into(&received, &mut out).unwrap();
        assert_eq!(out, data);
    }
}

#[test]
fn data_symbols_pass_through_every_engine() {
    for &engine in ENGINES {
        for &symbol_len in &[2usize, 16, 64, 1000] {
            assert_data_passes_through(engine, 8, 4, symbol_len);
        }
        assert_data_passes_through(engine, 1, 1, 64);
        assert_data_passes_through(engine, 2, 6, 64);
    }
}

#[test]
fn repairs_reconstruct_the_systematic_symbols() {
    for &engine in ENGINES {
        assert_repairs_agree_with_data(engine, 8, 4, 64);
        assert_repairs_agree_with_data(engine, 3, 2, 16);
        assert_repairs_agree_with_data(engine, 16, 4, 1000);
    }
}

#[test]
fn recommended_engines_are_systematic() {
    for &field in &[Field::Gf256, Field::Gf65536] {
        for &(k, m) in &[(8usize, 4usize), (200, 50), (16, 16)] {
            let profile = Profile::recommended(field, k, m, 64).unwrap();
            assert!(ENGINES.contains(&profile.engine()));
            assert_data_passes_through(profile.engine(), k, m, 64);
        }
    }
}

#[test]
fn engine_list_is_exhaustive() {
    for &engine in ENGINES {
        let _: Field = engine.field();
    }
    fn assert_registered(engine: Engine) -> bool {
        match engine {
            Engine::StandardCauchy
            | Engine::GoodCauchy
            | Engine::Tower
            | Engine::Gf8Afft
            | Engine::Gf16Afft => ENGINES.contains(&engine),
        }
    }
    for &engine in ENGINES {
        assert!(assert_registered(engine), "{engine:?} not registered");
    }
    assert_eq!(ENGINES.len(), 5);
}
