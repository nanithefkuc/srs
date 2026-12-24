//! Reachability checks for the sole unstable facade (`streaming_rs::internals`).

#![cfg(feature = "internals")]

use fgf::Elem;
use streaming_rs::codec::{BatchEncoder, Decoder};
use streaming_rs::decode::{Gf8AfftDecoder, Gf16AfftDecoder, RecipeCache};
use streaming_rs::encode::{Gf8AfftEncoder, Gf16AfftEncoder};
use streaming_rs::profile::Engine;
use streaming_rs::transport::SymbolSink;
use streaming_rs::wire::{Gf256, Gf65536};

#[test]
fn backend_facade_uses_public_fgf_queries() {
    use streaming_rs::internals::backend::{
        Backend, backend_for, gf256_backend, gf65536_backend, payload_backend,
    };

    let host = payload_backend();
    assert!(Backend::ALL.contains(&host));
    assert_eq!(gf256_backend(), backend_for::<Gf256>());
    assert_eq!(gf65536_backend(), backend_for::<Gf65536>());
    assert!(gf256_backend() >= host);
    assert!(gf65536_backend() >= host);
}

#[test]
fn codec_cauchy_payload_and_tower_wrappers_resolve() {
    let profile = streaming_rs::internals::codec::profile_from_parts(Engine::Gf16Afft, 4, 2, 8);
    assert_eq!(profile.engine(), Engine::Gf16Afft);
    assert_eq!(
        streaming_rs::internals::codec::engine_capacity(Engine::GoodCauchy),
        255
    );
    assert_eq!(
        streaming_rs::internals::codec::engine_capacity(Engine::StandardCauchy),
        256
    );

    assert_ne!(
        streaming_rs::internals::cauchy::standard_x_at(4, 2, 0),
        streaming_rs::internals::cauchy::standard_y_at(4, 2, 0)
    );
    assert_ne!(
        streaming_rs::internals::cauchy::good_x_at(4, 2, 0),
        streaming_rs::internals::cauchy::good_y_at(4, 2, 0)
    );
    assert_eq!(streaming_rs::internals::cauchy::good_exp_table().len(), 255);
    assert_eq!(streaming_rs::internals::cauchy::good_exp(0), 1);
    assert_eq!(
        streaming_rs::internals::cauchy::tower_power(0),
        Elem::<Gf65536>::ONE
    );

    let mut dst = [0u8; 4];
    streaming_rs::internals::payload::xor_scaled_bytes(&mut dst, Elem::<Gf256>::ONE, &[1, 2, 3, 4]);
    assert_eq!(dst, [1, 2, 3, 4]);
    let mut rows = [0u8; 8];
    streaming_rs::internals::payload::xor_scaled_bytes_rows(
        &mut rows,
        4,
        &[Elem::<Gf256>::ONE, Elem::<Gf256>::ZERO],
        &[5, 6, 7, 8],
    );
    assert_eq!(&rows[..4], &[5, 6, 7, 8]);
    let mut matrix_rows = [0u8; 4];
    let c = [Elem::<Gf256>::ONE];
    streaming_rs::internals::payload::xor_scaled_bytes_rows_terms(
        &mut matrix_rows,
        4,
        1,
        &[(&c, &[1, 2, 3, 4])],
    );
    assert_eq!(matrix_rows, [1, 2, 3, 4]);

    let mut values = [Elem::<Gf65536>::ONE, Elem::<Gf65536>::from_raw(0x1234)];
    streaming_rs::internals::tower::batch_invert_assign(&mut values);
    assert_eq!(values[0], Elem::<Gf65536>::ONE);
    assert_eq!(
        values[1].mul(Elem::<Gf65536>::from_raw(0x1234)),
        Elem::<Gf65536>::ONE
    );
}

#[test]
fn recipe_cache_ext_and_afft_wrappers_resolve() {
    use streaming_rs::internals::decoder::{MAX_SOURCES, RecipeCacheExt};

    const { assert!(MAX_SOURCES >= 256) };
    let mut cache = RecipeCache::new(3);
    assert_eq!(RecipeCacheExt::capacity(&cache), 3);
    RecipeCacheExt::set_capacity(&mut cache, 4);
    assert_eq!(RecipeCacheExt::capacity(&cache), 4);
    assert!(RecipeCacheExt::entries(&cache).is_empty());
    assert!(RecipeCacheExt::entries_mut(&mut cache).is_empty());
    assert!(RecipeCacheExt::last(&cache).is_none());
    assert!(RecipeCacheExt::last_mut(&mut cache).is_none());
    RecipeCacheExt::reset_statistics(&mut cache);

    assert!(streaming_rs::internals::afft::gf8_targeted_max_missing(8, 16, 1400) > 0);
    assert!(streaming_rs::internals::afft::gf16_targeted_max_missing(8, 16, 1400) > 0);

    let (k, m, s) = (8usize, 4usize, 64usize);
    let data: Vec<u8> = (0..k * s).map(|i| (i % 251) as u8).collect();

    let e8 = Gf8AfftEncoder::new(k, m, s).unwrap();
    let mut sc8 = e8.scratch();
    let mut r8 = vec![0u8; m * s];
    let mut r8_w = vec![0u8; m * s];
    e8.encode_into_with(&data, &mut r8, &mut sc8).unwrap();
    streaming_rs::internals::afft::gf8_encode_with_width(&e8, &data, &mut r8_w, &mut sc8, 32);
    assert_eq!(r8, r8_w);

    let mut d8 = Gf8AfftDecoder::new(k, m, s).unwrap();
    for i in 1..k {
        d8.push(i, &data[i * s..(i + 1) * s]).unwrap();
    }
    d8.push(k, &r8[..s]).unwrap();
    let mut dsc8 = d8.scratch();
    let mut out8 = vec![0u8; k * s];
    assert_eq!(
        streaming_rs::internals::afft::gf8_finalize_complete_into(&d8, &mut out8, &mut dsc8)
            .unwrap(),
        1
    );
    assert_eq!(out8, data);
    streaming_rs::internals::afft::gf8_finalize_targeted_into(&d8, &mut out8, &mut dsc8).unwrap();
    assert_eq!(out8, data);
    streaming_rs::internals::afft::gf8_finalize_locator_into(&d8, &mut out8, &mut dsc8).unwrap();
    assert_eq!(out8, data);

    let e16 = Gf16AfftEncoder::new(k, m, s).unwrap();
    let mut sc16 = e16.scratch();
    let mut r16 = vec![0u8; m * s];
    let mut r16_w = vec![0u8; m * s];
    e16.encode_into_with(&data, &mut r16, &mut sc16).unwrap();
    streaming_rs::internals::afft::gf16_encode_with_width(&e16, &data, &mut r16_w, &mut sc16, 32);
    assert_eq!(r16, r16_w);

    let mut d16 = Gf16AfftDecoder::new(k, m, s).unwrap();
    for i in 1..k {
        d16.push(i, &data[i * s..(i + 1) * s]).unwrap();
    }
    d16.push(k, &r16[..s]).unwrap();
    let mut dsc16 = d16.scratch();
    let mut out16 = vec![0u8; k * s];
    assert_eq!(
        streaming_rs::internals::afft::gf16_finalize_complete_into(&d16, &mut out16, &mut dsc16)
            .unwrap(),
        1
    );
    assert_eq!(out16, data);
    streaming_rs::internals::afft::gf16_finalize_targeted_into(&d16, &mut out16, &mut dsc16)
        .unwrap();
    assert_eq!(out16, data);
    streaming_rs::internals::afft::gf16_finalize_locator_into(&d16, &mut out16, &mut dsc16)
        .unwrap();
    assert_eq!(out16, data);

    #[cfg(feature = "std")]
    {
        let p8 = streaming_rs::internals::afft::shared_gf8_plan(4);
        assert_eq!(p8.size(), 4);
        let p16 = streaming_rs::internals::afft::shared_gf16_plan(4);
        assert_eq!(p16.size(), 4);
    }
}
