//! Allocation contracts for reusable `streaming-rs-codec` facades.
//!
//! Distinguishes honestly between:
//! - warm repeated-pattern steady state (zero allocations across all 5 engines,
//!   both streaming and batch);
//! - unseen erasure patterns with max-prepared scratch (zero allocations for
//!   Cauchy batch, Tower streaming, and AFFT batch/streaming decoders);
//! - cold `RecipeCache` insertion on GF(256) streaming decoders (allocates the
//!   newly cached `Arc<ReconstructionRecipe>` entry once per unseen pattern).
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use streaming_rs::codec::{BatchDecoder, BatchEncoder, Decoder, IncrementalEncoder};
use streaming_rs::decode::{
    Gf8AfftBatchDecoder, Gf16AfftBatchDecoder, GoodCauchyBatchDecoder, RecoveryPath,
    StandardCauchyBatchDecoder, batch_decoder, decoder,
};
use streaming_rs::encode::{Gf8AfftEncoder, Gf16AfftEncoder, batch_encoder, incremental_encoder};
use streaming_rs::profile::{Engine, Profile};
use streaming_rs::transport::SymbolSink;

struct CountingAllocator;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn record_alloc() {
    if COUNTING.with(Cell::get) {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
    }
}

fn start_counting() {
    ALLOCATIONS.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
}

fn stop_counting() -> usize {
    COUNTING.with(|c| c.set(false));
    ALLOCATIONS.with(Cell::get)
}

// SINCE: CountingAllocator only increments a const-initialized thread-local
// counter and forwards every allocation call directly to `System` with
// unchanged `(ptr, layout)` invariants.
// THUS: Forwarding preserves `GlobalAlloc` soundness and never re-enters `alloc`.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn make_word(profile: &Profile, data: &[u8]) -> Vec<Vec<u8>> {
    let (k, m, s) = (profile.k(), profile.m(), profile.symbol_len());
    let mut repairs = vec![0u8; m * s];
    if let Ok(enc) = batch_encoder(profile) {
        let mut sc = enc.scratch();
        enc.encode_into_with(data, &mut repairs, &mut sc).unwrap();
    } else {
        let mut inc = incremental_encoder(profile).unwrap();
        for i in 0..k {
            inc.feed(i, &data[i * s..(i + 1) * s]).unwrap();
        }
        for j in 0..m {
            repairs[j * s..(j + 1) * s].copy_from_slice(inc.repair(j).unwrap());
        }
    }
    let mut word: Vec<Vec<u8>> = data.chunks_exact(s).map(<[u8]>::to_vec).collect();
    word.extend(repairs.chunks_exact(s).map(<[u8]>::to_vec));
    word
}

fn assert_warm_zero_alloc_case(engine: Engine, k: usize, m: usize, s: usize, missing: usize) {
    let profile = Profile::resolve(engine, k, m, s).unwrap();
    let data: Vec<u8> = (0..k * s)
        .map(|i| (i.wrapping_mul(131) + 7) as u8)
        .collect();
    let word = make_word(&profile, &data);
    let mut repairs = vec![0u8; m * s];

    let mut block_encoder = batch_encoder(&profile).ok();
    let mut encode_scratch = block_encoder.as_ref().map(BatchEncoder::scratch);
    let mut stream_encoder = incremental_encoder(&profile).ok();
    if let (Some(enc), Some(sc)) = (&mut block_encoder, &mut encode_scratch) {
        enc.encode_into_with(&data, &mut repairs, sc).unwrap();
    } else if let Some(enc) = &mut stream_encoder {
        for i in 0..k {
            enc.feed(i, &data[i * s..(i + 1) * s]).unwrap();
        }
        enc.reset();
    }

    let indices: Vec<usize> = (missing..k).chain(k..k + missing).collect();
    let received: Vec<(usize, &[u8])> = indices.iter().map(|&i| (i, word[i].as_slice())).collect();

    let mut streaming = decoder(&profile).unwrap();
    let mut stream_scratch = Decoder::scratch(&streaming);
    let mut stream_out = vec![0u8; k * s];
    for &(idx, payload) in &received {
        streaming.push(idx, payload).unwrap();
    }
    streaming
        .finalize_into_with(&mut stream_out, &mut stream_scratch)
        .unwrap();
    streaming.reset();

    let mut batch = batch_decoder(&profile).unwrap();
    let mut batch_scratch = BatchDecoder::scratch(&batch);
    let mut batch_out = vec![0u8; k * s];
    batch
        .decode_into_with(&received, &mut batch_out, &mut batch_scratch)
        .unwrap();

    start_counting();
    if let (Some(enc), Some(sc)) = (&mut block_encoder, &mut encode_scratch) {
        enc.encode_into_with(
            std::hint::black_box(&data),
            std::hint::black_box(&mut repairs),
            std::hint::black_box(sc),
        )
        .unwrap();
    }
    if let Some(enc) = &mut stream_encoder {
        enc.reset();
        for i in 0..k {
            enc.feed(i, std::hint::black_box(&data[i * s..(i + 1) * s]))
                .unwrap();
        }
    }
    for &(idx, payload) in std::hint::black_box(&received) {
        streaming.push(idx, payload).unwrap();
    }
    streaming
        .finalize_into_with(
            std::hint::black_box(&mut stream_out),
            std::hint::black_box(&mut stream_scratch),
        )
        .unwrap();
    batch
        .decode_into_with(
            std::hint::black_box(&received),
            std::hint::black_box(&mut batch_out),
            std::hint::black_box(&mut batch_scratch),
        )
        .unwrap();
    let allocations = stop_counting();

    assert_eq!(allocations, 0, "warm {engine:?} k={k} m={m} r={missing}");
    assert_eq!(stream_out, data);
    assert_eq!(batch_out, data);
}

fn assert_unseen_pattern_zero_alloc_with_prepared_scratch(
    engine: Engine,
    k: usize,
    m: usize,
    s: usize,
    warm_missing: usize,
    unseen_missing: usize,
) {
    let profile = Profile::resolve(engine, k, m, s).unwrap();
    let data: Vec<u8> = (0..k * s)
        .map(|i| (i.wrapping_mul(173) + 19) as u8)
        .collect();
    let word = make_word(&profile, &data);

    let warm_indices: Vec<usize> = (warm_missing..k).chain(k..k + warm_missing).collect();
    let warm_rx: Vec<(usize, &[u8])> = warm_indices
        .iter()
        .map(|&i| (i, word[i].as_slice()))
        .collect();
    // Distinct unseen pattern: drop the trailing systematic positions and use
    // the highest repair indices.
    let unseen_indices: Vec<usize> = (0..k - unseen_missing)
        .chain(k + m - unseen_missing..k + m)
        .collect();
    let unseen_rx: Vec<(usize, &[u8])> = unseen_indices
        .iter()
        .map(|&i| (i, word[i].as_slice()))
        .collect();

    let mut batch = batch_decoder(&profile).unwrap();
    let mut batch_scratch = BatchDecoder::scratch(&batch);
    let mut out = vec![0u8; k * s];
    batch
        .decode_into_with(&warm_rx, &mut out, &mut batch_scratch)
        .unwrap();

    start_counting();
    batch
        .decode_into_with(
            std::hint::black_box(&unseen_rx),
            std::hint::black_box(&mut out),
            std::hint::black_box(&mut batch_scratch),
        )
        .unwrap();
    let batch_allocs = stop_counting();
    assert_eq!(
        batch_allocs, 0,
        "unseen batch {engine:?} k={k} m={m} warm={warm_missing} unseen={unseen_missing}"
    );
    assert_eq!(out, data);

    // Streaming decoders: Tower and AFFT allocate 0 bytes even on unseen
    // patterns with max-prepared scratch. GF(256) Cauchy `RecipeCache` inserts
    // a freshly constructed `Arc<ReconstructionRecipe>` on a cold cache miss;
    // verify that distinction honestly.
    let mut streaming = decoder(&profile).unwrap();
    let mut stream_scratch = Decoder::scratch(&streaming);
    for &(idx, payload) in &warm_rx {
        streaming.push(idx, payload).unwrap();
    }
    streaming
        .finalize_into_with(&mut out, &mut stream_scratch)
        .unwrap();
    streaming.reset();
    for &(idx, payload) in &unseen_rx {
        streaming.push(idx, payload).unwrap();
    }
    start_counting();
    streaming
        .finalize_into_with(
            std::hint::black_box(&mut out),
            std::hint::black_box(&mut stream_scratch),
        )
        .unwrap();
    let stream_allocs = stop_counting();
    assert_eq!(out, data);
    match engine {
        Engine::StandardCauchy | Engine::GoodCauchy => {
            assert!(
                stream_allocs > 0,
                "cold RecipeCache insertion for {engine:?} is expected to allocate the cached recipe"
            );
        }
        Engine::Tower | Engine::Gf8Afft | Engine::Gf16Afft => {
            assert_eq!(
                stream_allocs, 0,
                "unseen streaming {engine:?} k={k} m={m} warm={warm_missing} unseen={unseen_missing}"
            );
        }
    }
}

fn assert_reconstruct_missing_and_plans_zero_alloc() {
    let (k, m, s, missing) = (16usize, 8usize, 63usize, 5usize);
    let data: Vec<u8> = (0..k * s)
        .map(|i| (i.wrapping_mul(131) + 7) as u8)
        .collect();
    let std_profile = Profile::resolve(Engine::StandardCauchy, k, m, s).unwrap();
    let good_profile = Profile::resolve(Engine::GoodCauchy, k, m, s).unwrap();
    let std_word = make_word(&std_profile, &data);
    let good_word = make_word(&good_profile, &data);
    let indices: Vec<usize> = (missing..k).chain(k..k + missing).collect();
    let std_rx: Vec<(usize, &[u8])> = indices
        .iter()
        .map(|&i| (i, std_word[i].as_slice()))
        .collect();
    let good_rx: Vec<(usize, &[u8])> = indices
        .iter()
        .map(|&i| (i, good_word[i].as_slice()))
        .collect();

    let sdec = StandardCauchyBatchDecoder::new(k, m, s).unwrap();
    let mut ssc = sdec.scratch();
    let mut splan = sdec.prepare_decode(&indices).unwrap();
    let gdec = GoodCauchyBatchDecoder::new(k, m, s).unwrap();
    let mut gsc = gdec.scratch();
    let mut gplan = gdec.prepare_decode(&indices).unwrap();
    let mut miss_out = vec![0u8; missing * s];
    let mut full_out = vec![0u8; k * s];
    sdec.reconstruct_missing_into_with(&std_rx, &mut miss_out, &mut ssc)
        .unwrap();
    gdec.reconstruct_missing_into_with(&good_rx, &mut miss_out, &mut gsc)
        .unwrap();

    start_counting();
    sdec.reconstruct_missing_into_with(
        std::hint::black_box(&std_rx),
        std::hint::black_box(&mut miss_out),
        std::hint::black_box(&mut ssc),
    )
    .unwrap();
    splan
        .reconstruct_missing_into(
            std::hint::black_box(&std_rx),
            std::hint::black_box(&mut miss_out),
        )
        .unwrap();
    splan
        .decode_into(
            std::hint::black_box(&std_rx),
            std::hint::black_box(&mut full_out),
        )
        .unwrap();
    gdec.reconstruct_missing_into_with(
        std::hint::black_box(&good_rx),
        std::hint::black_box(&mut miss_out),
        std::hint::black_box(&mut gsc),
    )
    .unwrap();
    gplan
        .reconstruct_missing_into(
            std::hint::black_box(&good_rx),
            std::hint::black_box(&mut miss_out),
        )
        .unwrap();
    gplan
        .decode_into(
            std::hint::black_box(&good_rx),
            std::hint::black_box(&mut full_out),
        )
        .unwrap();
    assert_eq!(stop_counting(), 0);
    assert_eq!(full_out, data);

    // Prepared AFFT plans on both paths.
    let mut word8 = vec![0u8; (k + m) * s];
    word8[..k * s].copy_from_slice(&data);
    let e8 = Gf8AfftEncoder::new(k, m, s).unwrap();
    let (d8, r8) = word8.split_at_mut(k * s);
    e8.encode_into(d8, r8).unwrap();
    let rx8: Vec<(usize, &[u8])> = indices
        .iter()
        .map(|&i| (i, &word8[i * s..(i + 1) * s]))
        .collect();
    let b8 = Gf8AfftBatchDecoder::new(k, m, s).unwrap();
    for path in [RecoveryPath::Targeted, RecoveryPath::Locator] {
        let mut plan = b8.prepare_decode_with_path(&indices, path).unwrap();
        plan.decode_into(&rx8, &mut full_out).unwrap();
        start_counting();
        plan.decode_into(
            std::hint::black_box(&rx8),
            std::hint::black_box(&mut full_out),
        )
        .unwrap();
        assert_eq!(stop_counting(), 0, "GF8 AFFT plan {path:?}");
        assert_eq!(full_out, data);
    }

    let s16 = 64usize;
    let data16: Vec<u8> = (0..k * s16)
        .map(|i| (i.wrapping_mul(131) + 7) as u8)
        .collect();
    let mut word16 = vec![0u8; (k + m) * s16];
    word16[..k * s16].copy_from_slice(&data16);
    let e16 = Gf16AfftEncoder::new(k, m, s16).unwrap();
    let (d16, r16) = word16.split_at_mut(k * s16);
    e16.encode_into(d16, r16).unwrap();
    let rx16: Vec<(usize, &[u8])> = indices
        .iter()
        .map(|&i| (i, &word16[i * s16..(i + 1) * s16]))
        .collect();
    let b16 = Gf16AfftBatchDecoder::new(k, m, s16).unwrap();
    let mut out16 = vec![0u8; k * s16];
    for path in [RecoveryPath::Targeted, RecoveryPath::Locator] {
        let mut plan = b16.prepare_decode_with_path(&indices, path).unwrap();
        plan.decode_into(&rx16, &mut out16).unwrap();
        start_counting();
        plan.decode_into(
            std::hint::black_box(&rx16),
            std::hint::black_box(&mut out16),
        )
        .unwrap();
        assert_eq!(stop_counting(), 0, "GF16 AFFT plan {path:?}");
        assert_eq!(out16, data16);
    }
}

#[test]
fn zero_alloc_contracts() {
    assert_warm_zero_alloc_case(Engine::StandardCauchy, 8, 4, 64, 2);
    assert_warm_zero_alloc_case(Engine::GoodCauchy, 8, 4, 64, 2);
    assert_warm_zero_alloc_case(Engine::Tower, 8, 4, 64, 2);
    assert_warm_zero_alloc_case(Engine::Gf8Afft, 8, 4, 64, 2);
    assert_warm_zero_alloc_case(Engine::Gf8Afft, 16, 8, 64, 6);
    assert_warm_zero_alloc_case(Engine::Gf8Afft, 8, 4, 63, 2);
    assert_warm_zero_alloc_case(Engine::Gf16Afft, 8, 4, 64, 2);
    assert_warm_zero_alloc_case(Engine::Gf16Afft, 16, 8, 64, 6);

    assert_unseen_pattern_zero_alloc_with_prepared_scratch(Engine::StandardCauchy, 16, 8, 64, 2, 5);
    assert_unseen_pattern_zero_alloc_with_prepared_scratch(Engine::GoodCauchy, 16, 8, 64, 2, 5);
    assert_unseen_pattern_zero_alloc_with_prepared_scratch(Engine::Tower, 16, 8, 64, 2, 5);
    assert_unseen_pattern_zero_alloc_with_prepared_scratch(Engine::Gf8Afft, 16, 8, 64, 2, 8);
    assert_unseen_pattern_zero_alloc_with_prepared_scratch(Engine::Gf16Afft, 16, 8, 64, 2, 8);

    assert_reconstruct_missing_and_plans_zero_alloc();
}
