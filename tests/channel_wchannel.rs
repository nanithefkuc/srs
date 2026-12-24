//! Erasure and causal packet delivery verification across all `srs` streaming
//! engines driven by `wchannel v0.2.1` (`U8`).

use srs::{
    BatchDecoder, BatchEncoder, Engine, IncrementalEncoder, Profile, batch_decoder, batch_encoder,
    incremental_encoder,
};
use wchannel::packet::{CopyPlan, DeliveryParams, DeliveryQueue, JitterDist, LossModel};
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, FrameAddress, Seed};

const ENGINES: [Engine; 5] = [
    Engine::StandardCauchy,
    Engine::GoodCauchy,
    Engine::Tower,
    Engine::Gf8Afft,
    Engine::Gf16Afft,
];

fn encode_repairs(profile: &Profile, data: &[u8]) -> Vec<u8> {
    let (k, m, symbol_len) = (profile.k(), profile.m(), profile.symbol_len());
    let mut repairs = vec![0u8; m * symbol_len];
    if let Ok(encoder) = batch_encoder(profile) {
        encoder.encode_into(data, &mut repairs).unwrap();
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

#[test]
fn wchannel_fixed_weight_erasures_and_prescribed_reordering_across_all_engines() {
    let seed = Seed::new(0x5250_0210);
    let k = 8usize;
    let m = 4usize;
    let n = k + m;
    let symbol_len = 64usize;

    let mut data = vec![0u8; k * symbol_len];
    seed.stream(0).rng(Domain::Source).fill_bytes(&mut data);

    for (eng_idx, &engine) in ENGINES.iter().enumerate() {
        let profile = Profile::resolve(engine, k, m, symbol_len).unwrap();
        let repairs = encode_repairs(&profile, &data);

        let mut all_syms: Vec<&[u8]> = data.chunks_exact(symbol_len).collect();
        all_syms.extend(repairs.chunks_exact(symbol_len));

        // 1. Random fixed-weight erasure sets via PatternSampler::support_into.
        let mut scratch = vec![0usize; n];
        let mut erased = vec![0usize; m];
        for frame in 0..8u64 {
            let key = seed.frame(FrameAddress {
                link: eng_idx as u64,
                frame,
            });
            PatternSampler::new(key).support_into(n, &mut erased, &mut scratch);
            let received: Vec<(usize, &[u8])> = (0..n)
                .filter(|idx| !erased.contains(idx))
                .map(|idx| (idx, all_syms[idx]))
                .collect();
            assert_eq!(received.len(), k);
            let mut dec = batch_decoder(&profile).unwrap();
            let mut out = vec![0u8; k * symbol_len];
            dec.decode_into(&received, &mut out).unwrap();
            assert_eq!(out, data, "{engine:?} frame {frame} failed recovery");
        }

        // 2. Causal DeliveryQueue with prescribed drops + reordered arrivals via submit_plan.
        let mut queue: DeliveryQueue<(usize, Vec<u8>)> = DeliveryQueue::new(
            seed.stream(100 + eng_idx as u64),
            DeliveryParams {
                loss: LossModel::None,
                base_delay: 1.0,
                jitter: 0.0,
                dist: JitterDist::Uniform,
                ..Default::default()
            },
        )
        .unwrap();
        let drop_set = [0usize, 2, 5, 7];
        for (idx, sym) in all_syms.iter().enumerate() {
            let send_time = idx as f64;
            if drop_set.contains(&idx) {
                queue
                    .submit_plan((idx, sym.to_vec()), send_time, &[CopyPlan::dropped(0)])
                    .unwrap();
            } else {
                // Reverse arrival order across surviving packets to stress unordered decode.
                let delay = (n - idx) as f64 * 1.5;
                let plan = CopyPlan::delivered(0, send_time, delay).unwrap();
                queue
                    .submit_plan((idx, sym.to_vec()), send_time, &[plan])
                    .unwrap();
            }
        }
        let mut arrived = Vec::new();
        queue
            .drain_all(|a| arrived.push((a.payload.0, a.payload.1.clone())))
            .unwrap();
        assert_eq!(arrived.len(), k);
        let rx_refs: Vec<(usize, &[u8])> =
            arrived.iter().map(|(i, b)| (*i, b.as_slice())).collect();
        let mut dec = batch_decoder(&profile).unwrap();
        let mut out = vec![0u8; k * symbol_len];
        dec.decode_into(&rx_refs, &mut out).unwrap();
        assert_eq!(out, data, "{engine:?} DeliveryQueue replay mismatch");
    }
}
