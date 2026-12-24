//! Differential fuzzing of additive-FFT engines against independent Cauchy
//! engines over the same field.

use alloc::vec;
use alloc::vec::Vec;

use proptest::prelude::*;

use super::batch::BatchDecoder as AfftBatchDecoder;
use super::decoder::LazyDecoderState as AfftDecoder;
use super::encoder::SystematicEncoder as AfftEncoder;
use crate::batch::BatchCodec;
use crate::codec::BatchDecoder;
use crate::matrices::good_cauchy::GoodCauchyView;
use crate::streaming_decoder::LazyDecoderState as CauchyDecoder;
use crate::tower::decoder::LazyDecoderState as TowerDecoder;
use crate::tower::encoder::StreamingEncoder as TowerEncoder;
use crate::transport::SymbolSink;
use crate::wire::{Gf256, Gf65536};

fn tower_codeword(k: usize, m: usize, symbol_len: usize, data: &[u8]) -> Vec<Vec<u8>> {
    let mut encoder = TowerEncoder::new(k, m, symbol_len).unwrap();
    for (index, symbol) in data.chunks_exact(symbol_len).enumerate() {
        encoder.feed_data_symbol(index, symbol).unwrap();
    }
    let mut word: Vec<_> = data.chunks_exact(symbol_len).map(<[u8]>::to_vec).collect();
    word.extend(encoder.into_repairs());
    word
}

fn good_cauchy_codeword(k: usize, m: usize, symbol_len: usize, data: &[u8]) -> Vec<Vec<u8>> {
    let codec = BatchCodec::<GoodCauchyView>::new(k, m, symbol_len).unwrap();
    codec.encode(data).unwrap()
}

fn gf16_afft_codeword(k: usize, m: usize, symbol_len: usize, data: &[u8]) -> Vec<Vec<u8>> {
    let encoder = AfftEncoder::<Gf65536>::new(k, m, symbol_len).unwrap();
    let mut word: Vec<_> = data.chunks_exact(symbol_len).map(<[u8]>::to_vec).collect();
    word.extend(encoder.encode(data).unwrap());
    word
}

fn gf8_afft_codeword(k: usize, m: usize, symbol_len: usize, data: &[u8]) -> Vec<Vec<u8>> {
    let encoder = AfftEncoder::<Gf256>::new(k, m, symbol_len).unwrap();
    let mut word: Vec<_> = data.chunks_exact(symbol_len).map(<[u8]>::to_vec).collect();
    word.extend(encoder.encode(data).unwrap());
    word
}

fn arrival(k: usize, m: usize, ordering: &[u16]) -> Vec<usize> {
    let mut indices: Vec<_> = (0..k + m).collect();
    indices.sort_by_key(|&index| (ordering[index], index));
    indices.truncate(k);
    indices
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn gf16_differential_fuzz_against_tower_cauchy(
        k in 1usize..=12,
        m in 1usize..=12,
        field_elements in 1usize..=8,
        data_source in prop::collection::vec(any::<u8>(), 12 * 16),
        ordering in prop::collection::vec(any::<u16>(), 24),
    ) {
        let symbol_len = field_elements * 2;
        let data = &data_source[..k * symbol_len];
        let tower_word = tower_codeword(k, m, symbol_len, data);
        let afft_word = gf16_afft_codeword(k, m, symbol_len, data);

        let indices = arrival(k, m, &ordering);
        let mut tower_decoder = TowerDecoder::new(k, m, symbol_len).unwrap();
        let mut afft_decoder = AfftDecoder::<Gf65536>::new(k, m, symbol_len).unwrap();
        for &index in &indices {
            tower_decoder.push(index, &tower_word[index]).unwrap();
            afft_decoder.push(index, &afft_word[index]).unwrap();
        }

        let tower_output = tower_decoder.finalize().unwrap();
        let afft_output = afft_decoder.finalize().unwrap();
        let received: Vec<_> = indices
            .iter()
            .map(|&index| (index, afft_word[index].as_slice()))
            .collect();
        let mut batch_decoder = AfftBatchDecoder::<Gf65536>::new(k, m, symbol_len).unwrap();
        let mut batch_output = vec![0; k * symbol_len];
        batch_decoder.decode_into(&received, &mut batch_output).unwrap();
        prop_assert_eq!(&tower_output, data);
        prop_assert_eq!(&afft_output, data);
        prop_assert_eq!(&batch_output, data);
    }

    #[test]
    fn gf8_differential_fuzz_against_good_cauchy(
        k in 1usize..=12,
        m in 1usize..=12,
        symbol_len in 1usize..=17,
        data_source in prop::collection::vec(any::<u8>(), 12 * 17),
        ordering in prop::collection::vec(any::<u16>(), 24),
    ) {
        let data = &data_source[..k * symbol_len];
        let cauchy_word = good_cauchy_codeword(k, m, symbol_len, data);
        let afft_word = gf8_afft_codeword(k, m, symbol_len, data);

        let indices = arrival(k, m, &ordering);
        let mut cauchy_decoder = CauchyDecoder::<GoodCauchyView>::new(k, m, symbol_len).unwrap();
        let mut afft_decoder = AfftDecoder::<Gf256>::new(k, m, symbol_len).unwrap();
        for &index in &indices {
            cauchy_decoder.push(index, &cauchy_word[index]).unwrap();
            afft_decoder.push(index, &afft_word[index]).unwrap();
        }

        let cauchy_output = cauchy_decoder.finalize().unwrap();
        let afft_output = afft_decoder.finalize().unwrap();
        let received: Vec<_> = indices
            .iter()
            .map(|&index| (index, afft_word[index].as_slice()))
            .collect();
        let mut batch_decoder = AfftBatchDecoder::<Gf256>::new(k, m, symbol_len).unwrap();
        let mut batch_output = vec![0; k * symbol_len];
        batch_decoder.decode_into(&received, &mut batch_output).unwrap();
        prop_assert_eq!(&cauchy_output, data);
        prop_assert_eq!(&afft_output, data);
        prop_assert_eq!(&batch_output, data);
    }
}

#[test]
fn gf8_domain_boundary_and_parity_rules() {
    assert!(AfftEncoder::<Gf256>::new(128, 128, 4).is_ok());
    assert!(AfftEncoder::<Gf256>::new(200, 56, 4).is_ok());
    assert!(AfftEncoder::<Gf256>::new(200, 57, 4).is_err());
    assert!(AfftEncoder::<Gf256>::new(256, 1, 4).is_err());

    let (k, m, symbol_len) = (128usize, 128usize, 3usize);
    let data: Vec<u8> = (0..k * symbol_len).map(|i| (i * 31 + 7) as u8).collect();
    let word = gf8_afft_codeword(k, m, symbol_len, &data);
    let mut decoder = AfftDecoder::<Gf256>::new(k, m, symbol_len).unwrap();
    for (index, symbol) in word.iter().enumerate().skip(k).take(m) {
        decoder.push(index, symbol).unwrap();
    }
    assert_eq!(decoder.finalize_ref().unwrap(), data);

    for symbol_len in 1..=8 {
        assert!(AfftEncoder::<Gf256>::new(4, 2, symbol_len).is_ok());
        assert_eq!(
            AfftEncoder::<Gf65536>::new(4, 2, symbol_len).is_ok(),
            symbol_len % 2 == 0
        );
    }
}
