//! Batch encode and decode round trip.

use streaming_rs::codec::{BatchDecoder, BatchEncoder};
use streaming_rs::decode::GoodCauchyBatchDecoder;
use streaming_rs::encode::GoodCauchyBatchEncoder;

fn main() {
    let (k, m, symbol_len) = (4, 2, 8);
    let data = (0..k * symbol_len).map(|i| i as u8).collect::<Vec<_>>();
    let encoder = GoodCauchyBatchEncoder::new(k, m, symbol_len).unwrap();
    let mut repairs = vec![0u8; m * symbol_len];
    encoder.encode_into(&data, &mut repairs).unwrap();

    let mut decoder = GoodCauchyBatchDecoder::new(k, m, symbol_len).unwrap();
    let received = [
        (0, &data[0..8]),
        (3, &data[24..32]),
        (4, &repairs[0..8]),
        (5, &repairs[8..16]),
    ];
    let mut recovered = vec![0u8; k * symbol_len];
    decoder.decode_into(&received, &mut recovered).unwrap();
    assert_eq!(recovered, data);
}
