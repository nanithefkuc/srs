//! Reuse reconstruction recipes across decodes.

use streaming_rs::codec::{BatchEncoder, Decoder};
use streaming_rs::decode::{GoodCauchyDecoder, RecipeCache};
use streaming_rs::encode::GoodCauchyBatchEncoder;
use streaming_rs::transport::SymbolSink;

fn main() {
    let (k, m, symbol_len) = (4, 2, 8);
    let data = vec![3u8; k * symbol_len];
    let encoder = GoodCauchyBatchEncoder::new(k, m, symbol_len).unwrap();
    let mut repairs = vec![0u8; m * symbol_len];
    encoder.encode_into(&data, &mut repairs).unwrap();

    let mut decoder = GoodCauchyDecoder::new(k, m, symbol_len).unwrap();
    decoder.push(0, &data[0..8]).unwrap();
    decoder.push(3, &data[24..32]).unwrap();
    decoder.push(4, &repairs[0..8]).unwrap();
    decoder.push(5, &repairs[8..16]).unwrap();

    let mut cache = RecipeCache::new(8);
    let mut recovered = vec![0u8; k * symbol_len];
    decoder
        .finalize_into_with(&mut recovered, &mut cache)
        .unwrap();
    assert_eq!(recovered, data);
    decoder
        .finalize_into_with(&mut recovered, &mut cache)
        .unwrap();
    assert_eq!(recovered, data);
    assert_eq!(cache.hits(), 1);
}
