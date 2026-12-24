//! Incrementally encode repair symbols as data arrives.

use streaming_rs::codec::{Coded, IncrementalEncoder};
use streaming_rs::encode::GoodCauchyIncrementalEncoder;

fn main() {
    let (k, m, symbol_len) = (4, 2, 8);
    let mut encoder = GoodCauchyIncrementalEncoder::new(k, m, symbol_len).unwrap();
    for index in 0..k {
        let symbol = vec![index as u8; symbol_len];
        encoder.feed(index, &symbol).unwrap();
    }
    for repair in 0..m {
        assert_eq!(encoder.repair(repair).unwrap().len(), encoder.symbol_len());
    }
}
