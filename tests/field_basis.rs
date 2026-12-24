//! Frozen finite-field bases underpinning the `streaming-rs-codec` wire format.

use fgf::binary::{AES, Polynomial, Rijndael16};
use fgf::extension::ExtensionSpec as _;
use fgf::{Elem, Field as _, FieldBuffer as _};
use streaming_rs::wire::{Gf256, Gf65536};

#[test]
fn gf256_basis_is_the_aes_field() {
    assert_eq!(
        Polynomial::<AES>::POLY,
        0x11B,
        "GF(2^8) reduction polynomial"
    );
    assert_eq!(Elem::<Gf256>::GENERATOR, Elem::<Gf256>::from_raw(0x03));
    assert_eq!(Gf256::DEGREE, 8);
    assert_eq!(Gf256::BYTES, 1);
    assert_eq!(Gf256::ORDER, 256);
}

#[test]
fn gf256_generator_has_full_multiplicative_order() {
    let mut seen = [false; 256];
    let mut value = Elem::<Gf256>::ONE;
    for _ in 0..255 {
        assert!(!seen[value.to_raw() as usize]);
        seen[value.to_raw() as usize] = true;
        value = value.mul(Elem::<Gf256>::GENERATOR);
    }
    assert_eq!(value, Elem::<Gf256>::ONE);
}

#[test]
fn gf65536_basis_is_the_quadratic_tower_over_gf256() {
    let words: Vec<u64> = Rijndael16::RELATION.to_binary_words::<Gf256>().collect();
    assert_eq!(words, vec![0x20, 0x01]);
    assert_eq!(
        Elem::<Gf65536>::GENERATOR,
        Elem::<Gf65536>::from_raw(0x0108)
    );
    assert_eq!(Gf65536::DEGREE, 16);
    assert_eq!(Gf65536::BYTES, 2);
    assert_eq!(Gf65536::ORDER, 65_536);
}

#[test]
fn gf65536_wire_encoding_is_little_endian_component_order() {
    let value = Elem::<Gf65536>::from_components([
        Elem::<Gf256>::from_raw(0xAA),
        Elem::<Gf256>::from_raw(0xBB),
    ]);
    assert_eq!(value.to_bytes(), [0xAA, 0xBB]);
    assert_eq!(value.to_raw(), 0xBBAA);
    assert_eq!(Elem::<Gf65536>::from_bytes([0xAA, 0xBB]), value);

    let [a, b] = value.to_components();
    assert_eq!(
        (a, b),
        (Elem::<Gf256>::from_raw(0xAA), Elem::<Gf256>::from_raw(0xBB))
    );
}

#[test]
fn gf65536_generator_has_full_multiplicative_order() {
    assert_eq!(Elem::<Gf65536>::GENERATOR.pow(65_535), Elem::<Gf65536>::ONE);
    for factor in [3u128, 5, 17, 257] {
        assert_ne!(
            Elem::<Gf65536>::GENERATOR.pow(65_535 / factor),
            Elem::<Gf65536>::ONE
        );
    }
}

#[test]
fn inversion_is_total() {
    assert_eq!(Elem::<Gf256>::ZERO.inv(), Elem::<Gf256>::ZERO);
    assert_eq!(Elem::<Gf65536>::ZERO.inv(), Elem::<Gf65536>::ZERO);
    assert_eq!(
        Elem::<Gf256>::from_raw(0x57).div(Elem::<Gf256>::ZERO),
        Elem::<Gf256>::ZERO
    );
    assert_eq!(
        Elem::<Gf65536>::from_raw(0x1234).div(Elem::<Gf65536>::ZERO),
        Elem::<Gf65536>::ZERO
    );
}
