//! Tower Cauchy coding over GF(65536).

pub(crate) mod cauchy;
pub(crate) mod decoder;
pub(crate) mod encoder;

pub(crate) use cauchy::{MAX_SYMBOLS, TowerCauchyView};
