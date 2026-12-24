//! Fail-closed backend tier verification for forced-tier and Intel SDE coverage
//! runs. When `STREAMING_RS_REQUIRE_TIER` is set, asserts that `fgf` actually
//! resolved the requested tier for [`Gf256`] and [`Gf65536`].

#![forbid(unsafe_code)]

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::Backend;
    use streaming_rs::wire::{Gf256, Gf65536};

    let Ok(requested) = std::env::var("STREAMING_RS_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown STREAMING_RS_REQUIRE_TIER `{requested}`"));

    assert_eq!(
        fgf::backend(),
        tier,
        "fgf host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf256>(),
        tier,
        "Gf256 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf256>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf65536>(),
        tier,
        "Gf65536 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf65536>().name()
    );
}
