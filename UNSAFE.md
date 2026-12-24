# Unsafe Residue Ledger — `streaming-rs-codec`

`streaming-rs-codec` enforces `#![forbid(unsafe_code)]` across the entire
library (`src/`), benchmark suite (`benches/`), example targets (`examples/`),
and every integration test except `tests/zero_alloc.rs`. All finite-field SIMD
kernels live in `fgf` (`X2`), additive-FFT butterfly kernels in `butterfly-fft`,
dense linear algebra (`Ple`) in `gfm`, and closed-form Cauchy inversions in
`structmat`.

## Test-Only Residue

| File | Item | Purpose & Safety Proof |
| --- | --- | --- |
| `tests/zero_alloc.rs` | `CountingAllocator` (`#[allow(unsafe_code)]`) | Thread-local `GlobalAlloc` wrapper forwarding `alloc`/`alloc_zeroed`/`dealloc`/`realloc` directly to `std::alloc::System` with unchanged `(ptr, layout)` while incrementing a const-initialized thread-local counter to verify steady-state zero-allocation contracts. |
