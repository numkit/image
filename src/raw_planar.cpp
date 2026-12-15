// toolboxes/image/src/color/raw_planar.cpp
//
// raw2planar / planar2raw — deinterleave / re-interleave a Bayer CFA
// mosaic into its four colour-filter sensor planes. Pure parity-based
// rearrangement; no interpolation. Class-preserving.
//
// raw2planar(cfa)   M×N  → (M/2)×(N/2)×4
//   plane 1 = cfa(1:2:M, 1:2:N)     (odd row, odd col)
//   plane 2 = cfa(1:2:M, 2:2:N)     (odd row, even col)
//   plane 3 = cfa(2:2:M, 1:2:N)     (even row, odd col)
//   plane 4 = cfa(2:2:M, 2:2:N)     (even row, even col)
//
// planar2raw is the exact inverse. Both round-trip with equality on
// any class accepted by Value (numeric and logical).

#include <keel/core.h>
#include <keel/memory.h>
#include <stem/image.h>
#include <numkit/image.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/transform.hpp>

#include <keel/static_array.h>

namespace numkit::image {

namespace {

void checkSupportedCfaType(const Value &v)
{
    if ((!v.isNumeric() && !v.isLogical()) || v.isComplex())
        throw Error("raw_planar: unsupported element type",
                    0, 0, "raw_planar", "", "numkit:raw_planar:type");
}

void checkRaw2PlanarArgs(const Value &cfa)
{
    checkSupportedCfaType(cfa);
    const auto &d = cfa.dims();
    if (d.ndims() < 2)
        throw Error("raw2planar: cfa must be 2-D",
                    0, 0, "raw2planar", "", "numkit:raw2planar:rank");
    const keel::usize M = d.dim(0);
    const keel::usize N = d.dim(1);
    if (cfa.numel() != M * N)
        throw Error("raw2planar: cfa must be a 2-D matrix",
                    0, 0, "raw2planar", "", "numkit:raw2planar:shape");
    if ((M % 2) != 0 || (N % 2) != 0)
        throw Error("raw2planar: cfa dimensions must both be even",
                    0, 0, "raw2planar", "", "numkit:raw2planar:DimsMustBeEven");
}

void checkPlanar2RawArgs(const Value &I)
{
    checkSupportedCfaType(I);
    const auto &d = I.dims();
    if (d.ndims() < 3 || d.dim(2) != 4)
        throw Error("planar2raw: I must be (M)×(N)×4",
                    0, 0, "planar2raw", "", "numkit:planar2raw:shape");
    const keel::usize Mp = d.dim(0);
    const keel::usize Np = d.dim(1);
    if (I.numel() != Mp * Np * 4)
        throw Error("planar2raw: I must be (M)×(N)×4",
                    0, 0, "planar2raw", "", "numkit:planar2raw:shape");
}

} // anonymous

Value raw2planar(const Value &cfa, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    checkRaw2PlanarArgs(cfa);
    const keel::usize M = cfa.dims().dim(0);
    const keel::usize N = cfa.dims().dim(1);
    const keel::usize Mp = M / 2u;
    const keel::usize Np = N / 2u;
    const keel::usize outDims[3] = {Mp, Np, 4u};
    return transformByElemWidthToDims(
        cfa, Dims(outDims, 3), mr,
        [&]<class Elem>(keel::ArrayRef<Elem> src, keel::MutArrayRef<Elem> dst) {
            if constexpr (!keel::IsSame<Elem, keel::c64>)
                stem::image::raw_to_planar(src, M, N, dst);
        });
}

Value planar2raw(const Value &I, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    checkPlanar2RawArgs(I);
    const keel::usize Mp = I.dims().dim(0);
    const keel::usize Np = I.dims().dim(1);
    return transformByElemWidthToDims(
        I, Dims(2u * Mp, 2u * Np), mr,
        [&]<class Elem>(keel::ArrayRef<Elem> src, keel::MutArrayRef<Elem> dst) {
            if constexpr (!keel::IsSame<Elem, keel::c64>)
                stem::image::planar_to_raw(src, Mp, Np, dst);
        });
}

} // namespace numkit::image
