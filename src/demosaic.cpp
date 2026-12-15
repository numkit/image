// toolboxes/image/src/color/demosaic.cpp
//
// Bayer mosaic -> RGB via Malvar-He-Cutler 5x5 linear interpolation,
// delegating the pure numerical kernel to stem::image.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/image.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/image.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::image {

namespace {

stem::image::BayerPattern parseAlignment(keel::StringRef s)
{
    if (s == "rggb") return stem::image::BayerPattern::Rggb;
    if (s == "bggr") return stem::image::BayerPattern::Bggr;
    if (s == "grbg") return stem::image::BayerPattern::Grbg;
    if (s == "gbrg") return stem::image::BayerPattern::Gbrg;
    throw Error("demosaic: sensorAlignment must be 'rggb', 'bggr', 'grbg', or 'gbrg'",
                0, 0, "demosaic", "", "numkit:demosaic:alignment");
}

} // anonymous

Value demosaic(const Value &I, const Value &sensorAlignmentArg,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!sensorAlignmentArg.isText())
        throw Error("demosaic: expected a string argument",
                    0, 0, "demosaic", "", "numkit:demosaic:type");
    const keel::String sensorAlignment = sensorAlignmentArg.toString();

    keel::i32 bitsPerSample = 0;
    argcheck::ArgParser ap(opts, "demosaic", 3u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val, keel::i32, keel::i32 valPos) {
        if (name.equals_ignore_ascii_case("bitspersample")) {
            bitsPerSample = argcheck::expectedOneOf(
                argcheck::expectedReal(val, valPos, "BitsPerSample", "demosaic"),
                {8, 10, 12, 16}, valPos, "BitsPerSample", "demosaic");
        } else {
            throw Error(keel::format("demosaic: unknown name-value parameter '{}'", name),
                        0, 0, "demosaic", "", "numkit:demosaic:nv");
        }
    }, "type", "nv");

    keel::unused(bitsPerSample);
    const auto &dims = I.dims();
    if (dims.ndims() < 2)
        throw Error("demosaic: I must be a 2-D matrix",
                    0, 0, "demosaic", "", "numkit:demosaic:rank");
    const keel::usize M = dims.dim(0);
    const keel::usize N = dims.dim(1);
    if (M < 2 || N < 2 || (M % 2) != 0 || (N % 2) != 0)
        throw Error("demosaic: image dims must both be even and >= 2",
                    0, 0, "demosaic", "", "numkit:demosaic:invalidImageSize");
    if (I.numel() != M * N)
        throw Error("demosaic: I must be 2-D",
                    0, 0, "demosaic", "", "numkit:demosaic:shape");

    const ValueType T = I.type();
    if (T != ValueType::UINT8 && T != ValueType::UINT16 && T != ValueType::UINT32)
        throw Error("demosaic: image must be uint8, uint16, or uint32",
                    0, 0, "demosaic", "", "numkit:demosaic:type");

    const stem::image::BayerPattern pat = parseAlignment(sensorAlignment);
    const keel::f64 maxVal = (T == ValueType::UINT8)  ? 255.0
                           : (T == ValueType::UINT16) ? 65535.0
                                                      : 4294967295.0;

    const keel::usize npix = M * N;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto mosaic = coerce::viewDouble(I, scratch);

    keel::Array<keel::f64> rgb_planar(3u * npix, 0.0, scratch.allocator());
    keel::MutArrayRef<keel::f64> r_ch(rgb_planar.data(), npix);
    keel::MutArrayRef<keel::f64> g_ch(rgb_planar.data() + npix, npix);
    keel::MutArrayRef<keel::f64> b_ch(rgb_planar.data() + 2u * npix, npix);
    keel::discard(stem::image::demosaic_mhc(
        keel::MatRef<keel::f64>(mosaic, M, N), pat, maxVal,
        keel::MutMatRef<keel::f64>(r_ch, M, N),
        keel::MutMatRef<keel::f64>(g_ch, M, N),
        keel::MutMatRef<keel::f64>(b_ch, M, N)));

    stem::image::scale_clamp_f64(rgb_planar.as_ref(), 1.0, 0.0, 0.0, maxVal, rgb_planar.as_mut_ref());
    return fromBuffer(Dims(M, N, 3u), rgb_planar.as_ref(), T, mr);
}

} // namespace numkit::image
