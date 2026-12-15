// toolboxes/image/src/color/chromadapt.cpp
//
// Chromatic adaptation transform for white-balance correction,
// delegating per-pixel Bradford / Von Kries / Simple math to stem::image.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/image.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/image.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>


namespace numkit::image {

namespace {

stem::image::RgbColorSpace parseColorSpace(keel::StringRef s)
{
    if (s.equals_ignore_ascii_case("srgb"))           return stem::image::RgbColorSpace::Srgb;
    if (s.equals_ignore_ascii_case("adobe-rgb-1998")) return stem::image::RgbColorSpace::AdobeRgb1998;
    if (s.equals_ignore_ascii_case("prophoto-rgb"))   return stem::image::RgbColorSpace::ProPhotoRgb;
    if (s.equals_ignore_ascii_case("linear-rgb"))     return stem::image::RgbColorSpace::LinearRgb;
    throw Error("chromadapt: ColorSpace must be 'srgb', 'adobe-rgb-1998', 'prophoto-rgb', or 'linear-rgb'",
                0, 0, "chromadapt", "", "numkit:chromadapt:colorSpace");
}

stem::image::ChromAdaptMethod parseMethod(keel::StringRef s)
{
    if (s.equals_ignore_ascii_case("bradford")) return stem::image::ChromAdaptMethod::Bradford;
    if (s.equals_ignore_ascii_case("vonkries")) return stem::image::ChromAdaptMethod::VonKries;
    if (s.equals_ignore_ascii_case("simple"))   return stem::image::ChromAdaptMethod::Simple;
    throw Error("chromadapt: Method must be 'bradford', 'vonkries', or 'simple'",
                0, 0, "chromadapt", "", "numkit:chromadapt:method");
}

} // namespace

Value chromadapt(const Value &A, const Value &illuminant_in,
                 keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 6u, "chromadapt");
    keel::String methodStr = keel::String::from("bradford");
    keel::String colorSpaceStr = keel::String::from("srgb");
    argcheck::ArgParser ap(opts, "chromadapt", 3u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("method"))
            methodStr = val.toString();
        else if (name.equals_ignore_ascii_case("colorspace"))
            colorSpaceStr = val.toString();
        else
            throw Error(keel::format("chromadapt: unknown option '{}'", name),
                        0, 0, "chromadapt", "", "numkit:chromadapt:unknownNv");
    }, "badNv", "badNv");
    const keel::StringRef method = methodStr.as_ref();
    const keel::StringRef color_space = colorSpaceStr.as_ref();
    const auto &dA = A.dims();
    if (!dA.is3D() || dA.pages() != 3)
        throw Error("chromadapt: A must be H × W × 3 RGB",
                    0, 0, "chromadapt", "", "numkit:chromadapt:shape");
    const keel::usize H = dA.rows();
    const keel::usize W = dA.cols();
    if (H == 0 || W == 0)
        throw Error("chromadapt: A must be nonempty",
                    0, 0, "chromadapt", "", "numkit:chromadapt:empty");
    if (illuminant_in.numel() != 3)
        throw Error("chromadapt: illuminant must be a 3-element vector",
                    0, 0, "chromadapt", "", "numkit:chromadapt:illShape");

    const ValueType origClass = A.type();
    if (origClass != ValueType::UINT8 && origClass != ValueType::UINT16 &&
        origClass != ValueType::SINGLE && origClass != ValueType::DOUBLE)
        throw Error("chromadapt: A must be uint8 / uint16 / single / double",
                    0, 0, "chromadapt", "", "numkit:chromadapt:class");

    const auto meth = parseMethod(method);
    const auto cs = parseColorSpace(color_space);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto illRaw = coerce::viewDouble(illuminant_in, scratch);
    const ValueType ill_t = illuminant_in.type();
    const keel::f64 illScale = (ill_t == ValueType::UINT8)  ? (1.0 / 255.0)
                             : (ill_t == ValueType::UINT16) ? (1.0 / 65535.0)
                                                            : 1.0;
    const keel::f64 ill[3] = {illRaw[0] * illScale, illRaw[1] * illScale, illRaw[2] * illScale};
    if (ill[0] == 0.0 && ill[1] == 0.0 && ill[2] == 0.0)
        throw Error("chromadapt: illuminant cannot be [0 0 0]",
                    0, 0, "chromadapt", "", "numkit:chromadapt:illBlack");

    const keel::usize npix = H * W;
    const keel::f64 inScale = (origClass == ValueType::UINT8)  ? (1.0 / 255.0)
                            : (origClass == ValueType::UINT16) ? (1.0 / 65535.0)
                                                               : 1.0;
    const auto aRaw = coerce::viewDouble(A, scratch);
    keel::Array<keel::f64> in_buf(3u * npix, 0.0, scratch.allocator());
    if (inScale != 1.0) {
        stem::image::scale_clamp_f64(aRaw, inScale, 0.0, -keel::kInf, keel::kInf, in_buf.as_mut_ref());
    }
    const keel::ArrayRef<keel::f64> inRef = (inScale != 1.0) ? in_buf.as_ref() : aRaw;

    keel::Array<keel::f64> out_buf(3u * npix, 0.0, scratch.allocator());
    keel::discard(stem::image::chromadapt_planar(
        inRef.slice(0u, npix), inRef.slice(npix, npix), inRef.slice(2u * npix, npix),
        {ill[0], ill[1], ill[2]}, meth, cs,
        keel::MutArrayRef<keel::f64>(out_buf.data(), npix),
        keel::MutArrayRef<keel::f64>(out_buf.data() + npix, npix),
        keel::MutArrayRef<keel::f64>(out_buf.data() + 2u * npix, npix)));

    if (origClass == ValueType::UINT8) {
        stem::image::scale_clamp_f64(out_buf.as_ref(), 255.0, 0.0, 0.0, 255.0, out_buf.as_mut_ref());
    } else if (origClass == ValueType::UINT16) {
        stem::image::scale_clamp_f64(out_buf.as_ref(), 65535.0, 0.0, 0.0, 65535.0, out_buf.as_mut_ref());
    }
    return fromBuffer(Dims(H, W, 3u), out_buf.as_ref(), origClass, mr);
}

} // namespace numkit::image
