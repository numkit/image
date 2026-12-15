// toolboxes/image/src/filter/locallapfilt.cpp
//
// Fast Local Laplacian Filtering delegating the pyramid & remapping
// numerical kernel to stem::image.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <stem/image.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/image.hpp>
#include "type_gates.hpp"
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>


namespace numkit::image {

namespace {

keel::Array<keel::f32> toSingle01Full(const Value &I, keel::ArenaTemp &scratch)
{
    keel::Array<keel::f32> out(I.numel(), 0.0f, scratch.allocator());
    keel::f64 scale = 1.0, offset = 0.0;
    internal::classToUnitScaleOffset(I.type(), scale, offset);
    stem::image::to_unit_f32(coerce::viewDouble(I, scratch), scale, offset, false, out.as_mut_ref());
    return out;
}

Value convertBack(keel::ArrayRef<keel::f32> buf, const Dims &dims, ValueType outClass,
                  keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    if (outClass == ValueType::SINGLE)
        return fromBuffer(dims, buf, ValueType::SINGLE, mr);

    keel::f64 scale = 1.0, bias = 0.0, lo = 0.0, hi = 0.0;
    internal::classFromUnitScaleClamp(outClass, scale, bias, lo, hi);
    keel::Array<keel::f64> tmp(buf.size(), 0.0, scratch.allocator());
    stem::image::scale_clamp_f32_to_f64(buf, scale, bias, lo, hi, tmp.as_mut_ref());
    return fromBuffer(dims, tmp.as_ref(), outClass, mr);
}

Value locallapfiltCompute(const Value &I, keel::f64 sigma, keel::f64 alpha, keel::f64 beta,
                          keel::i32 num_intensity_levels, bool process_luminance,
                          keel::Allocator *mr)
{
    if (!keel::is_finite(sigma) || sigma < 0.0)
        throw Error("locallapfilt: sigma must be a non-negative finite scalar",
                    0, 0, "locallapfilt", "", "numkit:locallapfilt:sigma");
    if (!keel::is_finite(alpha) || alpha <= 0.0)
        throw Error("locallapfilt: alpha must be a positive finite scalar",
                    0, 0, "locallapfilt", "", "numkit:locallapfilt:alpha");
    if (!keel::is_finite(beta) || beta < 0.0)
        throw Error("locallapfilt: beta must be a non-negative finite scalar",
                    0, 0, "locallapfilt", "", "numkit:locallapfilt:beta");

    const auto &dI = I.dims();
    if (dI.rows() == 0 || dI.cols() == 0)
        throw Error("locallapfilt: I must be non-empty",
                    0, 0, "locallapfilt", "", "numkit:locallapfilt:empty");
    const bool isRGB = (dI.ndim() > 2u) && dI.pages() == 3u;
    const bool isGray = (dI.ndim() <= 2u) || dI.pages() == 1u;
    if (!isRGB && !isGray)
        throw Error("locallapfilt: I must be H×W (grayscale) or H×W×3 (RGB)",
                    0, 0, "locallapfilt", "", "numkit:locallapfilt:shape");

    if ((alpha == 1.0 && beta == 1.0) || (sigma == 0.0 && beta == 1.0)) {
        return I;
    }

    const ValueType origClass = I.type();
    const keel::usize origBits = intBitWidth(origClass);
    const ValueType outClass = (origBits == 8u || origBits == 16u || origClass == ValueType::SINGLE)
                                   ? origClass
                                   : ValueType::DOUBLE;
    const keel::usize H = dI.rows();
    const keel::usize W = dI.cols();
    const keel::usize N = H * W;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f32 fsigma = keel::as<keel::f32>(sigma);
    const keel::f32 falpha = keel::as<keel::f32>(alpha);
    const keel::f32 fbeta  = keel::as<keel::f32>(beta);

    const auto inAll = toSingle01Full(I, scratch);
    keel::Array<keel::f32> outAll(isGray ? N : 3u * N, 0.0f, scratch.allocator());

    if (isGray) {
        keel::discard(stem::image::local_laplacian_gray(
            keel::MatRef<keel::f32>(inAll.as_ref().slice(0u, N), H, W), fsigma, falpha, fbeta,
            num_intensity_levels, keel::MutMatRef<keel::f32>(outAll.as_mut_ref(), H, W),
            scratch.allocator()));
        return convertBack(outAll.as_ref(), dI, outClass, scratch, mr);
    }

    keel::discard(stem::image::local_laplacian_rgb(
        keel::MatRef<keel::f32>(inAll.as_ref().slice(0u, N), H, W),
        keel::MatRef<keel::f32>(inAll.as_ref().slice(N, N), H, W),
        keel::MatRef<keel::f32>(inAll.as_ref().slice(2u * N, N), H, W),
        fsigma, falpha, fbeta, num_intensity_levels, process_luminance,
        keel::MutMatRef<keel::f32>(outAll.as_mut_ref().slice(0u, N), H, W),
        keel::MutMatRef<keel::f32>(outAll.as_mut_ref().slice(N, N), H, W),
        keel::MutMatRef<keel::f32>(outAll.as_mut_ref().slice(2u * N, N), H, W),
        scratch.allocator()));
    return convertBack(outAll.as_ref(), dI, outClass, scratch, mr);
}

} // namespace

Value locallapfilt(const Value &I, const Value &sigmaVal, const Value &alphaVal,
                   keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 10u, "locallapfilt");
    if (!sigmaVal.isNumeric() || !sigmaVal.isScalar()) {
        throw Error("locallapfilt: sigma must be a scalar",
                    0, 0, "locallapfilt", "", "numkit:locallapfilt:sigma");
    }
    if (!alphaVal.isNumeric() || !alphaVal.isScalar()) {
        throw Error("locallapfilt: alpha must be a scalar",
                    0, 0, "locallapfilt", "", "numkit:locallapfilt:alpha");
    }
    const keel::f64 sigma = sigmaVal.toScalar();
    const keel::f64 alpha = alphaVal.toScalar();

    argcheck::ArgParser ap(opts, "locallapfilt", 4);
    keel::f64 beta = 1.0;
    if (const Value *b = ap.consumePositionalNonText()) {
        if (!b->isEmpty()) {
            if (!b->isScalar()) {
                throw Error("locallapfilt: beta must be a scalar",
                            0, 0, "locallapfilt", "", "numkit:locallapfilt:betaShape");
            }
            beta = b->toScalar();
        }
    }

    keel::i32 numLevels = -1;
    bool processLuminance = true;
    ap.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        if (key.equals_ignore_ascii_case("numintensitylevels")) {
            if (argcheck::isTextScalar(val)) {
                if (val.asStringRef().equals_ignore_ascii_case("auto")) {
                    numLevels = -1;
                } else {
                    throw Error("locallapfilt: NumIntensityLevels string must be 'auto'",
                                0, 0, "locallapfilt", "", "numkit:locallapfilt:numLevels");
                }
            } else {
                if (!val.isNumeric() || !val.isScalar()) {
                    throw Error("locallapfilt: NumIntensityLevels must be a positive integer or 'auto'",
                                0, 0, "locallapfilt", "", "numkit:locallapfilt:numLevels");
                }
                const keel::f64 nv = val.toScalar();
                if (!keel::is_finite(nv) || nv < 1.0 || nv != keel::floor(nv)) {
                    throw Error("locallapfilt: NumIntensityLevels must be a positive integer >= 1",
                                0, 0, "locallapfilt", "", "numkit:locallapfilt:numLevels");
                }
                numLevels = keel::as<keel::i32>(nv);
            }
        } else if (key.equals_ignore_ascii_case("colormode")) {
            if (!argcheck::isTextScalar(val)) {
                throw Error("locallapfilt: ColorMode must be 'luminance' or 'separate'",
                            0, 0, "locallapfilt", "", "numkit:locallapfilt:colorMode");
            }
            const keel::String cm = val.toString();
            if (cm.equals_ignore_ascii_case("luminance")) {
                processLuminance = true;
            } else if (cm.equals_ignore_ascii_case("separate")) {
                processLuminance = false;
            } else {
                throw Error("locallapfilt: ColorMode must be 'luminance' or 'separate'",
                            0, 0, "locallapfilt", "", "numkit:locallapfilt:colorMode");
            }
        } else {
            throw Error(keel::format("locallapfilt: unknown option '{}'", key),
                        0, 0, "locallapfilt", "", "numkit:locallapfilt:unknownNv");
        }
    }, "badNv", "badNv");

    return locallapfiltCompute(I, sigma, alpha, beta, numLevels, processLuminance, mr);
}

} // namespace numkit::image
