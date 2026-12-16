// toolboxes/image/src/transform/transform.cpp
//
// Thin Value/argcheck wrappers delegating 2D DCT/IDCT, integral images,
// phantom/checkerboard generators, PSF/OTF conversions, normxcorr2, and
// Wiener/Tikhonov deconvolution to stem::image.

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/static_array.h>
#include <keel/math.h>
#include <keel/tuple.h>

#include <numkit/image.hpp>
#include "image_internal.hpp"
#include "type_gates.hpp"

#include <numkit/dsp.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>
#include <keel/arena.h>
#include <keel/vmath.h>

namespace numkit::image {

namespace {

Value complex_or_real_value(keel::ArrayRef<keel::c64> data, keel::usize H, keel::usize W,
                            keel::Allocator *mr)
{
    if (stem::image::is_nearly_real_c64(data)) {
        Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
        keel::vmath::real(data.data(), out.dataMut<keel::f64>(), data.size());
        return out;
    }
    return fromBuffer(Dims{H, W}, data, ValueType::COMPLEX, mr);
}

void checkDctmtxArgs(keel::f64 Nd)
{
    if (!(Nd > 0.0) || keel::floor(Nd) != Nd)
        throw Error("dctmtx: N must be a positive integer",
                    0, 0, "dctmtx", "", "numkit:dctmtx:arg");
}

Value make_std_ellipses(stem::image::PhantomModel model, keel::Allocator *mr)
{
    Value E = Value::matrix(10, 6, ValueType::DOUBLE, mr);
    keel::discard(stem::image::phantom_ellipses(
        model, keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(E.dataMut<keel::f64>(), 60u), 10u, 6u)));
    return E;
}

Value resolvePhantomEllipses(const Value &model_or_E, keel::Allocator *mr)
{
    if (model_or_E.numel() == 0) {
        return make_std_ellipses(stem::image::PhantomModel::ModifiedSheppLogan, mr);
    }
    if (model_or_E.isText()) {
        keel::String lo = model_or_E.toString();
        lo.to_ascii_lower_in_place();
        if (lo == "shepp-logan")
            return make_std_ellipses(stem::image::PhantomModel::SheppLogan, mr);
        if (lo == "modified shepp-logan")
            return make_std_ellipses(stem::image::PhantomModel::ModifiedSheppLogan, mr);
        throw Error("phantom: unknown MODEL", 0, 0, "phantom", "", "numkit:phantom:model");
    }
    if (model_or_E.dims().cols() != 6)
        throw Error("phantom: E must be N-by-6", 0, 0, "phantom", "", "numkit:phantom:E");
    return model_or_E;
}

void checkBestblkArgs(const Value &IMS, keel::f64 k, Value &IMSC, keel::Allocator *mr)
{
    internal::requireRealKernelImage(IMS, "bestblk", "IMS", 1);
    if (IMS.type() == ValueType::CHAR)
        IMSC = internal::coerceToDoubleImage(IMS, mr);
    else
        internal::requireImageClass(IMS, "bestblk", "IMS", 1, internal::ImgClasses::FloatInt);
    const Value &IMSu = (IMS.type() == ValueType::CHAR) ? IMSC : IMS;
    if (IMSu.numel() < 2)
        throw Error("bestblk: IMS must have at least 2 elements",
                    0, 0, "bestblk", "", "numkit:bestblk:size");
    if (!(k >= 1.0))
        throw Error("bestblk: K must be a positive scalar",
                    0, 0, "bestblk", "", "numkit:bestblk:k");
}

void checkFftconv2Args(const Value &A, const Value &B)
{
    internal::requireImageClass(A, "fftconv2", "A", 1, internal::ImgClasses::FloatIntLog);
    internal::requireImageClass(B, "fftconv2", "B", 2, internal::ImgClasses::FloatIntLog);
}

void checkPsf2otfArgs(const Value &PSF, keel::ArrayRef<keel::usize> outsize,
                      keel::usize &inH, keel::usize &inW, keel::usize &outH, keel::usize &outW)
{
    const auto &d = PSF.dims();
    inH = d.rows();
    inW = d.cols();
    const bool is1D = (inH == 1 || inW == 1);
    outH = inH;
    outW = inW;
    if (outsize.size() >= 2) {
        outH = outsize[0];
        outW = outsize[1];
    } else if (outsize.size() == 1) {
        const keel::usize L = outsize[0];
        if (is1D) {
            if (inH == 1) { outH = 1; outW = L; }
            else          { outH = L; outW = 1; }
        } else { outH = L; outW = L; }
    }
    if (outH < inH || outW < inW)
        throw Error("psf2otf: OUTSIZE must be larger than PSF size",
                    0, 0, "psf2otf", "", "numkit:psf2otf:outsize");
}

void checkOtf2psfArgs(const Value &OTF, keel::ArrayRef<keel::usize> outsize,
                      keel::usize &inH, keel::usize &inW, keel::usize &outH, keel::usize &outW)
{
    const auto &d = OTF.dims();
    inH = d.rows();
    inW = d.cols();
    const bool is1D = (inH == 1 || inW == 1);
    outH = inH;
    outW = inW;
    if (outsize.size() == 1) {
        const keel::usize L = outsize[0];
        if (is1D) {
            if (inH == 1) { outH = 1; outW = L; }
            else          { outH = L; outW = 1; }
        } else { outH = L; outW = L; }
    } else if (outsize.size() >= 2) {
        outH = outsize[0];
        outW = outsize[1];
    }
    if (outH > inH || outW > inW)
        throw Error("otf2psf: OUTSIZE must not exceed the size of the OTF "
                    "array in any dimension",
                    0, 0, "otf2psf", "", "numkit:otf2psf:outsize");
}

void checkNormxcorr2Args(const Value &templ, const Value &img)
{
    internal::requireImageClass(templ, "normxcorr2", "TEMPLATE", 1,
                                internal::ImgClasses::FloatIntNoLog);
    internal::requireImageClass(img, "normxcorr2", "INPUT", 2,
                                internal::ImgClasses::FloatIntNoLog);
}

Value to_double_unit(const Value &I, keel::Allocator *mr)
{
    const ValueType t = I.type();
    if (isFloatType(t) || internal::isStdImageIntClass(t))
        return detail::im2double(I, mr);
    throw Error("deconvwnr: unsupported image class",
                0, 0, "deconvwnr", "", "numkit:deconvwnr:cls");
}

Value real_back_to_class(const Value &Jd, ValueType outT, keel::Allocator *mr)
{
    if (outT == ValueType::DOUBLE) return Jd;
    if (outT == ValueType::SINGLE) return detail::im2single(Jd, mr);
    if (outT == ValueType::UINT8)  return detail::im2uint8(Jd, mr);
    if (outT == ValueType::UINT16) return detail::im2uint16(Jd, mr);
    if (outT == ValueType::INT16)  return im2int16(Jd, mr);
    throw Error("deconvwnr: unsupported output class",
                0, 0, "deconvwnr", "", "numkit:deconvwnr:cls");
}

void checkDeconvwnrNsrArgs(const Value &I, const Value &PSF)
{
    internal::requireImageClass(I, "deconvwnr", "I", 1, internal::ImgClasses::FloatInt);
    internal::requireImageClass(PSF, "deconvwnr", "PSF", 2, internal::ImgClasses::DoubleOnly);
    if (PSF.dims().is3D())
        throw Error("deconvwnr: PSF must be 2-D", 0, 0, "deconvwnr", "", "numkit:deconvwnr:psf");
}

void checkDeconvwnrAcfArgs(const Value &PSF)
{
    if (PSF.dims().is3D())
        throw Error("deconvwnr: PSF must be 2-D", 0, 0, "deconvwnr", "", "numkit:deconvwnr:psf");
}

void checkEdgetaperArgs(const Value &I, const Value &PSF)
{
    const auto &dI   = I.dims();
    const auto &dPSF = PSF.dims();
    if (dI.is3D())
        throw Error("edgetaper: I must be 2-D (slice 3-D inputs and call per page)",
                    0, 0, "edgetaper", "", "numkit:edgetaper:rank");
    if (dPSF.is3D())
        throw Error("edgetaper: PSF must be 2-D",
                    0, 0, "edgetaper", "", "numkit:edgetaper:psfRank");
    const keel::usize H  = dI.rows(), W  = dI.cols();
    const keel::usize PH = dPSF.rows(), PW = dPSF.cols();
    if (H * W < 2)
        throw Error("edgetaper: I must have at least 2 elements",
                    0, 0, "edgetaper", "", "numkit:edgetaper:tooSmall");
    if (PH * PW < 2)
        throw Error("edgetaper: PSF must have at least 2 elements",
                    0, 0, "edgetaper", "", "numkit:edgetaper:psfTooSmall");
    if (2 * PH > H || 2 * PW > W)
        throw Error("edgetaper: PSF size must be smaller than half of "
                    "the image size in any nonsingleton dimension",
                    0, 0, "edgetaper", "", "numkit:edgetaper:psfSize");
}

void checkDeconvregArgs(const Value &PSF, keel::f64 np, keel::f64 lo, keel::f64 hi)
{
    if (PSF.dims().is3D())
        throw Error("deconvreg: PSF must be 2-D (slice 3-D inputs and call per page)",
                    0, 0, "deconvreg", "", "numkit:deconvreg:psf");
    if (PSF.numel() < 2)
        throw Error("deconvreg: PSF must have at least 2 elements",
                    0, 0, "deconvreg", "", "numkit:deconvreg:psfTooSmall");
    if (!keel::is_finite(np) || np < 0.0)
        throw Error("deconvreg: NP must be a finite non-negative scalar",
                    0, 0, "deconvreg", "", "numkit:deconvreg:np");
    if (!keel::is_finite(lo) || !keel::is_finite(hi) || lo < 0.0 || hi < lo)
        throw Error("deconvreg: LRANGE must be finite, non-negative, and lo <= hi",
                    0, 0, "deconvreg", "", "numkit:deconvreg:lrange");
}

struct DeconvregResult {
    Value J;
    keel::f64 lagra = 0.0;
};

template <bool IsInverse>
Value dct2Compute(const Value &A, const Value &m, const Value &n, keel::StringRef fn,
                  keel::Allocator *mr)
{
    if (A.dims().is3D())
        throw Error(keel::format("{}: input must be a 2-D matrix", fn),
                    0, 0, fn, "", keel::format("numkit:{}:mustBe2D", fn));
    const keel::usize H = A.dims().rows();
    const keel::usize W = A.dims().cols();
    keel::usize outH = H;
    keel::usize outW = W;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (!m.isUnset() && !m.isEmpty()) {
        if (n.isUnset() || n.isEmpty()) {
            if (!m.isNumeric() || m.numel() != 2u)
                throw Error(keel::format("{}: size vector must be a 2-element [M N]", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badSize", fn));
            const auto sv = coerce::viewDouble(m, scratch);
            argcheck::expectedNonNegative(sv[0], 2, "M", fn);
            argcheck::expectedNonNegative(sv[1], 2, "N", fn);
            outH = keel::as<keel::usize>(argcheck::expectedInteger(sv[0], 2, "M", fn));
            outW = keel::as<keel::usize>(argcheck::expectedInteger(sv[1], 2, "N", fn));
        } else {
            const keel::f64 md = argcheck::expectedReal(m, 2, "M", fn);
            const keel::f64 nd = argcheck::expectedReal(n, 3, "N", fn);
            argcheck::expectedNonNegative(md, 2, "M", fn);
            argcheck::expectedNonNegative(nd, 3, "N", fn);
            outH = keel::as<keel::usize>(argcheck::expectedInteger(md, 2, "M", fn));
            outW = keel::as<keel::usize>(argcheck::expectedInteger(nd, 3, "N", fn));
        }
    }

    Value out = Value::matrix(outH, outW, ValueType::DOUBLE, mr);
    if (outH == 0u || outW == 0u) return out;

    keel::MatRef<keel::f64> inRef(coerce::viewDouble(A, scratch), H, W);
    keel::Array<keel::f64> work(scratch.allocator());
    if (outH != H || outW != W) {
        work.resize(outH * outW);
        keel::MutMatRef<keel::f64> wRef(work.as_mut_ref(), outH, outW);
        keel::discard(stem::image::crop_or_pad_2d_f64(inRef, wRef));
        inRef = keel::MatRef<keel::f64>(work.as_ref(), outH, outW);
    }
    keel::MutMatRef<keel::f64> outRef(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), outH * outW),
                                      outH, outW);
    if constexpr (IsInverse) {
        keel::discard(stem::image::idct_2d(inRef, outRef, scratch.allocator()));
    } else {
        keel::discard(stem::image::dct_2d(inRef, outRef, scratch.allocator()));
    }
    return out;
}

Value dctmtxCompute(keel::f64 Nd, keel::Allocator *mr)
{
    checkDctmtxArgs(Nd);
    const keel::usize N = keel::as<keel::usize>(Nd);
    Value D = Value::matrix(N, N, ValueType::DOUBLE, mr);
    if (N == 0) return D;
    keel::discard(stem::image::dct_matrix(
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(D.dataMut<keel::f64>(), N * N), N, N)));
    return D;
}

Value integralImageCompute(const Value &I, keel::Allocator *mr)
{
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    Value out = Value::matrix(H + 1, W + 1, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::integral_image_2d(
        keel::MatRef<keel::f64>(coerce::viewDouble(I, scratch), H, W),
        keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), (H + 1) * (W + 1)), H + 1, W + 1)));
    return out;
}

Value integralImageRotatedCompute(const Value &I, keel::Allocator *mr)
{
    const keel::usize H = I.dims().rows();
    const keel::usize W = I.dims().cols();
    Value out = Value::matrix(H + 1, W + 2, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::integral_image_2d_rotated(
        keel::MatRef<keel::f64>(coerce::viewDouble(I, scratch), H, W),
        keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), (H + 1) * (W + 2)), H + 1, W + 2)));
    return out;
}

Value integralImage3Compute(const Value &V, keel::Allocator *mr)
{
    const auto &d = V.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize P = d.is3D() ? d.pages() : 1;
    Value out = Value::matrix3d(H + 1, W + 1, P + 1, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0 || P == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::image::integral_image_3d(
        keel::VolRef<keel::f64>(coerce::viewDouble(V, scratch), H, W, P),
        keel::MutVolRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), (H + 1) * (W + 1) * (P + 1)),
            H + 1, W + 1, P + 1)));
    return out;
}

keel::Tuple<Value, Value>
phantomCompute(const Value &model_or_E, keel::usize n, keel::Allocator *mr)
{
    Value E = resolvePhantomEllipses(model_or_E, mr);
    if (n == 0) n = 256;
    Value head = Value::matrix(n, n, ValueType::DOUBLE, mr);
    const keel::usize nE = E.dims().rows();
    if (nE > 0) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::image::phantom_from_ellipses(
            keel::MatRef<keel::f64>(coerce::viewDouble(E, scratch), nE, 6u),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(head.dataMut<keel::f64>(), n * n), n, n),
            scratch.allocator()));
    }
    return {keel::move(head), keel::move(E)};
}

Value bestblkCompute(const Value &IMS, keel::f64 k, keel::Allocator *mr)
{
    Value IMSC;
    checkBestblkArgs(IMS, k, IMSC, mr);
    const Value &IMSu = (IMS.type() == ValueType::CHAR) ? IMSC : IMS;

    const keel::usize nd = IMSu.numel();
    const keel::i64 K = keel::as<keel::i64>(keel::floor(k));
    Value out = Value::matrix(1, nd, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!stem::image::bestblk_compute(
            coerce::viewDouble(IMSu, scratch), K,
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nd)))
        throw Error("bestblk: IMS entries must be positive",
                    0, 0, "bestblk", "", "numkit:bestblk:vals");
    return internal::castResultToClass(out, IMSu.type(), mr);
}

Value fftconv2Compute(const Value &A, const Value &B, keel::StringRef shape, keel::Allocator *mr)
{
    checkFftconv2Args(A, B);
    const keel::usize ra = A.dims().rows(), ca = A.dims().cols();
    const keel::usize rb = B.dims().rows(), cb = B.dims().cols();
    if (ra == 0 || ca == 0 || rb == 0 || cb == 0)
        return Value::matrix(0, 0, ValueType::COMPLEX, mr);

    const keel::usize Hf = ra + rb - 1u;
    const keel::usize Wf = ca + cb - 1u;
    const keel::usize Hp = stem::image::ceil_pow2(Hf);
    const keel::usize Wp = stem::image::ceil_pow2(Wf);

    auto pad_post = [&](const Value &X, keel::usize Hpad, keel::usize Wpad) {
        const keel::i32 padSz[2] = {
            keel::as<keel::i32>(Hpad - X.dims().rows()),
            keel::as<keel::i32>(Wpad - X.dims().cols())
        };
        return detail::padarray(X, keel::ArrayRef<keel::i32>(padSz, 2u),
                                detail::PadMode::Constant, 0.0, "post", mr);
    };
    Value Ap = pad_post(A, Hp, Wp);
    Value Bp = pad_post(B, Hp, Wp);

    Value FA = dsp::fft2(Ap, Value(), Value(), mr);
    Value FB = dsp::fft2(Bp, Value(), Value(), mr);

    Value FY = Value::matrix(Hp, Wp, ValueType::COMPLEX, mr);
    const keel::usize Np = Hp * Wp;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::image::mul_c64(
        coerce::viewComplex(FA, scratch),
        coerce::viewComplex(FB, scratch),
        keel::MutArrayRef<keel::c64>(FY.dataMut<keel::c64>(), Np));

    Value Yfull = dsp::ifft2(FY, Value(), Value(), Value(), mr);
    Value Y = transformByElemWidthToDims(
        Yfull, Dims{Hf, Wf}, mr, [&](auto src, auto dst) {
            stem::image::crop_4d(src, Hp, Wp, 1u, 1u, 0u, 0u, 0u, Hf, Wf, 1u, dst);
        });

    keel::String sh = keel::String::from(shape);
    sh.to_ascii_lower_in_place();
    if (sh.empty()) sh.assign("full");
    if (sh == "full") return Y;

    keel::usize r0 = 0, c0 = 0, outH = 0, outW = 0;
    if (sh == "same") {
        r0 = rb / 2; c0 = cb / 2; outH = ra; outW = ca;
    } else if (sh == "valid") {
        if (ra < rb || ca < cb) return Value::matrix(0, 0, Y.type(), mr);
        r0 = rb - 1; c0 = cb - 1; outH = ra - rb + 1; outW = ca - cb + 1;
    } else {
        throw Error("fftconv2: shape must be 'full', 'same', or 'valid'",
                    0, 0, "fftconv2", "", "numkit:fftconv2:shape");
    }
    if (outH == 0 || outW == 0) return Value::matrix(0, 0, Y.type(), mr);

    return transformByElemWidthToDims(
        Y, Dims{outH, outW}, mr, [&](auto src, auto dst) {
            stem::image::crop_4d(src, Hf, Wf, 1u, 1u, r0, c0, 0u, outH, outW, 1u, dst);
        });
}

Value psf2otfCompute(const Value &PSF, keel::ArrayRef<keel::usize> outsize, keel::Allocator *mr)
{
    keel::usize inH = 0, inW = 0, outH = 0, outW = 0;
    checkPsf2otfArgs(PSF, outsize, inH, inW, outH, outW);
    if (outH == 0 || outW == 0) return Value::matrix(outH, outW, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> otf(outH * outW, keel::c64{0.0, 0.0}, scratch.allocator());
    if (inH > 0 && inW > 0) {
        keel::discard(stem::image::psf_to_otf(
            keel::MatRef<keel::f64>(coerce::viewDouble(PSF, scratch), inH, inW),
            keel::MutMatRef<keel::c64>(otf.as_mut_ref(), outH, outW), scratch.allocator()));
    }
    return complex_or_real_value(otf.as_ref(), outH, outW, mr);
}

Value otf2psfCompute(const Value &OTF, keel::ArrayRef<keel::usize> outsize, keel::Allocator *mr)
{
    keel::usize inH = 0, inW = 0, outH = 0, outW = 0;
    checkOtf2psfArgs(OTF, outsize, inH, inW, outH, outW);
    if (outH == 0 || outW == 0) return Value::matrix(outH, outW, ValueType::DOUBLE, mr);
    const keel::usize inN = inH * inW;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> psf(outH * outW, keel::c64{0.0, 0.0}, scratch.allocator());
    if (inN > 0) {
        keel::discard(stem::image::otf_to_psf(
            keel::MatRef<keel::c64>(coerce::viewComplex(OTF, scratch), inH, inW),
            keel::MutMatRef<keel::c64>(psf.as_mut_ref(), outH, outW), scratch.allocator()));
    }
    return complex_or_real_value(psf.as_ref(), outH, outW, mr);
}

Value normxcorr2Compute(const Value &templ, const Value &img, keel::Allocator *mr)
{
    checkNormxcorr2Args(templ, img);
    const keel::usize mH = templ.dims().rows(), mW = templ.dims().cols();
    const keel::usize bH = img.dims().rows(),   bW = img.dims().cols();
    const keel::usize outH = bH + mH - 1,       outW = bW + mW - 1;
    Value c_out = Value::matrix(outH, outW, ValueType::DOUBLE, mr);
    if (mH == 0 || mW == 0 || bH == 0 || bW == 0) return c_out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tRef = coerce::viewDouble(templ, scratch);
    if (stem::image::is_constant_f64(tRef))
        throw Error("normxcorr2: template values cannot all be the same",
                    0, 0, "normxcorr2", "", "numkit:normxcorr2:sameElementsInTemplate");
    keel::discard(stem::image::normxcorr2(
        keel::MatRef<keel::f64>(tRef, mH, mW),
        keel::MatRef<keel::f64>(coerce::viewDouble(img, scratch), bH, bW),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(c_out.dataMut<keel::f64>(), outH * outW), outH, outW),
        scratch.allocator()));
    return c_out;
}

Value checkerboardCompute(keel::usize side, keel::usize M, keel::usize N, keel::Allocator *mr)
{
    const keel::usize H = 2 * M * side;
    const keel::usize W = 2 * N * side;
    Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0 || side == 0) return out;
    keel::discard(stem::image::checkerboard(
        side, M, N,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), H * W), H, W),
        mr));
    return out;
}

Value deconvwnrScalarCompute(const Value &I, const Value &PSF, keel::f64 nsr, keel::Allocator *mr)
{
    checkDeconvwnrNsrArgs(I, PSF);
    const ValueType inT = I.type();
    Value Id = to_double_unit(I, mr);
    Value PSFd = to_double_unit(PSF, mr);

    const auto &dI = Id.dims();
    const keel::usize H = dI.rows(), W = dI.cols();
    const bool is3 = dI.is3D();
    const keel::usize P = is3 ? dI.pages() : 1;
    const keel::usize plane = H * W;

    Value J = is3 ? Value::matrix3d(H, W, P, ValueType::DOUBLE, mr)
                  : Value::matrix(H, W, ValueType::DOUBLE, mr);
    if (plane == 0 || PSFd.numel() == 0) {
        return (inT == ValueType::DOUBLE) ? J : real_back_to_class(J, inT, mr);
    }
    const keel::f64 su1[1] = {nsr};
    const keel::f64 sx1[1] = {1.0};
    const keel::MatRef<keel::f64> psf_ref(
        keel::ArrayRef<keel::f64>(PSFd.data<keel::f64>(), PSFd.numel()),
        PSFd.dims().rows(), PSFd.dims().cols());
    stem::image::deconvwnr_pages(
        keel::VolRef<keel::f64>(keel::ArrayRef<keel::f64>(Id.data<keel::f64>(), P * plane), H, W, P),
        psf_ref, keel::ArrayRef<keel::f64>(su1, 1), keel::ArrayRef<keel::f64>(sx1, 1),
        keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(J.dataMut<keel::f64>(), P * plane), H, W, P),
        mr);
    return (inT == ValueType::DOUBLE) ? J : real_back_to_class(J, inT, mr);
}

Value deconvwnrCorrCompute(const Value &I, const Value &PSF,
                             const Value &ncorr, const Value &icorr, keel::Allocator *mr)
{
    checkDeconvwnrAcfArgs(PSF);
    const ValueType inT = I.type();
    Value Id = to_double_unit(I, mr);
    Value PSFd = to_double_unit(PSF, mr);

    const auto &dI = Id.dims();
    const keel::usize H = dI.rows(), W = dI.cols();
    const bool is3 = dI.is3D();
    const keel::usize P = is3 ? dI.pages() : 1;
    const keel::usize plane = H * W;

    auto extract_acf = [&](const Value &acf, keel::StringRef name) -> keel::Array<keel::f64> {
        if (acf.numel() == 1) {
            keel::Array<keel::f64> v(mr);
            v.push_back(acf.toScalar());
            return v;
        }
        if (acf.dims().rows() == H && acf.dims().cols() == W && !acf.dims().is3D()) {
            return coerce::toDoubleArray(acf, mr);
        }
        throw Error(keel::format("deconvwnr: {} must be a scalar or same size as I "
                                 "(1-D extrapolation form not supported)", name),
                    0, 0, "deconvwnr", "", "numkit:deconvwnr:acf");
    };

    auto su = extract_acf(ncorr, "NCORR");
    auto sx = extract_acf(icorr, "ICORR");

    Value J = is3 ? Value::matrix3d(H, W, P, ValueType::DOUBLE, mr)
                  : Value::matrix(H, W, ValueType::DOUBLE, mr);
    if (plane == 0 || PSFd.numel() == 0) {
        return (inT == ValueType::DOUBLE) ? J : real_back_to_class(J, inT, mr);
    }
    const keel::MatRef<keel::f64> psf_ref(
        keel::ArrayRef<keel::f64>(PSFd.data<keel::f64>(), PSFd.numel()),
        PSFd.dims().rows(), PSFd.dims().cols());
    stem::image::deconvwnr_pages(
        keel::VolRef<keel::f64>(keel::ArrayRef<keel::f64>(Id.data<keel::f64>(), P * plane), H, W, P),
        psf_ref, su.as_ref(), sx.as_ref(),
        keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(J.dataMut<keel::f64>(), P * plane), H, W, P),
        mr);
    return (inT == ValueType::DOUBLE) ? J : real_back_to_class(J, inT, mr);
}

Value edgetaperCompute(const Value &I, const Value &PSF, keel::Allocator *mr)
{
    checkEdgetaperArgs(I, PSF);
    const ValueType inT = I.type();
    Value Id = to_double_unit(I, mr);
    Value PSFd = to_double_unit(PSF, mr);
    const keel::usize H = Id.dims().rows(), W = Id.dims().cols();
    Value Jd = Value::matrix(H, W, ValueType::DOUBLE, mr);
    keel::discard(stem::image::edgetaper_2d(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Id.data<keel::f64>(), H * W), H, W),
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(PSFd.data<keel::f64>(), PSFd.numel()),
                                PSFd.dims().rows(), PSFd.dims().cols()),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Jd.dataMut<keel::f64>(), H * W), H, W),
        mr));
    if (inT == ValueType::DOUBLE) return Jd;
    return real_back_to_class(Jd, inT, mr);
}

DeconvregResult deconvregCompute(const Value &I, const Value &PSF,
                                 keel::f64 np, keel::f64 lo, keel::f64 hi,
                                 const Value &regop, keel::Allocator *mr)
{
    checkDeconvregArgs(PSF, np, lo, hi);
    const ValueType inT = I.type();
    Value Id = to_double_unit(I, mr);
    Value PSFd = to_double_unit(PSF, mr);

    const keel::usize H = Id.dims().rows(), W = Id.dims().cols();
    if (H < 3 || W < 3)
        throw Error("deconvreg: image too small (min 3x3)",
                    0, 0, "deconvreg", "", "numkit:deconvreg:tooSmall");

    if (stem::image::all_zero_f64(keel::ArrayRef<keel::f64>(PSFd.data<keel::f64>(), PSFd.numel())))
        throw Error("deconvreg: PSF cannot be all zeros",
                    0, 0, "deconvreg", "", "numkit:deconvreg:psfAllZero");

    Value regop_d;
    keel::MatRef<keel::f64> regop_ref{};
    if (!regop.isEmpty()) {
        if (regop.dims().is3D())
            throw Error("deconvreg: REGOP must be 2-D",
                        0, 0, "deconvreg", "", "numkit:deconvreg:regop");
        regop_d = to_double_unit(regop, mr);
        regop_ref = keel::MatRef<keel::f64>(
            keel::ArrayRef<keel::f64>(regop_d.data<keel::f64>(), regop_d.numel()),
            regop_d.dims().rows(), regop_d.dims().cols());
    }

    Value Jd = Value::matrix(H, W, ValueType::DOUBLE, mr);
    const auto lagra_res = stem::image::deconvreg_2d(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(Id.data<keel::f64>(), H * W), H, W),
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(PSFd.data<keel::f64>(), PSFd.numel()),
                                PSFd.dims().rows(), PSFd.dims().cols()),
        np, lo, hi, regop_ref,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(Jd.dataMut<keel::f64>(), H * W), H, W),
        mr);
    const keel::f64 lagra = lagra_res.value_or(0.0);

    Value Jout = (inT == ValueType::DOUBLE) ? Jd : real_back_to_class(Jd, inT, mr);
    return DeconvregResult{keel::move(Jout), lagra};
}

keel::Array<keel::usize> parseOutsizeVec(const Value &outsize, keel::Allocator *alloc)
{
    keel::Array<keel::usize> out(alloc);
    if (!outsize.isUnset() && !outsize.isEmpty()) {
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        const auto vd = coerce::viewDouble(outsize, scratch);
        out.resize(vd.size());
        keel::transform(vd, [](keel::f64 x) {
            return keel::as<keel::usize>(x);
        }, out.as_mut_ref());
    }
    return out;
}

} // namespace

Value integralImage(const Value &I, const Value &orient, keel::Allocator *mr)
{
    bool rotated = false;
    if (!orient.isUnset() && !orient.isEmpty()) {
        if (!orient.isText())
            throw Error("integralImage: orientation must be 'upright' or 'rotated'",
                        0, 0, "integralImage", "", "numkit:integralImage:badOrient");
        keel::String s = orient.toString();
        s.to_ascii_lower_in_place();
        if (s == "rotated") rotated = true;
        else if (s != "upright")
            throw Error(keel::format("integralImage: unknown orientation '{}'", s),
                        0, 0, "integralImage", "", "numkit:integralImage:badOrient");
    }
    return rotated ? integralImageRotatedCompute(I, mr) : integralImageCompute(I, mr);
}

Value integralImage3(const Value &V, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (V.dims().ndim() > 3u)
        throw Error("integralImage3: input must be at most 3-D",
                    0, 0, "integralImage3", "", "numkit:integralImage3:expected3D");
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (!opts[0].isText() || !opts[0].toString().as_ref().equals_ignore_ascii_case("upright"))
            throw Error("integralImage3: orientation must be 'upright'",
                        0, 0, "integralImage3", "", "numkit:integralImage3:badOrient");
    }
    return integralImage3Compute(V, mr);
}

Value dct2(const Value &A, const Value &m, const Value &n, keel::Allocator *mr)
{
    return dct2Compute<false>(A, m, n, "dct2", mr);
}

Value idct2(const Value &B, const Value &m, const Value &n, keel::Allocator *mr)
{
    return dct2Compute<true>(B, m, n, "idct2", mr);
}

Value dctmtx(const Value &n, keel::Allocator *mr)
{
    return dctmtxCompute(n.toScalar(), mr);
}

void phantom(const Value &a1, const Value &a2, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    Value model_or_E;
    keel::usize n = 0u;
    if (a2.isUnset()) {
        if (!a1.isUnset() && !a1.isEmpty()) {
            if (a1.isText() || a1.numel() != 1u) {
                model_or_E = a1;
            } else {
                n = argcheck::arrayDim(a1, "phantom");
            }
        }
    } else {
        if (!a1.isUnset() && !a1.isEmpty()) {
            model_or_E = a1;
        }
        if (!a2.isEmpty()) {
            n = argcheck::arrayDim(a2, "phantom");
        }
    }
    auto [head, E] = phantomCompute(model_or_E, n, mr);
    if (!outs.empty()) {
        outs[0] = keel::move(head);
    }
    if (outs.size() >= 2u) {
        outs[1] = keel::move(E);
    }
}

Value normxcorr2(const Value &templ, const Value &img, keel::Allocator *mr)
{
    return normxcorr2Compute(templ, img, mr);
}

Value psf2otf(const Value &psf, const Value &outsize, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto outsizeBuf = parseOutsizeVec(outsize, scratch.allocator());
    return psf2otfCompute(psf, outsizeBuf.as_ref(), mr);
}

Value otf2psf(const Value &otf, const Value &outsize, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto outsizeBuf = parseOutsizeVec(outsize, scratch.allocator());
    return otf2psfCompute(otf, outsizeBuf.as_ref(), mr);
}

void bestblk(const Value &ims, const Value &k, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 kv = (!k.isUnset() && !k.isEmpty()) ? k.toScalar() : 100.0;
    Value v = bestblkCompute(ims, kv, mr);
    if (outs.size() <= 1u) {
        if (!outs.empty()) {
            outs[0] = keel::move(v);
        }
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto vd = coerce::viewDouble(v, scratch);
    if (!vd.empty()) {
        outs[0] = Value::scalar(vd[0], mr);
    }
    if (vd.size() >= 2u) {
        outs[1] = Value::scalar(vd[1], mr);
    }
}

Value fftconv2(const Value &A, const Value &B, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::String shape = keel::String::from("full");
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (!opts[0].isText()) {
            throw Error("fftconv2: shape must be a string",
                        0, 0, "fftconv2", "", "numkit:fftconv2:shape");
        }
        shape = opts[0].toString();
    }
    return fftconv2Compute(A, B, shape, mr);
}

Value edgetaper(const Value &I, const Value &psf, keel::Allocator *mr)
{
    return edgetaperCompute(I, psf, mr);
}

void deconvreg(const Value &I, const Value &psf, const Value &np, const Value &lrange,
               const Value &regop, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::f64 npVal = 0.0;
    keel::f64 lo = 1e-9;
    keel::f64 hi = 1e9;
    Value regopVal = Value::Empty;

    if (!np.isUnset() && !np.isEmpty()) {
        if (np.numel() != 1u) {
            throw Error("deconvreg: NP must be a scalar",
                        0, 0, "deconvreg", "", "numkit:deconvreg:np");
        }
        npVal = np.toScalar();
    }
    if (!lrange.isUnset() && !lrange.isEmpty()) {
        if (!lrange.isNumeric()) {
            throw Error("deconvreg: LRANGE must be a numeric scalar or 2-element vector",
                        0, 0, "deconvreg", "", "numkit:deconvreg:lrange");
        }
        if (lrange.numel() == 1u) {
            lo = hi = lrange.toScalar();
        } else if (lrange.numel() == 2u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vd = coerce::viewDouble(lrange, scratch);
            lo = vd[0];
            hi = vd[1];
            if (hi < lo) {
                throw Error("deconvreg: LRANGE must satisfy lo <= hi",
                            0, 0, "deconvreg", "", "numkit:deconvreg:lrange");
            }
        } else {
            throw Error("deconvreg: LRANGE must be a scalar or 2-element vector",
                        0, 0, "deconvreg", "", "numkit:deconvreg:lrange");
        }
    }
    if (!regop.isUnset() && !regop.isEmpty()) {
        regopVal = regop;
    }

    auto r = deconvregCompute(I, psf, npVal, lo, hi, regopVal, mr);
    if (!outs.empty()) {
        outs[0] = keel::move(r.J);
    }
    if (outs.size() >= 2u) {
        outs[1] = Value::scalar(r.lagra, mr);
    }
}

Value deconvwnr(const Value &I, const Value &psf, const Value &nsrOrNcorr,
                const Value &icorr, keel::Allocator *mr)
{
    if (icorr.isUnset()) {
        if (nsrOrNcorr.isUnset()) {
            return deconvwnrScalarCompute(I, psf, 0.0, mr);
        }
        if (nsrOrNcorr.numel() != 1u) {
            throw Error("deconvwnr: 3-arg NSR must be a scalar; use the "
                        "4-arg (NCORR, ICORR) form for array spectra",
                        0, 0, "deconvwnr", "", "numkit:deconvwnr:nsr");
        }
        return deconvwnrScalarCompute(I, psf, nsrOrNcorr.toScalar(), mr);
    }
    return deconvwnrCorrCompute(I, psf, nsrOrNcorr, icorr, mr);
}

Value checkerboard(const Value &side, const Value &m, const Value &n, keel::Allocator *mr)
{
    keel::usize sideVal = 10u;
    keel::usize mVal = 4u;
    keel::usize nVal = 4u;

    if (!side.isUnset() && !side.isEmpty()) {
        const keel::f64 s = side.toScalar();
        if (s < 0.0 || s != keel::floor(s)) {
            throw Error("checkerboard: SIDE must be a non-negative integer",
                        0, 0, "checkerboard", "", "numkit:checkerboard:side");
        }
        sideVal = keel::as<keel::usize>(s);
    }
    if (!m.isUnset() && !m.isEmpty()) {
        if (!m.isNumeric()) {
            throw Error("checkerboard: M must be numeric",
                        0, 0, "checkerboard", "", "numkit:checkerboard:MType");
        }
        if (m.numel() == 1u) {
            mVal = nVal = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
                argcheck::expectedReal(m, 2, "M", "checkerboard"), 2, "M", "checkerboard"));
        } else if (m.numel() >= 2u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto vd = coerce::viewDouble(m, scratch);
            mVal = keel::as<keel::usize>(vd[0]);
            nVal = keel::as<keel::usize>(vd[1]);
        }
    }
    if (!n.isUnset() && !n.isEmpty()) {
        nVal = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(n, 3, "N", "checkerboard"), 3, "N", "checkerboard"));
    }
    return checkerboardCompute(sideVal, mVal, nVal, mr);
}

void radon(const Value &I, const Value &theta, const Value &nOpt,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    internal::requireImageClass(I, "radon", "I", 1, internal::ImgClasses::FloatIntLog);
    const auto &d = I.dims();
    if (d.is3D() && d.pages() != 1u)
        throw Error("radon: I must be a 2-D image",
                    0, 0, "radon", "", "numkit:radon:rank");

    keel::usize reqN = 0u;
    if (!nOpt.isUnset() && !nOpt.isEmpty()) {
        reqN = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(nOpt, 3, "n", "radon"), 3, "n", "radon"));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> defTheta(scratch.allocator());
    keel::ArrayRef<keel::f64> thetaRef;
    if (theta.isUnset() || theta.isEmpty()) {
        defTheta.resize(180u);
        keel::iota(defTheta.as_mut_ref(), 0.0);
        thetaRef = defTheta.as_ref();
    } else {
        if (!theta.isNumeric() || theta.isComplex())
            throw Error("radon: THETA must be a real numeric vector",
                        0, 0, "radon", "", "numkit:radon:theta");
        thetaRef = coerce::viewDouble(theta, scratch);
    }

    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const auto info = stem::image::radon_output_info(H, W, reqN);
    const keel::usize nBins = info.num_bins;
    const keel::usize nAngles = thetaRef.size();

    Value R = Value::matrix(nBins, nAngles, ValueType::DOUBLE, mr);
    Value xp = (outs.size() >= 2u) ? Value::matrix(nBins, 1u, ValueType::DOUBLE, mr) : Value();

    if (H > 0u && W > 0u && nAngles > 0u) {
        keel::MutArrayRef<keel::f64> xpRef = (outs.size() >= 2u)
            ? keel::MutArrayRef<keel::f64>(xp.dataMut<keel::f64>(), nBins)
            : keel::MutArrayRef<keel::f64>();
        keel::discard(stem::image::radon_2d(
            keel::MatRef<keel::f64>(coerce::viewDouble(I, scratch), H, W),
            thetaRef, reqN,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(R.dataMut<keel::f64>(), nBins * nAngles), nBins, nAngles),
            xpRef));
    }

    outs[0] = keel::move(R);
    if (outs.size() >= 2u) outs[1] = keel::move(xp);
}

} // namespace numkit::image
