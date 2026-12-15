// toolboxes/image/src/filter/fir2d.cpp
//
// 2-D FIR filter design family (fsamp2 / ftrans2 / fwind1 / fwind2),
// delegating numerical kernels to stem::image.

#include <keel/arena.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <stem/image.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/image.hpp>
#include "type_gates.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>


namespace numkit::image {
namespace {

void checkFsamp2Args(const Value &Hd, const Value &f1, const Value &f2)
{
    internal::requireImageClassAllowComplex(Hd, "fsamp2", "Hd", 1,
                                            internal::ImgClasses::FloatIntLog);
    if (!f1.isEmpty() || !f2.isEmpty())
        throw Error("fsamp2: non-uniform-spacing form "
                    "fsamp2(f1, f2, Hd, [m n]) is not yet supported — "
                    "use the uniform fsamp2(Hd) form.",
                    0, 0, "fsamp2", "", "numkit:fsamp2:nonuniform");
    if (Hd.numel() == 0)
        throw Error("fsamp2: Hd must be nonempty",
                    0, 0, "fsamp2", "", "numkit:fsamp2:empty");
    if (Hd.dims().ndim() > 2 || Hd.dims().rows() < 1 || Hd.dims().cols() < 1)
        throw Error("fsamp2: Hd must be a nonempty 2-D matrix",
                    0, 0, "fsamp2", "", "numkit:fsamp2:shape");
}

void checkFtrans2Len(const Value &b)
{
    const keel::usize L = b.numel();
    if (L == 0)
        throw Error("ftrans2: b must be nonempty",
                    0, 0, "ftrans2", "", "numkit:ftrans2:bEmpty");
    if (L % 2 == 0)
        throw Error("ftrans2: b must be odd-length",
                    0, 0, "ftrans2", "", "numkit:ftrans2:bLen");
}

void checkFwind1Args(const Value &Hd, const Value &win1, const Value &win2)
{
    internal::requireImageClassAllowComplex(Hd, "fwind1", "Hd", 1,
                                            internal::ImgClasses::FloatOnly);
    internal::requireImageClassAllowComplex(win1, "fwind1", "win", 2,
                                            internal::ImgClasses::FloatOnly);
    if (!win2.isEmpty()) {
        internal::requireImageClassAllowComplex(win2, "fwind1", "win2", 3,
                                                internal::ImgClasses::FloatOnly);
    }
    if (Hd.numel() == 0)
        throw Error("fwind1: Hd must be nonempty",
                    0, 0, "fwind1", "", "numkit:fwind1:empty");
    if (win1.numel() < 2)
        throw Error("fwind1: window length must be >= 2",
                    0, 0, "fwind1", "", "numkit:fwind1:winShort");
}

void checkFwind2Args(const Value &Hd, const Value &W)
{
    internal::requireImageClassAllowComplex(Hd, "fwind2", "Hd", 1,
                                            internal::ImgClasses::FloatOnly);
    internal::requireImageClassAllowComplex(W, "fwind2", "win", 2,
                                            internal::ImgClasses::FloatOnly);
    if (Hd.numel() == 0)
        throw Error("fwind2: Hd must be nonempty",
                    0, 0, "fwind2", "", "numkit:fwind2:empty");
    if (W.numel() == 0)
        throw Error("fwind2: W must be nonempty",
                    0, 0, "fwind2", "", "numkit:fwind2:wEmpty");
}

Value fsamp2Compute(const Value &HdIn, const Value &f1, const Value &f2,
                    const Value &sizVal, keel::Allocator *mr)
{
    if (!f1.isEmpty() || !f2.isEmpty()) {
        internal::requireImageClassAllowComplex(HdIn, "fsamp2", "Hd", 3,
                                                internal::ImgClasses::FloatIntLog);
        if (!f1.isNumeric() || f1.isComplex() || !f2.isNumeric() || f2.isComplex())
            throw Error("fsamp2: f1 and f2 must be real numeric arrays",
                        0, 0, "fsamp2", "", "numkit:fsamp2:freq");
        if (f1.numel() == 0u || f1.numel() != f2.numel() || f1.numel() != HdIn.numel())
            throw Error("fsamp2: f1, f2, and Hd must have the same number of elements",
                        0, 0, "fsamp2", "", "numkit:fsamp2:sizeMismatch");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (!sizVal.isNumeric() || sizVal.isComplex() || sizVal.numel() != 2u)
            throw Error("fsamp2: siz must be a 2-element positive integer vector [m n]",
                        0, 0, "fsamp2", "", "numkit:fsamp2:badSiz");
        const auto sv = coerce::viewDouble(sizVal, scratch);
        const keel::i32 m_i = argcheck::expectedPositiveInteger(sv[0], 4, "siz", "fsamp2");
        const keel::i32 n_i = argcheck::expectedPositiveInteger(sv[1], 4, "siz", "fsamp2");
        const keel::usize mOut = keel::as<keel::usize>(m_i);
        const keel::usize nOut = keel::as<keel::usize>(n_i);

        Value outC = Value::matrix(mOut, nOut, ValueType::COMPLEX, mr);
        keel::discard(stem::image::fsamp2_grid(
            coerce::viewDouble(f1, scratch), coerce::viewDouble(f2, scratch), coerce::viewComplex(HdIn, scratch),
            mOut, nOut,
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(outC.dataMut<keel::c64>(), mOut * nOut), mOut, nOut),
            scratch.allocator()));
        const auto cbuf = keel::ArrayRef<keel::c64>(outC.data<keel::c64>(), mOut * nOut);
        const bool isRealOut = keel::all_of(cbuf, [](keel::c64 z) {
            return keel::abs(z.imag()) <= 1e-12;
        });
        if (!isRealOut) return outC;
        Value outR = Value::matrix(mOut, nOut, ValueType::DOUBLE, mr);
        keel::transform(cbuf, [](keel::c64 z) { return z.real(); },
                        keel::MutArrayRef<keel::f64>(outR.dataMut<keel::f64>(), mOut * nOut));
        return outR;
    }

    Value Hd0 = (HdIn.type() == ValueType::CHAR)
        ? internal::coerceToDoubleImage(HdIn, mr) : Value(HdIn);
    checkFsamp2Args(Hd0, f1, f2);

    const keel::usize H = Hd0.dims().rows();
    const keel::usize W = Hd0.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (Hd0.isComplex()) {
        Value out = Value::matrix(H, W, ValueType::COMPLEX, mr);
        keel::discard(stem::image::fsamp2(
            coerce::viewMatComplex(Hd0, scratch),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), H * W), H, W),
            scratch.allocator()));
        return out;
    }

    Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
    keel::discard(stem::image::fsamp2(
        coerce::viewMatDouble(Hd0, scratch),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), H * W), H, W),
        scratch.allocator()));
    return internal::castResultToClass(
        out,
        Hd0.type() == ValueType::SINGLE ? ValueType::SINGLE : ValueType::DOUBLE,
        mr);
}

Value ftrans2Compute(const Value &b_in, const Value &t_in, keel::Allocator *mr)
{
    checkFtrans2Len(b_in);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto b = coerce::viewDouble(b_in, scratch);
    const auto t = t_in.isEmpty() ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(t_in, scratch);
    const keel::i32 errKind = stem::image::validate_ftrans2_inputs(b, t);
    if (errKind == 1)
        throw Error("ftrans2: b must have at least one nonzero element",
                    0, 0, "ftrans2", "", "numkit:ftrans2:bZero");
    if (errKind == 2)
        throw Error("ftrans2: b must be symmetric",
                    0, 0, "ftrans2", "", "numkit:ftrans2:bSym");
    if (errKind == 3)
        throw Error("ftrans2: t must have at least one nonzero element",
                    0, 0, "ftrans2", "", "numkit:ftrans2:tZero");

    const keel::MatRef<keel::f64> t_ref = t.empty()
                                              ? keel::MatRef<keel::f64>{}
                                              : keel::MatRef<keel::f64>(t, t_in.dims().rows(), t_in.dims().cols());
    const auto k2_res = stem::image::ftrans2(b, t_ref, scratch.allocator());
    if (!k2_res.is_ok()) {
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    }
    return fromBuffer(Dims{k2_res->rows, k2_res->cols}, k2_res->data.as_ref(), ValueType::DOUBLE, mr);
}

Value fwind1Compute(const Value &Hd, const Value &win1, const Value &win2,
                    keel::Allocator *mr)
{
    checkFwind1Args(Hd, win1, win2);

    const keel::usize n = win1.numel();
    const keel::usize m_out = win2.isEmpty() ? n : win2.numel();
    const keel::usize n_out = n;
    const bool anyComplex = Hd.isComplex() || win1.isComplex()
                         || (!win2.isEmpty() && win2.isComplex());
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (anyComplex) {
        Value out = Value::matrix(m_out, n_out, ValueType::COMPLEX, mr);
        const auto st = stem::image::fwind1(
            coerce::viewMatComplex(Hd, scratch), coerce::viewComplex(win1, scratch),
            win2.isEmpty() ? keel::ArrayRef<keel::c64>{} : coerce::viewComplex(win2, scratch),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), m_out * n_out), m_out, n_out),
            scratch.allocator());
        if (!st.is_ok())
            throw Error("fwind1: 1-D window must be symmetric",
                        0, 0, "fwind1", "", "numkit:fwind1:winSym");
        return out;
    }

    Value out = Value::matrix(m_out, n_out, ValueType::DOUBLE, mr);
    const auto st = stem::image::fwind1(
        coerce::viewMatDouble(Hd, scratch), coerce::viewDouble(win1, scratch),
        win2.isEmpty() ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(win2, scratch),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), m_out * n_out), m_out, n_out),
        scratch.allocator());
    if (!st.is_ok())
        throw Error("fwind1: 1-D window must be symmetric",
                    0, 0, "fwind1", "", "numkit:fwind1:winSym");
    return out;
}

Value fwind2Compute(const Value &Hd, const Value &W, keel::Allocator *mr)
{
    checkFwind2Args(Hd, W);

    const keel::usize hw = W.dims().rows();
    const keel::usize ww = W.dims().cols();
    const bool is1d = (hw == 1 || ww == 1);
    const keel::usize mw = is1d ? W.numel() : hw;
    const keel::usize nw = is1d ? W.numel() : ww;
    const bool anyComplex = Hd.isComplex() || W.isComplex();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (anyComplex) {
        Value out = Value::matrix(mw, nw, ValueType::COMPLEX, mr);
        keel::discard(stem::image::fwind2(
            coerce::viewMatComplex(Hd, scratch),
            coerce::viewMatComplex(W, scratch),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), mw * nw), mw, nw),
            scratch.allocator()));
        return out;
    }

    Value out = Value::matrix(mw, nw, ValueType::DOUBLE, mr);
    keel::discard(stem::image::fwind2(
        coerce::viewMatDouble(Hd, scratch),
        coerce::viewMatDouble(W, scratch),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), mw * nw), mw, nw),
        scratch.allocator()));
    if (Hd.type() == ValueType::SINGLE || W.type() == ValueType::SINGLE)
        return internal::castResultToClass(out, ValueType::SINGLE, mr);
    return out;
}

} // namespace

Value fsamp2(const Value &a1, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.empty()) {
        return fsamp2Compute(a1, Value::Empty, Value::Empty, Value::Empty, mr);
    }
    if (opts.size() == 3u) {
        return fsamp2Compute(opts[1], a1, opts[0], opts[2], mr);
    }
    throw Error("fsamp2: expected fsamp2(Hd) or fsamp2(f1, f2, Hd, siz)",
                0, 0, "fsamp2", "", "numkit:fsamp2:nargin");
}

Value ftrans2(const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const Value t = (!opts.empty()) ? opts[0] : Value::Empty;
    return ftrans2Compute(b, t, mr);
}

Value fwind1(const Value &hd, const Value &win1, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.empty()) {
        return fwind1Compute(hd, win1, Value::Empty, mr);
    }
    if (opts.size() == 1u) {
        return fwind1Compute(hd, win1, opts[0], mr);
    }
    throw Error("fwind1: non-uniform frequency grid form is not supported",
                0, 0, "fwind1", "", "numkit:fwind1:nonuniform");
}

Value fwind2(const Value &hd, const Value &win, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty()) {
        throw Error("fwind2: non-uniform frequency grid form is not supported",
                    0, 0, "fwind2", "", "numkit:fwind2:nonuniform");
    }
    return fwind2Compute(hd, win, mr);
}

} // namespace numkit::image
