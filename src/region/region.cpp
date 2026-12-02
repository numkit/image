// toolboxes/image/src/region/region.cpp
//
// Thin Value/argcheck wrappers delegating connected components, binary
// perimeter/area/Euler/distance transform, Moore-Neighbor boundaries,
// regionprops, and Freeman chain codes to stem::image.

#include <keel/array.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <numkit/image/region/region.hpp>
#include <numkit/image/internal/type_gates.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::image {

namespace {

struct BwView {
    const keel::u8 *ptr = nullptr;
    keel::usize n = 0;
    keel::Array<keel::u8> owned;

    explicit BwView(keel::Allocator *mr) noexcept : owned(mr) {}

    [[nodiscard]] keel::ArrayRef<keel::u8> span() const noexcept {
        return keel::ArrayRef<keel::u8>(ptr ? ptr : owned.data(), n);
    }
};

template <typename Fn>
bool dispatchRealImageSpan(const Value &V, Fn &&fn)
{
    const keel::usize n = V.numel();
    switch (V.type()) {
        case ValueType::DOUBLE:  fn(V.doubleData(),  n); return true;
        case ValueType::SINGLE:  fn(V.singleData(),  n); return true;
        case ValueType::LOGICAL: fn(V.logicalData(), n); return true;
        case ValueType::INT8:    fn(V.int8Data(),    n); return true;
        case ValueType::INT16:   fn(V.int16Data(),   n); return true;
        case ValueType::INT32:   fn(V.int32Data(),   n); return true;
        case ValueType::INT64:   fn(V.int64Data(),   n); return true;
        case ValueType::UINT8:   fn(V.uint8Data(),   n); return true;
        case ValueType::UINT16:  fn(V.uint16Data(),  n); return true;
        case ValueType::UINT32:  fn(V.uint32Data(),  n); return true;
        case ValueType::UINT64:  fn(V.uint64Data(),  n); return true;
        default: return false;
    }
}

BwView view_bw_col_major(const Value &BW, keel::Allocator *mr)
{
    BwView v(mr);
    v.n = BW.numel();
    if (BW.isLogical()) {
        v.ptr = BW.logicalData();
        return v;
    }
    v.owned.resize(v.n);
    keel::u8 *dst = v.owned.data();
    if (!dispatchRealImageSpan(BW, [dst]<typename T>(const T *s, keel::usize n) noexcept {
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = (s[i] != T{0}) ? keel::u8{1} : keel::u8{0};
        })) {
        for (keel::usize i = 0; i < v.n; ++i)
            dst[i] = (BW.elemAsDouble(i) != 0.0) ? keel::u8{1} : keel::u8{0};
    }
    return v;
}

bool has_label_gt_one(const Value &V)
{
    if (V.isLogical()) return false;
    bool found = false;
    if (!dispatchRealImageSpan(V, [&found]<typename T>(const T *s, keel::usize n) noexcept {
            if constexpr (keel::IsFloatingPoint<T>) {
                for (keel::usize i = 0; i < n; ++i) {
                    if (s[i] > T(1.5)) { found = true; return; }
                }
            } else {
                for (keel::usize i = 0; i < n; ++i) {
                    if (s[i] > T{1}) { found = true; return; }
                }
            }
        })) {
        const keel::usize n = V.numel();
        for (keel::usize i = 0; i < n; ++i) {
            if (V.elemAsDouble(i) > 1.5) return true;
        }
    }
    return found;
}

inline keel::i32 roundPositiveLabel(keel::f64 x) noexcept
{
    if (!keel::is_finite(x) || x <= 0.0)
        return 0;
    return keel::round_sat<keel::i32>(x);
}

keel::i32 extract_rounded_labels(const Value &V, keel::MutArrayRef<keel::i32> dst)
{
    const keel::usize n = dst.size();
    keel::i32 maxLab = 0;
    keel::i32 *out = dst.data();
    if (!dispatchRealImageSpan(V, [out, &maxLab]<typename T>(const T *s, keel::usize cnt) noexcept {
            for (keel::usize i = 0; i < cnt; ++i) {
                keel::i32 v = 0;
                if constexpr (keel::IsFloatingPoint<T>) {
                    v = roundPositiveLabel(keel::as<keel::f64>(s[i]));
                } else if constexpr (sizeof(T) < sizeof(keel::i32) ||
                                     (keel::IsSigned<T> && sizeof(T) == sizeof(keel::i32))) {
                    v = (s[i] > T{0}) ? keel::as<keel::i32>(s[i]) : 0;
                } else {
                    if (s[i] > T{0}) {
                        const keel::u64 u = keel::as<keel::u64>(s[i]);
                        v = (u > keel::as<keel::u64>(keel::Limits<keel::i32>::kMax))
                                ? keel::Limits<keel::i32>::kMax
                                : keel::as<keel::i32>(u);
                    }
                }
                out[i] = v;
                if (v > maxLab) maxLab = v;
            }
        })) {
        for (keel::usize i = 0; i < n; ++i) {
            const keel::i32 v = roundPositiveLabel(V.elemAsDouble(i));
            out[i] = v;
            if (v > maxLab) maxLab = v;
        }
    }
    return maxLab;
}

inline void fillLinearRun1Based(keel::f64 *&cursor, keel::usize base0, keel::usize len) noexcept
{
    keel::f64 *dst = cursor;
    const keel::usize idx1 = base0 + 1;
    for (keel::usize i = 0; i < len; ++i)
        dst[i] = keel::as<keel::f64>(idx1 + i);
    cursor = dst + len;
}

struct IntensityReader {
    const Value *val = nullptr;
    const keel::f64 *f64p = nullptr;
    const keel::f32 *f32p = nullptr;
    const keel::u8 *u8p = nullptr;
    ValueType kind = ValueType::DOUBLE;

    IntensityReader() noexcept = default;
    IntensityReader(const Value &v, keel::usize minNumel) : val(&v), kind(v.type())
    {
        if (v.numel() >= minNumel) {
            if      (kind == ValueType::DOUBLE)  f64p = v.doubleData();
            else if (kind == ValueType::SINGLE)  f32p = v.singleData();
            else if (kind == ValueType::UINT8)   u8p  = v.uint8Data();
            else if (kind == ValueType::LOGICAL) u8p  = v.logicalData();
        }
    }

    [[nodiscard]] keel::f64 read(keel::usize idx) const
    {
        if (f64p) return f64p[idx];
        if (u8p)  return keel::as<keel::f64>(u8p[idx]);
        if (f32p) return keel::as<keel::f64>(f32p[idx]);
        return val->elemAsDouble(idx);
    }
};

void bwconncomp_argcheck(const Value &BW)
{
    internal::requireImageClass(BW, "bwconncomp", "BW", 1, internal::ImgClasses::AnyNumericReal);
}

void bwperim_argcheck(const Value &BW)
{
    internal::requireImageClassAllowComplex(BW, "bwperim", "BW", 1,
                                            internal::ImgClasses::AnyNumericReal);
}

void bwareaopen_argcheck(const Value &BW)
{
    internal::requireImageClass(BW, "bwareaopen", "BW", 1, internal::ImgClasses::AnyNumericReal);
}

void bwboundaries_argcheck(const Value &BW)
{
    internal::requireImageClass(BW, "bwboundaries", "BW", 1, internal::ImgClasses::AnyNumericReal);
}

struct CCInfo {
    keel::usize H = 0, W = 0;
    keel::usize K = 0;
    const Value *pixList = nullptr;
};

CCInfo parse_cc(const Value &CC, const char *fn)
{
    CCInfo info;
    if (!CC.isStruct() || CC.numel() != 1)
        throw Error(keel::format("{}: CC must be a 1×1 struct from bwconncomp", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notStruct", fn));
    const auto &el = CC.structArrayElem(0);
    auto need = [&](const char *name) -> const Value & {
        const Value *v = el.get(name);
        if (!v)
            throw Error(keel::format("{}: CC missing field '{}'", fn, name), 0, 0, fn, "",
                        keel::format("numkit:{}:noField", fn));
        return *v;
    };
    const Value &sz = need("ImageSize");
    if (sz.numel() < 2)
        throw Error(keel::format("{}: CC.ImageSize must have >= 2 dims", fn),
                    0, 0, fn, "", keel::format("numkit:{}:sizeDim", fn));
    info.H = keel::as<keel::usize>(sz.elemAsDouble(0));
    info.W = keel::as<keel::usize>(sz.elemAsDouble(1));
    info.K = keel::as<keel::usize>(need("NumObjects").toScalar());
    info.pixList = &need("PixelIdxList");
    return info;
}

CCInfo labelmatrix_argcheck(const Value &CC) { return parse_cc(CC, "labelmatrix"); }

CCInfo cc2bw_argcheck(const Value &CC, const Value &objects_to_keep, keel::Array<char> &keep)
{
    CCInfo info = parse_cc(CC, "cc2bw");
    const keel::usize K = info.K;
    keep.assign(K, 0);
    if (objects_to_keep.isEmpty()) {
        keel::fill(keep.begin(), keep.end(), keel::as<char>(1));
    } else {
        const keel::usize N = objects_to_keep.numel();
        if (objects_to_keep.type() == ValueType::LOGICAL) {
            if (N != K)
                throw Error("cc2bw: ObjectsToKeep logical vector length must equal NumObjects",
                            0, 0, "cc2bw", "", "numkit:cc2bw:logicalLen");
            for (keel::usize i = 0; i < K; ++i)
                keep[i] = objects_to_keep.elemAsDouble(i) != 0.0 ? 1 : 0;
        } else {
            for (keel::usize i = 0; i < N; ++i) {
                const keel::f64 v = objects_to_keep.elemAsDouble(i);
                if (!keel::is_finite(v) || v <= 0.0 || keel::floor(v) != v)
                    throw Error("cc2bw: ObjectsToKeep must be positive integers or a logical vector",
                                0, 0, "cc2bw", "", "numkit:cc2bw:badIdx");
                const keel::usize idx = keel::as<keel::usize>(v);
                if (idx > K)
                    throw Error("cc2bw: ObjectsToKeep index exceeds NumObjects",
                                0, 0, "cc2bw", "", "numkit:cc2bw:idxRange");
                keep[idx - 1] = 1;
            }
        }
    }
    return info;
}

void regionprops_argcheck(const Value &BW_or_L, keel::ArrayRef<keel::String> propsIn)
{
    internal::requireImageClass(BW_or_L, "regionprops", "BW", 1,
                                internal::ImgClasses::AnyNumericReal);
    static const char *kKnown[] = {
        "all", "basic",
        "area", "centroid", "boundingbox", "perimeter",
        "majoraxislength", "minoraxislength", "eccentricity", "orientation",
        "equivdiameter", "extent", "pixelidxlist", "pixellist",
        "meanintensity", "maxintensity", "minintensity",
        "weightedcentroid", "pixelvalues",
    };
    for (const auto &q : propsIn) {
        keel::String lc = q.clone();
        for (char &ch : lc)
            if (ch >= 'A' && ch <= 'Z') ch = char(ch + 32);
        bool ok = false;
        for (const char *k : kKnown)
            if (lc == k) { ok = true; break; }
        if (!ok)
            throw Error(keel::format("regionprops: property '{}' is not supported in this revision", q),
                        0, 0, "regionprops", "", "numkit:regionprops:badProperty");
    }
}

void bwdist_argcheck(const Value &BW)
{
    internal::requireImageClass(BW, "bwdist", "BW", 1, internal::ImgClasses::AnyNumericReal);
}

void fchcode_argcheck(const Value &bound)
{
    internal::requireImageClass(bound, "fchcode", "bound", 1,
                                internal::ImgClasses::AnyNumericReal);
    if (bound.dims().cols() != 2)
        throw Error("fchcode: bound must be K-by-2", 0, 0, "fchcode", "", "numkit:fchcode:size");
}

void bwareafilt_argcheck(const Value &BW)
{
    internal::requireImageClass(BW, "bwareafilt", "BW", 1, internal::ImgClasses::LogicalOnly);
}

void bweuler_argcheck(const Value &BW, keel::i32 conn)
{
    if (conn != 4 && conn != 8)
        throw Error("bweuler: connectivity must be 4 or 8",
                    0, 0, "bweuler", "", "numkit:bweuler:conn");
    if (BW.dims().is3D())
        throw Error("bweuler: BW must have 2 dimensions",
                    0, 0, "bweuler", "", "numkit:bweuler:dims");
}

} // anonymous

keel::Tuple<Value, Value>
bwlabel(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    if (conn != 4) conn = 8;
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    auto fg = view_bw_col_major(BW, mr);
    keel::Array<keel::i32> L(N, 0, mr);
    keel::i32 K = 0;
    if (N > 0) {
        const auto kres = stem::image::bwlabel_2d(
            keel::MatRef<keel::u8>(fg.span(), H, W), conn,
            keel::MutMatRef<keel::i32>(L.as_mut_ref(), H, W), mr);
        K = kres.value_or(0);
    }

    Value out = Value::matrix(H, W, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) od[i] = keel::as<keel::f64>(L[i]);
    return keel::make_tuple(keel::move(out), Value::scalar(keel::as<keel::f64>(K), mr));
}

keel::Tuple<Value, Value>
bwlabeln(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    const keel::usize H = BW.dims().dim(0);
    const keel::usize W = BW.dims().dim(1);
    const keel::usize D = BW.numel() / keel::max<keel::usize>(1, H * W);
    const keel::usize N = BW.numel();
    auto fg = view_bw_col_major(BW, mr);
    keel::Array<keel::i32> L(N, 0, mr);
    keel::i32 K = 0;
    if (N > 0) {
        const auto kres = stem::image::bwlabel_3d(
            keel::VolRef<keel::u8>(fg.span(), H, W, D), conn,
            keel::MutVolRef<keel::i32>(L.as_mut_ref(), H, W, D), mr);
        K = kres.value_or(0);
    }

    Value out = (BW.dims().pages() > 1)
        ? Value::matrix3d(BW.dims().rows(), BW.dims().cols(), BW.dims().pages(),
                          ValueType::DOUBLE, mr)
        : Value::matrix(BW.dims().rows(), BW.dims().cols(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) od[i] = keel::as<keel::f64>(L[i]);
    return keel::make_tuple(keel::move(out), Value::scalar(keel::as<keel::f64>(K), mr));
}

Value bwconncomp(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    bwconncomp_argcheck(BW);
    if (conn != 4) conn = 8;
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    auto fg = view_bw_col_major(BW, mr);
    stem::image::BwColumnRunsResult rres(mr);
    if (N > 0) {
        auto r = stem::image::bw_column_runs_2d(
            keel::MatRef<keel::u8>(fg.span(), H, W), conn, mr);
        if (r.is_ok()) rres = keel::move(*r);
    }
    const keel::i32 K = rres.num_labels;

    auto cc = Value::structArray(1, 1, mr);
    auto &el = cc.structArrayElem(0);
    el.put(keel::String::from("Connectivity"), Value::scalar(keel::as<keel::f64>(conn), mr));

    Value sz = Value::matrix(1, 2, ValueType::DOUBLE, mr);
    sz.doubleDataMut()[0] = keel::as<keel::f64>(H);
    sz.doubleDataMut()[1] = keel::as<keel::f64>(W);
    el.put(keel::String::from("ImageSize"), keel::move(sz));
    el.put(keel::String::from("NumObjects"), Value::scalar(keel::as<keel::f64>(K), mr));

    const keel::usize ku = keel::as<keel::usize>(K);
    Value pixList = Value::cell(1, ku, mr);
    if (ku > 0) {
        keel::Allocator *a = mr ? mr : keel::default_allocator();
        keel::Array<keel::usize> counts(ku, 0, a);
        for (const auto &run : rres.runs) {
            counts[keel::as<keel::usize>(run.label - 1)] +=
                keel::as<keel::usize>(run.r1 - run.r0 + 1);
        }
        keel::Array<keel::f64 *> ptrs(ku, nullptr, a);
        for (keel::usize k = 0; k < ku; ++k) {
            pixList.cellAt(k) = Value::matrixUninit(counts[k], 1, ValueType::DOUBLE, mr);
            ptrs[k] = pixList.cellAt(k).doubleDataMut();
        }
        for (const auto &run : rres.runs) {
            fillLinearRun1Based(ptrs[keel::as<keel::usize>(run.label - 1)],
                                keel::as<keel::usize>(run.c) * H + keel::as<keel::usize>(run.r0),
                                keel::as<keel::usize>(run.r1 - run.r0 + 1));
        }
    }
    el.put(keel::String::from("PixelIdxList"), keel::move(pixList));
    return cc;
}

Value labelmatrix(const Value &CC, keel::Allocator *mr)
{
    const CCInfo info = labelmatrix_argcheck(CC);
    const keel::usize H = info.H, W = info.W, K = info.K;
    ValueType ot;
    if      (K <= 255)           ot = ValueType::UINT8;
    else if (K <= 65535)         ot = ValueType::UINT16;
    else if (K <= 0xFFFFFFFFULL) ot = ValueType::UINT32;
    else                         ot = ValueType::DOUBLE;
    Value L = Value::matrix(H, W, ot, mr);
    auto write_label = [&](keel::usize idx0, keel::usize lab) {
        if (idx0 >= H * W) return;
        switch (ot) {
            case ValueType::UINT8:  L.uint8DataMut()[idx0]  = keel::as<keel::u8>(lab);  break;
            case ValueType::UINT16: L.uint16DataMut()[idx0] = keel::as<keel::u16>(lab); break;
            case ValueType::UINT32: L.uint32DataMut()[idx0] = keel::as<keel::u32>(lab); break;
            default:                L.doubleDataMut()[idx0] = keel::as<keel::f64>(lab); break;
        }
    };
    for (keel::usize k = 0; k < K; ++k) {
        const Value &cell = info.pixList->cellAt(k);
        for (keel::usize i = 0; i < cell.numel(); ++i) {
            const keel::usize idx1 = keel::as<keel::usize>(cell.elemAsDouble(i));
            if (idx1 > 0) write_label(idx1 - 1, k + 1);
        }
    }
    return L;
}

Value cc2bw(const Value &CC, const Value &objects_to_keep, keel::Allocator *mr)
{
    keel::Array<char> keep;
    const CCInfo info = cc2bw_argcheck(CC, objects_to_keep, keep);
    const keel::usize H = info.H, W = info.W, K = info.K;
    Value BW = Value::matrix(H, W, ValueType::LOGICAL, mr);
    keel::u8 *bd = BW.logicalDataMut();
    keel::fill(bd, bd + H * W, keel::u8{0});
    for (keel::usize k = 0; k < K; ++k) {
        if (!keep[k]) continue;
        const Value &cell = info.pixList->cellAt(k);
        for (keel::usize i = 0; i < cell.numel(); ++i) {
            const keel::usize idx1 = keel::as<keel::usize>(cell.elemAsDouble(i));
            if (idx1 > 0 && idx1 <= H * W) bd[idx1 - 1] = 1;
        }
    }
    return BW;
}

Value bwarea(const Value &BW, keel::Allocator *mr)
{
    const keel::usize N = BW.numel();
    keel::usize area_cnt = 0;
    if (BW.isLogical()) {
        const keel::u8 *d = BW.logicalData();
        for (keel::usize i = 0; i < N; ++i) {
            if (d[i] != keel::u8{0}) ++area_cnt;
        }
    } else {
        for (keel::usize i = 0; i < N; ++i) {
            if (BW.elemAsDouble(i) != 0.0) ++area_cnt;
        }
    }
    return Value::scalar(keel::as<keel::f64>(area_cnt), mr);
}

Value bwperim(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    bwperim_argcheck(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0 || W == 0) return out;
    auto fg = view_bw_col_major(BW, mr);
    (void)stem::image::bwperim_2d(
        keel::MatRef<keel::u8>(fg.span(), H, W), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W), H, W));
    return out;
}

Value bwareaopen(const Value &BW, keel::i32 P, keel::i32 conn, keel::Allocator *mr)
{
    bwareaopen_argcheck(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0 || W == 0) return out;
    auto fg = view_bw_col_major(BW, mr);
    (void)stem::image::bwareaopen_2d(
        keel::MatRef<keel::u8>(fg.span(), H, W), P, conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W), H, W), mr);
    return out;
}

Value bwboundaries(const Value &BW, keel::i32 conn, Value *Lout, keel::i32 *Nout,
                   keel::Allocator *mr)
{
    bwboundaries_argcheck(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    auto fg = view_bw_col_major(BW, mr);
    keel::Array<keel::i32> L(N, 0, mr);
    stem::image::BoundariesResult bres(mr);
    if (N > 0) {
        auto r = stem::image::bwboundaries_2d(
            keel::MatRef<keel::u8>(fg.span(), H, W), conn,
            keel::MutMatRef<keel::i32>(L.as_mut_ref(), H, W), mr);
        if (r.is_ok()) bres = keel::move(*r);
    }
    const keel::i32 K = bres.num_labels;

    if (Nout) *Nout = K;
    if (Lout) {
        Value lab = Value::matrix(H, W, ValueType::DOUBLE, mr);
        keel::f64 *ld = lab.doubleDataMut();
        for (keel::usize i = 0; i < N; ++i) ld[i] = keel::as<keel::f64>(L[i]);
        *Lout = keel::move(lab);
    }

    Value cellCol = Value::cell(keel::as<keel::usize>(K), 1, mr);
    for (keel::usize k = 0; k < keel::as<keel::usize>(K); ++k) {
        const keel::usize beg = bres.offsets[k];
        const keel::usize P = bres.offsets[k + 1] - beg;
        Value m = Value::matrix(P, 2, ValueType::DOUBLE, mr);
        keel::f64 *mb = m.doubleDataMut();
        for (keel::usize i = 0; i < P; ++i) {
            mb[i]     = keel::as<keel::f64>(bres.points[beg + i].row + 1);
            mb[P + i] = keel::as<keel::f64>(bres.points[beg + i].col + 1);
        }
        cellCol.cellAt(k) = keel::move(m);
    }
    return cellCol;
}

namespace {

struct IntensityAcc {
    keel::f64 sumI = 0.0;
    keel::f64 sumIx = 0.0;
    keel::f64 sumIy = 0.0;
    keel::f64 maxI = -keel::Limits<keel::f64>::infinity();
    keel::f64 minI =  keel::Limits<keel::f64>::infinity();
};

struct RegionPixelOutputs {
    keel::Array<Value> pixIdxVals;
    keel::Array<Value> pixListVals;
    keel::Array<Value> pixValVals;
    keel::Array<IntensityAcc> iAcc;
    keel::Array<keel::f64 *> pixIdxCur;
    keel::Array<keel::f64 *> pixListColCur;
    keel::Array<keel::f64 *> pixListRowCur;
    keel::Array<keel::f64 *> pixValCur;

    explicit RegionPixelOutputs(keel::Allocator *a) noexcept
        : pixIdxVals(a), pixListVals(a), pixValVals(a), iAcc(a),
          pixIdxCur(a), pixListColCur(a), pixListRowCur(a), pixValCur(a) {}

    void init(keel::ArrayRef<stem::image::RegionProps2D> props,
              bool wPixIdx, bool wPixList, bool needIntensity, bool wPixVal,
              keel::Allocator *mr)
    {
        const keel::usize K = props.size();
        if (wPixIdx) {
            pixIdxVals.resize(K);
            pixIdxCur.assign(K, nullptr);
            for (keel::usize k = 0; k < K; ++k) {
                const keel::usize P = keel::as<keel::usize>(props[k].area);
                pixIdxVals[k] = Value::matrixUninit(P, 1, ValueType::DOUBLE, mr);
                pixIdxCur[k] = pixIdxVals[k].doubleDataMut();
            }
        }
        if (wPixList) {
            pixListVals.resize(K);
            pixListColCur.assign(K, nullptr);
            pixListRowCur.assign(K, nullptr);
            for (keel::usize k = 0; k < K; ++k) {
                const keel::usize P = keel::as<keel::usize>(props[k].area);
                pixListVals[k] = Value::matrixUninit(P, 2, ValueType::DOUBLE, mr);
                keel::f64 *base = pixListVals[k].doubleDataMut();
                pixListColCur[k] = base;
                pixListRowCur[k] = base ? (base + P) : nullptr;
            }
        }
        if (needIntensity) {
            iAcc.assign(K, IntensityAcc{});
            if (wPixVal) {
                pixValVals.resize(K);
                pixValCur.assign(K, nullptr);
                for (keel::usize k = 0; k < K; ++k) {
                    const keel::usize P = keel::as<keel::usize>(props[k].area);
                    pixValVals[k] = Value::matrixUninit(P, 1, ValueType::DOUBLE, mr);
                    pixValCur[k] = pixValVals[k].doubleDataMut();
                }
            }
        }
    }

    void populateFromRuns(keel::ArrayRef<stem::image::BwColumnRun> runs, keel::usize H, keel::usize N,
                          bool wPixIdx, bool wPixList, bool needIntensity, bool wWCent, bool wPixVal,
                          const Value &intensity)
    {
        if (wPixIdx && !wPixList && !needIntensity) {
            for (const auto &run : runs) {
                fillLinearRun1Based(pixIdxCur[keel::as<keel::usize>(run.label - 1)],
                                    keel::as<keel::usize>(run.c) * H + keel::as<keel::usize>(run.r0),
                                    keel::as<keel::usize>(run.r1 - run.r0 + 1));
            }
            return;
        }

        IntensityReader iread;
        if (needIntensity)
            iread = IntensityReader(intensity, N);

        for (const auto &run : runs) {
            const keel::usize k = keel::as<keel::usize>(run.label - 1);
            const keel::usize col0 = keel::as<keel::usize>(run.c);
            const keel::usize r0 = keel::as<keel::usize>(run.r0);
            const keel::usize len = keel::as<keel::usize>(run.r1 - run.r0 + 1);
            const keel::usize base0 = col0 * H + r0;
            const keel::f64 x1 = keel::as<keel::f64>(col0 + 1);

            if (wPixIdx)
                fillLinearRun1Based(pixIdxCur[k], base0, len);
            if (wPixList) {
                keel::fill_n(pixListColCur[k], len, x1);
                pixListColCur[k] += len;
                fillLinearRun1Based(pixListRowCur[k], r0, len);
            }
            if (needIntensity) {
                auto &acc = iAcc[k];
                keel::f64 *pv = wPixVal ? pixValCur[k] : nullptr;
                keel::f64 runSumI = 0.0;
                const keel::usize r1Base = r0 + 1;
                for (keel::usize i = 0; i < len; ++i) {
                    const keel::f64 iv = iread.read(base0 + i);
                    runSumI += iv;
                    if (iv > acc.maxI) acc.maxI = iv;
                    if (iv < acc.minI) acc.minI = iv;
                    if (wWCent)
                        acc.sumIy += iv * keel::as<keel::f64>(r1Base + i);
                    if (pv)
                        pv[i] = iv;
                }
                acc.sumI += runSumI;
                if (wWCent)
                    acc.sumIx += runSumI * x1;
                if (pv)
                    pixValCur[k] = pv + len;
            }
        }
    }

    void populateFromLabels(keel::ArrayRef<keel::i32> L, keel::usize H, keel::usize W, keel::usize K,
                            bool wPixIdx, bool wPixList, bool needIntensity, bool wWCent, bool wPixVal,
                            const Value &intensity)
    {
        IntensityReader iread;
        if (needIntensity)
            iread = IntensityReader(intensity, H * W);

        const keel::i32 *ld = L.data();
        for (keel::usize c = 0; c < W; ++c) {
            const keel::usize colOff = c * H;
            const keel::f64 x1 = keel::as<keel::f64>(c + 1);
            for (keel::usize r = 0; r < H; ++r) {
                const keel::usize z = colOff + r;
                const keel::i32 lab = ld[z];
                if (lab <= 0 || keel::as<keel::usize>(lab) > K) continue;
                const keel::usize k = keel::as<keel::usize>(lab - 1);
                const keel::f64 y1 = keel::as<keel::f64>(r + 1);
                if (wPixIdx)
                    *pixIdxCur[k]++ = keel::as<keel::f64>(z + 1);
                if (wPixList) {
                    *pixListColCur[k]++ = x1;
                    *pixListRowCur[k]++ = y1;
                }
                if (needIntensity) {
                    auto &acc = iAcc[k];
                    const keel::f64 iv = iread.read(z);
                    acc.sumI += iv;
                    if (iv > acc.maxI) acc.maxI = iv;
                    if (iv < acc.minI) acc.minI = iv;
                    if (wWCent) {
                        acc.sumIx += iv * x1;
                        acc.sumIy += iv * y1;
                    }
                    if (wPixVal)
                        *pixValCur[k]++ = iv;
                }
            }
        }
    }
};

} // namespace

Value regionprops(const Value &BW_or_L, keel::ArrayRef<keel::String> propsIn,
                  const Value &intensity, keel::Allocator *mr)
{
    regionprops_argcheck(BW_or_L, propsIn);
    const bool haveI = !intensity.isEmpty() && intensity.numel() > 0;
    const keel::usize H = BW_or_L.dims().rows();
    const keel::usize W = BW_or_L.dims().cols();
    const keel::usize N = H * W;

    auto contains = [&](const char *p) {
        for (const auto &q : propsIn) {
            if (q.equals_ignore_ascii_case(p)) return true;
        }
        return false;
    };

    const bool basic   = propsIn.empty() || contains("basic");
    const bool wantAll = contains("all");
    const bool wArea   = basic || wantAll || contains("Area");
    const bool wCent   = basic || wantAll || contains("Centroid");
    const bool wBbox   = basic || wantAll || contains("BoundingBox");
    const bool wMajor  = wantAll || contains("MajorAxisLength");
    const bool wMinor  = wantAll || contains("MinorAxisLength");
    const bool wEcc    = wantAll || contains("Eccentricity");
    const bool wOrient = wantAll || contains("Orientation");
    const bool wEquivD = wantAll || contains("EquivDiameter");
    const bool wExtent = wantAll || contains("Extent");
    const bool wPerim  = wantAll || contains("Perimeter");
    const bool wEllipse = wMajor || wMinor || wEcc || wOrient;
    const bool wPixIdx  = wantAll || contains("PixelIdxList");
    const bool wPixList = wantAll || contains("PixelList");
    const bool wMeanI  = haveI && (wantAll || contains("MeanIntensity"));
    const bool wMaxI   = haveI && (wantAll || contains("MaxIntensity"));
    const bool wMinI   = haveI && (wantAll || contains("MinIntensity"));
    const bool wWCent  = haveI && (wantAll || contains("WeightedCentroid"));
    const bool wPixVal = haveI && (wantAll || contains("PixelValues"));
    const bool needIntensity = wMeanI || wMaxI || wMinI || wWCent || wPixVal;
    const bool needPixels = wPixIdx || wPixList || needIntensity;

    if (N == 0) {
        return Value::structArray(0, 1, mr);
    }

    stem::image::RegionPropFlags flags = stem::image::RegionPropFlags::Basic;
    if (wEllipse) flags = flags | stem::image::RegionPropFlags::Ellipse;
    if (wPerim)   flags = flags | stem::image::RegionPropFlags::Perimeter;

    const bool looksLabelled = has_label_gt_one(BW_or_L);

    keel::Array<stem::image::RegionProps2D> props(mr);
    keel::Array<stem::image::BwColumnRun> runs(mr);
    keel::Array<keel::i32> L(mr);
    if (!looksLabelled && !needPixels) {
        auto fg = view_bw_col_major(BW_or_L, mr);
        auto props_res = stem::image::region_props_bw_2d(
            keel::MatRef<keel::u8>(fg.span(), H, W), 8, flags, mr);
        if (!props_res.is_ok()) {
            return Value::structArray(0, 1, mr);
        }
        props = keel::move(*props_res);
    } else if (!looksLabelled) {
        auto fg = view_bw_col_major(BW_or_L, mr);
        auto rres = stem::image::region_props_bw_runs_2d(
            keel::MatRef<keel::u8>(fg.span(), H, W), 8, flags, mr);
        if (!rres.is_ok()) {
            return Value::structArray(0, 1, mr);
        }
        props = keel::move(rres->props);
        runs = keel::move(rres->runs);
    } else {
        L.resize(N);
        const keel::i32 K_lab = extract_rounded_labels(BW_or_L, L.as_mut_ref());
        if (K_lab <= 0) {
            return Value::structArray(0, 1, mr);
        }
        auto props_res = stem::image::region_props_2d(
            keel::MatRef<keel::i32>(L.as_ref(), H, W), K_lab, flags, mr);
        if (!props_res.is_ok()) {
            return Value::structArray(keel::as<keel::usize>(K_lab), 1, mr);
        }
        props = keel::move(*props_res);
    }

    const keel::usize K = props.size();
    Value sa = Value::structArray(K, 1, mr);
    if (K == 0) return sa;

    RegionPixelOutputs pixOut(mr ? mr : keel::default_allocator());
    if (needPixels) {
        pixOut.init(props.as_ref(), wPixIdx, wPixList, needIntensity, wPixVal, mr);
        if (!looksLabelled) {
            pixOut.populateFromRuns(runs.as_ref(), H, N, wPixIdx, wPixList,
                                    needIntensity, wWCent, wPixVal, intensity);
        } else {
            pixOut.populateFromLabels(L.as_ref(), H, W, K, wPixIdx, wPixList,
                                      needIntensity, wWCent, wPixVal, intensity);
        }
    }

    for (keel::usize idx = 0; idx < K; ++idx) {
        auto &el = sa.structArrayElem(idx);
        const auto &p = props[idx];
        const keel::usize P = keel::as<keel::usize>(p.area);
        if (wArea)
            el.put(keel::String::from("Area"), Value::scalar(keel::as<keel::f64>(p.area), mr));
        if (wCent) {
            Value cn = Value::matrix(1, 2, ValueType::DOUBLE, mr);
            cn.doubleDataMut()[0] = (p.area > 0) ? (p.centroid_x + 1.0) : 0.0;
            cn.doubleDataMut()[1] = (p.area > 0) ? (p.centroid_y + 1.0) : 0.0;
            el.put(keel::String::from("Centroid"), keel::move(cn));
        }
        if (wBbox) {
            Value bb = Value::matrix(1, 4, ValueType::DOUBLE, mr);
            bb.doubleDataMut()[0] = keel::as<keel::f64>(p.min_col) + 0.5;
            bb.doubleDataMut()[1] = keel::as<keel::f64>(p.min_row) + 0.5;
            bb.doubleDataMut()[2] = keel::as<keel::f64>(p.max_col - p.min_col + 1);
            bb.doubleDataMut()[3] = keel::as<keel::f64>(p.max_row - p.min_row + 1);
            el.put(keel::String::from("BoundingBox"), keel::move(bb));
        }
        if (wEquivD) el.put(keel::String::from("EquivDiameter"), Value::scalar(p.equiv_diameter, mr));
        if (wExtent) el.put(keel::String::from("Extent"), Value::scalar(p.extent, mr));
        if (wPerim)  el.put(keel::String::from("Perimeter"), Value::scalar(p.perimeter, mr));
        if (wMajor)  el.put(keel::String::from("MajorAxisLength"), Value::scalar(p.major_axis_length, mr));
        if (wMinor)  el.put(keel::String::from("MinorAxisLength"), Value::scalar(p.minor_axis_length, mr));
        if (wEcc)    el.put(keel::String::from("Eccentricity"), Value::scalar(p.eccentricity, mr));
        if (wOrient) el.put(keel::String::from("Orientation"), Value::scalar(p.orientation_deg, mr));

        if (needPixels) {
            if (wPixIdx)
                el.put(keel::String::from("PixelIdxList"), keel::move(pixOut.pixIdxVals[idx]));
            if (wPixList)
                el.put(keel::String::from("PixelList"), keel::move(pixOut.pixListVals[idx]));
            if (needIntensity) {
                const auto &acc = pixOut.iAcc[idx];
                if (wMeanI) el.put(keel::String::from("MeanIntensity"),
                                   Value::scalar(P ? acc.sumI / keel::as<keel::f64>(P) : 0.0, mr));
                if (wMaxI)  el.put(keel::String::from("MaxIntensity"), Value::scalar(acc.maxI, mr));
                if (wMinI)  el.put(keel::String::from("MinIntensity"), Value::scalar(acc.minI, mr));
                if (wWCent) {
                    Value wc = Value::matrix(1, 2, ValueType::DOUBLE, mr);
                    wc.doubleDataMut()[0] = (acc.sumI != 0.0) ? acc.sumIx / acc.sumI : 0.0;
                    wc.doubleDataMut()[1] = (acc.sumI != 0.0) ? acc.sumIy / acc.sumI : 0.0;
                    el.put(keel::String::from("WeightedCentroid"), keel::move(wc));
                }
                if (wPixVal) el.put(keel::String::from("PixelValues"), keel::move(pixOut.pixValVals[idx]));
            }
        }
    }
    return sa;
}

Value bwdist(const Value &BW, keel::Allocator *mr)
{
    bwdist_argcheck(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::SINGLE, mr);
    if (H == 0 || W == 0) return out;
    auto fg = view_bw_col_major(BW, mr);
    keel::Array<keel::f64> dist(H * W, 0.0, mr);
    (void)stem::image::bwdist_euclidean_2d(
        keel::MatRef<keel::u8>(fg.span(), H, W),
        keel::MutMatRef<keel::f64>(dist.as_mut_ref(), H, W), mr);
    keel::f32 *od = out.singleDataMut();
    for (keel::usize i = 0; i < H * W; ++i) od[i] = keel::as<keel::f32>(dist[i]);
    return out;
}

Value roicolor(const Value &A, const Value &low_or_v, keel::f64 high, bool is_range,
               keel::Allocator *mr)
{
    const auto &d = A.dims();
    const keel::usize H = d.rows(), W = d.cols(), P = d.is3D() ? d.pages() : 1;
    Value out = d.is3D() ? Value::matrix3d(H, W, P, ValueType::LOGICAL, mr)
                         : Value::matrix(H, W, ValueType::LOGICAL, mr);
    const keel::usize N = A.numel();
    if (N == 0) return out;
    keel::u8 *od = out.logicalDataMut();
    if (is_range) {
        const keel::f64 lo = low_or_v.toScalar();
        for (keel::usize i = 0; i < N; ++i) {
            const keel::f64 v = A.elemAsDouble(i);
            od[i] = (v >= lo && v <= high) ? 1u : 0u;
        }
    } else {
        const keel::usize M = low_or_v.numel();
        for (keel::usize i = 0; i < N; ++i) {
            const keel::f64 v = A.elemAsDouble(i);
            keel::u8 b = 0;
            for (keel::usize k = 0; k < M; ++k)
                if (v == low_or_v.elemAsDouble(k)) { b = 1; break; }
            od[i] = b;
        }
    }
    return out;
}

Value fchcode(const Value &bound, keel::Allocator *mr)
{
    fchcode_argcheck(bound);
    const keel::usize K = bound.dims().rows();
    keel::Array<keel::f64> rs(K, mr), cs(K, mr);
    for (keel::usize k = 0; k < K; ++k) {
        rs[k] = bound.elemAsDouble(k);
        cs[k] = bound.elemAsDouble(K + k);
    }
    auto cc_res = stem::image::freeman_chain_code(rs.as_ref(), cs.as_ref(), mr);
    stem::image::ChainCodeResult cc = cc_res.is_ok()
                                          ? keel::move(*cc_res)
                                          : stem::image::ChainCodeResult(mr);

    Value out = Value::structure(mr);
    Value xy0 = Value::matrix(1, 2, ValueType::DOUBLE, mr);
    if (K >= 1) {
        xy0.doubleDataMut()[0] = rs[0];
        xy0.doubleDataMut()[1] = cs[0];
    }
    out.field("x0y0") = keel::move(xy0);

    const keel::usize nCodes = cc.fcc.size();
    Value fcc = Value::matrix(1, nCodes, ValueType::DOUBLE, mr);
    Value diffV = Value::matrix(1, nCodes, ValueType::DOUBLE, mr);
    if (nCodes > 0) {
        keel::copy_n(cc.fcc.data(), nCodes, fcc.doubleDataMut());
        keel::copy_n(cc.diff.data(), nCodes, diffV.doubleDataMut());
    }
    out.field("fcc") = keel::move(fcc);
    out.field("diff") = keel::move(diffV);
    return out;
}

Value bwareafilt(const Value &BW, keel::f64 lo, keel::f64 hi, keel::usize n_keep,
                 bool keep_largest, keel::i32 conn, keel::Allocator *mr)
{
    bwareafilt_argcheck(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0 || W == 0) return out;
    auto fg = view_bw_col_major(BW, mr);
    (void)stem::image::bwareafilt_2d(
        keel::MatRef<keel::u8>(fg.span(), H, W), lo, hi, n_keep, keep_largest, conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W), H, W), mr);
    return out;
}

keel::Tuple<Value, Value>
bwselect(const Value &BW, const Value &cols, const Value &rows, keel::i32 conn,
         keel::Allocator *mr)
{
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    Value idx_out = Value::matrix(0, 1, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0)
        return keel::make_tuple(keel::move(out), keel::move(idx_out));

    const keel::usize nSeed = keel::min(cols.numel(), rows.numel());
    keel::Array<keel::i32> srows(nSeed, mr), scols(nSeed, mr);
    for (keel::usize s = 0; s < nSeed; ++s) {
        scols[s] = keel::as<keel::i32>(cols.elemAsDouble(s)) - 1;
        srows[s] = keel::as<keel::i32>(rows.elemAsDouble(s)) - 1;
    }
    auto fg = view_bw_col_major(BW, mr);
    keel::u8 *od = out.logicalDataMut();
    (void)stem::image::bwselect_2d(
        keel::MatRef<keel::u8>(fg.span(), H, W), srows.as_ref(), scols.as_ref(), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(od, H * W), H, W), mr);

    keel::Array<keel::f64> idx_v(mr);
    for (keel::usize i = 0; i < H * W; ++i) {
        if (od[i]) idx_v.push_back(keel::as<keel::f64>(i + 1));
    }
    idx_out = Value::matrix(idx_v.size(), 1, ValueType::DOUBLE, mr);
    if (!idx_v.empty()) keel::copy_n(idx_v.data(), idx_v.size(), idx_out.doubleDataMut());
    return keel::make_tuple(keel::move(out), keel::move(idx_out));
}

Value bweuler(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    bweuler_argcheck(BW, conn);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    keel::f64 euler = 0.0;
    if (H > 0 && W > 0) {
        auto fg = view_bw_col_major(BW, mr);
        const auto res = stem::image::bweuler_2d(keel::MatRef<keel::u8>(fg.span(), H, W), conn);
        euler = res.value_or(0.0);
    }
    return Value::scalar(euler, mr);
}

} // namespace numkit::image
