// toolboxes/image/src/region/region.cpp
//
// Thin Value/check wrappers delegating connected components, binary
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

#include <numkit/image.hpp>
#include "type_gates.hpp"
#include "image_internal.hpp"
#include <numkit/value/value_factory.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::image {

namespace {

void checkBwconncompArgs(const Value &BW)
{
    internal::requireImageClass(BW, "bwconncomp", "BW", 1, internal::ImgClasses::AnyNumericReal);
}

void checkBwperimArgs(const Value &BW)
{
    internal::requireImageClassAllowComplex(BW, "bwperim", "BW", 1,
                                            internal::ImgClasses::AnyNumericReal);
}

void checkBwareaopenArgs(const Value &BW)
{
    internal::requireImageClass(BW, "bwareaopen", "BW", 1, internal::ImgClasses::AnyNumericReal);
}

void checkBwboundariesArgs(const Value &BW)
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
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const auto szv = sz.viewDouble(scratch);
    info.H = keel::as<keel::usize>(szv[0]);
    info.W = keel::as<keel::usize>(szv[1]);
    info.K = keel::as<keel::usize>(need("NumObjects").toScalar());
    info.pixList = &need("PixelIdxList");
    return info;
}

CCInfo checkLabelmatrixArgs(const Value &CC) { return parse_cc(CC, "labelmatrix"); }

CCInfo checkCc2bwArgs(const Value &CC, const Value &objects_to_keep, keel::Array<keel::u8> &keep)
{
    CCInfo info = parse_cc(CC, "cc2bw");
    const keel::usize K = info.K;
    keep.assign(K, keel::u8{0u});
    if (objects_to_keep.isEmpty()) {
        keel::fill(keep.begin(), keep.end(), keel::u8{1u});
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        const keel::i32 status = stem::image::parse_cc2bw_keep_mask(
            objects_to_keep.viewDouble(scratch), objects_to_keep.isLogical(), K, keep.as_mut_ref());
        if (status == 1)
            throw Error("cc2bw: ObjectsToKeep logical vector length must equal NumObjects",
                        0, 0, "cc2bw", "", "numkit:cc2bw:logicalLen");
        if (status == 2)
            throw Error("cc2bw: ObjectsToKeep must be positive integers or a logical vector",
                        0, 0, "cc2bw", "", "numkit:cc2bw:badIdx");
        if (status == 3)
            throw Error("cc2bw: ObjectsToKeep index exceeds NumObjects",
                        0, 0, "cc2bw", "", "numkit:cc2bw:idxRange");
    }
    return info;
}

void checkRegionpropsArgs(const Value &BW_or_L, keel::ArrayRef<keel::String> propsIn)
{
    internal::requireImageClass(BW_or_L, "regionprops", "BW", 1,
                                internal::ImgClasses::AnyNumericReal);
    keel::for_each(propsIn, [](const keel::String &q) {
        if (!stem::image::is_known_regionprop_name(q.as_ref()))
            throw Error(keel::format("regionprops: property '{}' is not supported in this revision", q),
                        0, 0, "regionprops", "", "numkit:regionprops:badProperty");
    });
}

void checkBwdistArgs(const Value &BW)
{
    internal::requireImageClass(BW, "bwdist", "BW", 1, internal::ImgClasses::AnyNumericReal);
}

void checkFchcodeArgs(const Value &bound)
{
    internal::requireImageClass(bound, "fchcode", "bound", 1,
                                internal::ImgClasses::AnyNumericReal);
    if (bound.dims().cols() != 2)
        throw Error("fchcode: bound must be K-by-2", 0, 0, "fchcode", "", "numkit:fchcode:size");
}

void checkBwareafiltArgs(const Value &BW)
{
    internal::requireImageClass(BW, "bwareafilt", "BW", 1, internal::ImgClasses::LogicalOnly);
}

void checkBweulerArgs(const Value &BW, keel::i32 conn)
{
    if (conn != 4 && conn != 8)
        throw Error("bweuler: connectivity must be 4 or 8",
                    0, 0, "bweuler", "", "numkit:bweuler:conn");
    if (BW.dims().is3D())
        throw Error("bweuler: BW must have 2 dimensions",
                    0, 0, "bweuler", "", "numkit:bweuler:dims");
}

keel::Tuple<Value, Value>
bwlabelCore(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    if (conn != 4) conn = 8;
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fg = BW.viewLogicalBytes(scratch);
    keel::Array<keel::i32> L(N, 0, mr);
    keel::i32 K = 0;
    if (N > 0) {
        const auto kres = stem::image::bwlabel_2d(
            keel::MatRef<keel::u8>(fg, H, W), conn,
            keel::MutMatRef<keel::i32>(L.as_mut_ref(), H, W), mr);
        K = kres.value_or(0);
    }

    Value out = numkit::fromBufferDouble(Dims(H, W), L.as_ref(), mr);
    return keel::make_tuple(keel::move(out), Value::scalar(keel::as<keel::f64>(K), mr));
}

keel::Tuple<Value, Value>
bwlabelnCore(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    const keel::usize H = BW.dims().dim(0);
    const keel::usize W = BW.dims().dim(1);
    const keel::usize D = BW.numel() / keel::max<keel::usize>(1, H * W);
    const keel::usize N = BW.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fg = BW.viewLogicalBytes(scratch);
    keel::Array<keel::i32> L(N, 0, mr);
    keel::i32 K = 0;
    if (N > 0) {
        const auto kres = stem::image::bwlabel_3d(
            keel::VolRef<keel::u8>(fg, H, W, D), conn,
            keel::MutVolRef<keel::i32>(L.as_mut_ref(), H, W, D), mr);
        K = kres.value_or(0);
    }

    Value out = numkit::fromBufferDouble(BW.dims(), L.as_ref(), mr);
    return keel::make_tuple(keel::move(out), Value::scalar(keel::as<keel::f64>(K), mr));
}

} // anonymous

namespace detail {

Value bwconncomp(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    checkBwconncompArgs(BW);
    if (conn != 4) conn = 8;
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fg = BW.viewLogicalBytes(scratch);
    stem::image::BwColumnRunsResult rres(mr);
    if (N > 0) {
        auto r = stem::image::bw_column_runs_2d(
            keel::MatRef<keel::u8>(fg, H, W), conn, mr);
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
        stem::image::bw_runs_count_per_label(rres.runs.as_ref(), counts.as_mut_ref());
        keel::Array<keel::f64 *> ptrs(ku, nullptr, a);
        keel::Array<keel::usize> kIdxs(ku, 0, a);
        keel::iota(kIdxs.as_mut_ref(), keel::usize{0u});
        keel::for_each(kIdxs.as_ref(), [&](keel::usize k) {
            pixList.cellAt(k) = Value::matrixUninit(counts[k], 1, ValueType::DOUBLE, mr);
            ptrs[k] = pixList.cellAt(k).doubleDataMut();
        });
        stem::image::bw_runs_scatter_linear_1based(rres.runs.as_ref(), H, ptrs.as_mut_ref());
    }
    el.put(keel::String::from("PixelIdxList"), keel::move(pixList));
    return cc;
}

} // namespace detail

namespace {

Value labelmatrixCore(const Value &CC, keel::Allocator *mr)
{
    const CCInfo info = checkLabelmatrixArgs(CC);
    const keel::usize H = info.H, W = info.W, K = info.K;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value L;
    auto fillLabels = [&]<class T>(T *, ValueType vt) {
        L = Value::matrix(H, W, vt, mr);
        keel::MutArrayRef<T> dst = L.asMutArrayRef<T>();
        keel::usize k = 0u;
        if (!dst.empty() && K > 0u) {
            keel::for_each(info.pixList->cellDataVec().as_ref().slice(0u, K), [&](const Value &cell) {
                ++k;
                stem::image::scatter_cc_label_1based(cell.viewDouble(scratch), k, dst);
            });
        }
    };
    if      (K <= 255u)          fillLabels(static_cast<keel::u8 *>(nullptr),  ValueType::UINT8);
    else if (K <= 65535u)        fillLabels(static_cast<keel::u16 *>(nullptr), ValueType::UINT16);
    else if (K <= 0xFFFFFFFFULL) fillLabels(static_cast<keel::u32 *>(nullptr), ValueType::UINT32);
    else                         fillLabels(static_cast<keel::f64 *>(nullptr), ValueType::DOUBLE);
    return L;
}

Value cc2bwCore(const Value &CC, const Value &objects_to_keep, keel::Allocator *mr)
{
    keel::Array<keel::u8> keep;
    const CCInfo info = checkCc2bwArgs(CC, objects_to_keep, keep);
    const keel::usize H = info.H, W = info.W, K = info.K;
    Value BW = Value::matrix(H, W, ValueType::LOGICAL, mr);
    keel::MutArrayRef<keel::u8> bd(BW.logicalDataMut(), H * W);
    if (!bd.empty()) {
        keel::zero(bd);
    }
    if (K > 0u && !bd.empty()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::usize k = 0u;
        keel::for_each(info.pixList->cellDataVec().as_ref().slice(0u, K), [&](const Value &cell) {
            if (keep[k++] != 0u) {
                stem::image::scatter_cc_label_1based(cell.viewDouble(scratch), 1u, bd);
            }
        });
    }
    return BW;
}

Value bwareaCore(const Value &BW, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize area_cnt = stem::image::count_nonzero_u8(BW.viewLogicalBytes(scratch));
    return Value::scalar(keel::as<keel::f64>(area_cnt), mr);
}

Value bwperimCore(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    checkBwperimArgs(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0 || W == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::bwperim_2d(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W), H, W));
    return out;
}

Value bwareaopenCore(const Value &BW, keel::i32 P, keel::i32 conn, keel::Allocator *mr)
{
    checkBwareaopenArgs(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0 || W == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::bwareaopen_2d(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W), P, conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W), H, W), mr);
    return out;
}

Value bwboundariesCore(const Value &BW, keel::i32 conn, Value *Lout, keel::i32 *Nout,
                       keel::Allocator *mr)
{
    checkBwboundariesArgs(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const keel::usize N = H * W;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fg = BW.viewLogicalBytes(scratch);
    keel::Array<keel::i32> L(N, 0, mr);
    stem::image::BoundariesResult bres(mr);
    if (N > 0) {
        auto r = stem::image::bwboundaries_2d(
            keel::MatRef<keel::u8>(fg, H, W), conn,
            keel::MutMatRef<keel::i32>(L.as_mut_ref(), H, W), mr);
        if (r.is_ok()) bres = keel::move(*r);
    }
    const keel::i32 K = bres.num_labels;

    if (Nout) *Nout = K;
    if (Lout) {
        *Lout = numkit::fromBufferDouble(Dims(H, W), L.as_ref(), mr);
    }

    return Value::cellFromGrid(keel::as<keel::usize>(K), 1u, mr, [&](keel::usize k, keel::usize) -> Value {
        const keel::usize beg = bres.offsets[k];
        const keel::usize P = bres.offsets[k + 1] - beg;
        Value m = Value::matrix(P, 2, ValueType::DOUBLE, mr);
        if (P > 0u) {
            stem::image::unpack_boundary_points_1based(
                bres.points.as_ref().slice(beg, P), false, m.asMutArrayRef<keel::f64>());
        }
        return m;
    });
}

Value regionpropsCore(const Value &BW_or_L, keel::ArrayRef<keel::String> propsIn,
                      const Value &intensity, keel::Allocator *mr)
{
    checkRegionpropsArgs(BW_or_L, propsIn);
    const bool haveI = !intensity.isEmpty() && intensity.numel() > 0;
    const keel::usize H = BW_or_L.dims().rows();
    const keel::usize W = BW_or_L.dims().cols();
    const keel::usize N = H * W;

    auto contains = [&](const char *p) {
        return keel::any_of(propsIn, [&](const keel::String &q) {
            return q.equals_ignore_ascii_case(p);
        });
    };

    const bool basic    = propsIn.empty() || contains("basic");
    const bool wantAll  = contains("all");
    const bool wArea    = basic || wantAll || contains("Area");
    const bool wCent    = basic || wantAll || contains("Centroid");
    const bool wBbox    = basic || wantAll || contains("BoundingBox");
    const bool wMajor   = wantAll || contains("MajorAxisLength");
    const bool wMinor   = wantAll || contains("MinorAxisLength");
    const bool wEcc     = wantAll || contains("Eccentricity");
    const bool wOrient  = wantAll || contains("Orientation");
    const bool wEquivD  = wantAll || contains("EquivDiameter");
    const bool wExtent  = wantAll || contains("Extent");
    const bool wPerim   = wantAll || contains("Perimeter");
    const bool wEllipse = wMajor || wMinor || wEcc || wOrient;
    const bool wPixIdx  = wantAll || contains("PixelIdxList");
    const bool wPixList = wantAll || contains("PixelList");
    const bool wMeanI   = haveI && (wantAll || contains("MeanIntensity"));
    const bool wMaxI    = haveI && (wantAll || contains("MaxIntensity"));
    const bool wMinI    = haveI && (wantAll || contains("MinIntensity"));
    const bool wWCent   = haveI && (wantAll || contains("WeightedCentroid"));
    const bool wPixVal  = haveI && (wantAll || contains("PixelValues"));
    const bool needIntensity = wMeanI || wMaxI || wMinI || wWCent || wPixVal;
    const bool needPixels = wPixIdx || wPixList || needIntensity;

    if (N == 0) {
        return Value::structArray(0, 1, mr);
    }

    stem::image::RegionPropFlags flags = stem::image::RegionPropFlags::Basic;
    if (wEllipse) flags = flags | stem::image::RegionPropFlags::Ellipse;
    if (wPerim)   flags = flags | stem::image::RegionPropFlags::Perimeter;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool looksLabelled = !BW_or_L.isLogical() && stem::image::has_label_gt_one(BW_or_L.viewDouble(scratch));

    keel::Array<stem::image::RegionProps2D> props(mr);
    keel::Array<stem::image::BwColumnRun> runs(mr);
    keel::Array<keel::i32> L(mr);
    if (!looksLabelled && !needPixels) {
        const auto fg = BW_or_L.viewLogicalBytes(scratch);
        auto props_res = stem::image::region_props_bw_2d(
            keel::MatRef<keel::u8>(fg, H, W), 8, flags, mr);
        if (!props_res.is_ok()) {
            return Value::structArray(0, 1, mr);
        }
        props = keel::move(*props_res);
    } else if (!looksLabelled) {
        const auto fg = BW_or_L.viewLogicalBytes(scratch);
        auto rres = stem::image::region_props_bw_runs_2d(
            keel::MatRef<keel::u8>(fg, H, W), 8, flags, mr);
        if (!rres.is_ok()) {
            return Value::structArray(0, 1, mr);
        }
        props = keel::move(rres->props);
        runs = keel::move(rres->runs);
    } else {
        L.resize(N);
        const keel::i32 K_lab = stem::image::extract_rounded_labels(BW_or_L.viewDouble(scratch), L.as_mut_ref());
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

    keel::Allocator *a = mr ? mr : keel::default_allocator();
    keel::Array<keel::usize> kIdxs(K, 0, a);
    keel::iota(kIdxs.as_mut_ref(), keel::usize{0u});

    keel::Array<Value> pixIdxVals(a);
    keel::Array<Value> pixListVals(a);
    keel::Array<Value> pixValVals(a);
    keel::Array<stem::image::RegionIntensityStats> iStats(a);
    keel::Array<keel::f64 *> pixIdxCur(a);
    keel::Array<keel::f64 *> pixListColCur(a);
    keel::Array<keel::f64 *> pixListRowCur(a);
    keel::Array<keel::f64 *> pixValCur(a);

    if (needPixels) {
        if (wPixIdx) {
            pixIdxVals.resize(K);
            pixIdxCur.assign(K, nullptr);
            keel::for_each(kIdxs.as_ref(), [&](keel::usize k) {
                const keel::usize P = keel::as<keel::usize>(props[k].area);
                pixIdxVals[k] = Value::matrixUninit(P, 1, ValueType::DOUBLE, mr);
                pixIdxCur[k] = pixIdxVals[k].doubleDataMut();
            });
        }
        if (wPixList) {
            pixListVals.resize(K);
            pixListColCur.assign(K, nullptr);
            pixListRowCur.assign(K, nullptr);
            keel::for_each(kIdxs.as_ref(), [&](keel::usize k) {
                const keel::usize P = keel::as<keel::usize>(props[k].area);
                pixListVals[k] = Value::matrixUninit(P, 2, ValueType::DOUBLE, mr);
                keel::f64 *base = pixListVals[k].doubleDataMut();
                pixListColCur[k] = base;
                pixListRowCur[k] = base ? (base + P) : nullptr;
            });
        }
        if (needIntensity) {
            iStats.assign(K, stem::image::RegionIntensityStats{});
            if (wPixVal) {
                pixValVals.resize(K);
                pixValCur.assign(K, nullptr);
                keel::for_each(kIdxs.as_ref(), [&](keel::usize k) {
                    const keel::usize P = keel::as<keel::usize>(props[k].area);
                    pixValVals[k] = Value::matrixUninit(P, 1, ValueType::DOUBLE, mr);
                    pixValCur[k] = pixValVals[k].doubleDataMut();
                });
            }
        }

        const keel::ArrayRef<keel::f64> intRef = needIntensity ? intensity.viewDouble(scratch)
                                                               : keel::ArrayRef<keel::f64>{};
        if (!looksLabelled) {
            stem::image::regionprops_accumulate_from_runs(
                runs.as_ref(), H,
                pixIdxCur.as_mut_ref(), pixListColCur.as_mut_ref(), pixListRowCur.as_mut_ref(),
                intRef, wWCent, iStats.as_mut_ref(), pixValCur.as_mut_ref());
        } else {
            stem::image::regionprops_accumulate_from_labels(
                L.as_ref(), H, W, K,
                pixIdxCur.as_mut_ref(), pixListColCur.as_mut_ref(), pixListRowCur.as_mut_ref(),
                intRef, wWCent, iStats.as_mut_ref(), pixValCur.as_mut_ref());
        }
    }

    keel::for_each(kIdxs.as_ref(), [&](keel::usize idx) {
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
                el.put(keel::String::from("PixelIdxList"), keel::move(pixIdxVals[idx]));
            if (wPixList)
                el.put(keel::String::from("PixelList"), keel::move(pixListVals[idx]));
            if (needIntensity) {
                const auto &acc = iStats[idx];
                if (wMeanI) el.put(keel::String::from("MeanIntensity"),
                                   Value::scalar(P ? acc.sum_i / keel::as<keel::f64>(P) : 0.0, mr));
                if (wMaxI)  el.put(keel::String::from("MaxIntensity"), Value::scalar(acc.max_i, mr));
                if (wMinI)  el.put(keel::String::from("MinIntensity"), Value::scalar(acc.min_i, mr));
                if (wWCent) {
                    Value wc = Value::matrix(1, 2, ValueType::DOUBLE, mr);
                    wc.doubleDataMut()[0] = (acc.sum_i != 0.0) ? acc.sum_ix / acc.sum_i : 0.0;
                    wc.doubleDataMut()[1] = (acc.sum_i != 0.0) ? acc.sum_iy / acc.sum_i : 0.0;
                    el.put(keel::String::from("WeightedCentroid"), keel::move(wc));
                }
                if (wPixVal) el.put(keel::String::from("PixelValues"), keel::move(pixValVals[idx]));
            }
        }
    });
    return sa;
}

Value bwdistCore(const Value &BW, stem::image::DistanceMetric metric,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    checkBwdistArgs(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    const ValueType distType = (metric == stem::image::DistanceMetric::Euclidean)
        ? ValueType::SINGLE : ValueType::DOUBLE;

    if (H == 0u || W == 0u) {
        if (outs.size() >= 2u) outs[1] = Value::matrix(H, W, ValueType::UINT32, mr);
        return Value::matrix(H, W, distType, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto fg = BW.viewLogicalBytes(scratch);
    const keel::MatRef<keel::u8> fgMat(fg, H, W);

    Value distOut;
    if (metric == stem::image::DistanceMetric::Euclidean) {
        keel::Array<keel::f64> dist(H * W, 0.0, scratch.allocator());
        (void)stem::image::bwdist_euclidean_2d(
            fgMat, keel::MutMatRef<keel::f64>(dist.as_mut_ref(), H, W), scratch.allocator());
        distOut = Value::fromBuffer(Dims(H, W), dist.as_ref(), ValueType::SINGLE, mr);
    } else {
        const auto cm = (metric == stem::image::DistanceMetric::Cityblock)
            ? stem::image::ChamferMetric::Cityblock
            : (metric == stem::image::DistanceMetric::Chessboard)
                ? stem::image::ChamferMetric::Chessboard
                : stem::image::ChamferMetric::QuasiEuclidean;
        distOut = Value::matrix(H, W, ValueType::DOUBLE, mr);
        (void)stem::image::bwdist_chamfer_2d(
            fgMat, cm, keel::MutMatRef<keel::f64>(distOut.asMutArrayRef<keel::f64>(), H, W));
    }

    if (outs.size() >= 2u) {
        Value idxOut = Value::matrix(H, W, ValueType::UINT32, mr);
        (void)stem::image::bwdist_idx_2d(
            fgMat, metric, keel::MutMatRef<keel::u32>(idxOut.asMutArrayRef<keel::u32>(), H, W),
            scratch.allocator());
        outs[1] = keel::move(idxOut);
    }
    return distOut;
}

Value roicolorCore(const Value &A, const Value &low_or_v, keel::f64 high, bool is_range,
                   keel::Allocator *mr)
{
    const auto &d = A.dims();
    const keel::usize H = d.rows(), W = d.cols(), P = d.is3D() ? d.pages() : 1;
    Value out = d.is3D() ? Value::matrix3d(H, W, P, ValueType::LOGICAL, mr)
                         : Value::matrix(H, W, ValueType::LOGICAL, mr);
    const keel::usize N = A.numel();
    if (N == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::MutArrayRef<keel::u8> dst(out.logicalDataMut(), N);
    if (is_range) {
        stem::image::roicolor_range(
            A.viewDouble(scratch), low_or_v.toScalar(), high, dst);
    } else {
        stem::image::roicolor_values(
            A.viewDouble(scratch), low_or_v.viewDouble(scratch), dst);
    }
    return out;
}

Value fchcodeCore(const Value &bound, keel::Allocator *mr)
{
    checkFchcodeArgs(bound);
    const keel::usize K = bound.dims().rows();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = bound.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> rs = (K > 0u) ? bv.slice(0u, K) : keel::ArrayRef<keel::f64>{};
    const keel::ArrayRef<keel::f64> cs = (K > 0u) ? bv.slice(K, K) : keel::ArrayRef<keel::f64>{};
    auto cc_res = stem::image::freeman_chain_code(rs, cs, mr);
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

    out.field("fcc") = Value::fromRow(cc.fcc.as_ref(), mr);
    out.field("diff") = Value::fromRow(cc.diff.as_ref(), mr);
    return out;
}

Value bwareafiltCore(const Value &BW, keel::f64 lo, keel::f64 hi, keel::usize n_keep,
                     bool keep_largest, keel::i32 conn, keel::Allocator *mr)
{
    checkBwareafiltArgs(BW);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    if (H == 0 || W == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::image::bwareafilt_2d(
        keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W), lo, hi, n_keep, keep_largest, conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W), H, W), mr);
    return out;
}

keel::Tuple<Value, Value>
bwselectCore(const Value &BW, const Value &cols, const Value &rows, keel::i32 conn,
             keel::Allocator *mr)
{
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    Value out = Value::matrix(H, W, ValueType::LOGICAL, mr);
    Value idx_out = Value::matrix(0, 1, ValueType::DOUBLE, mr);
    if (H == 0 || W == 0)
        return keel::make_tuple(keel::move(out), keel::move(idx_out));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize nSeed = keel::min(cols.numel(), rows.numel());
    keel::Array<keel::i32> srows(nSeed, mr), scols(nSeed, mr);
    if (nSeed > 0u) {
        stem::image::coords_1based_to_0based_i32(cols.viewDouble(scratch).slice(0u, nSeed), scols.as_mut_ref());
        stem::image::coords_1based_to_0based_i32(rows.viewDouble(scratch).slice(0u, nSeed), srows.as_mut_ref());
    }
    const auto fg = BW.viewLogicalBytes(scratch);
    (void)stem::image::bwselect_2d(
        keel::MatRef<keel::u8>(fg, H, W), srows.as_ref(), scols.as_ref(), conn,
        keel::MutMatRef<keel::u8>(keel::MutArrayRef<keel::u8>(out.logicalDataMut(), H * W), H, W), mr);

    keel::Array<keel::f64> idx_v(mr);
    stem::image::nonzero_indices_1based(keel::ArrayRef<keel::u8>(out.logicalData(), H * W), idx_v);
    idx_out = Value::fromCol(idx_v.as_ref(), mr);
    return keel::make_tuple(keel::move(out), keel::move(idx_out));
}

Value bweulerCore(const Value &BW, keel::i32 conn, keel::Allocator *mr)
{
    checkBweulerArgs(BW, conn);
    const keel::usize H = BW.dims().rows();
    const keel::usize W = BW.dims().cols();
    keel::f64 euler = 0.0;
    if (H > 0 && W > 0) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto res = stem::image::bweuler_2d(keel::MatRef<keel::u8>(BW.viewLogicalBytes(scratch), H, W), conn);
        euler = res.value_or(0.0);
    }
    return Value::scalar(euler, mr);
}

} // anonymous

void bwlabel(const Value &BW, const Value &connVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 conn = (!connVal.isUnset() && !connVal.isEmpty())
                               ? keel::as<keel::i32>(connVal.toScalar()) : 8;
    auto [L, n] = bwlabelCore(BW, conn, mr);
    if (!outs.empty()) outs[0] = keel::move(L);
    if (outs.size() >= 2u) outs[1] = keel::move(n);
}

void bwlabeln(const Value &BW, const Value &connVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 conn = (!connVal.isUnset() && !connVal.isEmpty())
                               ? keel::as<keel::i32>(connVal.toScalar()) : 0;
    auto [L, n] = bwlabelnCore(BW, conn, mr);
    if (!outs.empty()) outs[0] = keel::move(L);
    if (outs.size() >= 2u) outs[1] = keel::move(n);
}

Value bwconncomp(const Value &BW, const Value &connVal, keel::Allocator *mr)
{
    const keel::i32 conn = (!connVal.isUnset() && !connVal.isEmpty())
                               ? keel::as<keel::i32>(connVal.toScalar()) : 8;
    return detail::bwconncomp(BW, conn, mr);
}

Value labelmatrix(const Value &CC, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    return labelmatrixCore(CC, mr);
}

Value cc2bw(const Value &CC, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value objs;
    argcheck::ArgParser ap(opts, "cc2bw", 2u);
    ap.forEachRawNvPair([&](keel::StringRef name, const Value &val) {
        if (name.equals_ignore_ascii_case("objectstokeep")) {
            objs = val;
        } else {
            throw Error(keel::format("cc2bw: unknown option '{}'", name),
                        0, 0, "cc2bw", "", "numkit:cc2bw:unknownNv");
        }
    }, "badNv", "badNv");
    return cc2bwCore(CC, objs, mr);
}

Value bwarea(const Value &BW, keel::Allocator *mr)
{
    return bwareaCore(BW, mr);
}

Value bwperim(const Value &BW, const Value &connVal, keel::Allocator *mr)
{
    const keel::i32 conn = (!connVal.isUnset() && !connVal.isEmpty())
                               ? keel::as<keel::i32>(connVal.toScalar()) : 8;
    return bwperimCore(BW, conn, mr);
}

Value bwareaopen(const Value &BW, const Value &pVal, const Value &connVal, keel::Allocator *mr)
{
    const keel::i32 P = keel::as<keel::i32>(pVal.toScalar());
    const keel::i32 conn = (!connVal.isUnset() && !connVal.isEmpty())
                               ? keel::as<keel::i32>(connVal.toScalar()) : 8;
    return bwareaopenCore(BW, P, conn, mr);
}

void bwboundaries(const Value &BW, const Value &connOrOpt, const Value &/*opt3*/,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 conn = 8;
    if (!connOrOpt.isUnset() && !connOrOpt.isEmpty() && !connOrOpt.isText())
        conn = keel::as<keel::i32>(connOrOpt.toScalar());
    Value L;
    keel::i32 N = 0;
    Value B = bwboundariesCore(BW, conn,
                               (outs.size() >= 2u) ? &L : nullptr,
                               (outs.size() >= 3u) ? &N : nullptr, mr);
    if (!outs.empty()) outs[0] = keel::move(B);
    if (outs.size() >= 2u) outs[1] = keel::move(L);
    if (outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(N), mr);
}

Value regionprops(const Value &BW_or_L, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value intensity;
    keel::ArrayRef<Value> propSlice = opts;
    if (!opts.empty() && !opts[0].isText() && !opts[0].isCell()) {
        intensity = opts[0];
        propSlice = opts.slice(1u);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> props(propSlice.size(), scratch.allocator());
    keel::transform(propSlice, [&](const Value &p) {
        if (!p.isText())
            throw Error("regionprops: property names must be strings",
                        0, 0, "regionprops", "", "numkit:regionprops:type");
        return p.toString();
    }, props.as_mut_ref());
    return regionpropsCore(BW_or_L, props.as_ref(), intensity, mr);
}

void bwdist(const Value &BW, const Value &methodVal, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::String method = keel::String::from("euclidean");
    if (!methodVal.isUnset() && methodVal.isText()) {
        method = methodVal.toString();
        method.to_ascii_lower_in_place();
    }

    stem::image::DistanceMetric metric = stem::image::DistanceMetric::Euclidean;
    if      (method == "euclidean")       metric = stem::image::DistanceMetric::Euclidean;
    else if (method == "cityblock")       metric = stem::image::DistanceMetric::Cityblock;
    else if (method == "chessboard")      metric = stem::image::DistanceMetric::Chessboard;
    else if (method == "quasi-euclidean") metric = stem::image::DistanceMetric::QuasiEuclidean;
    else {
        throw Error("bwdist: method must be 'euclidean', 'cityblock', 'chessboard', or 'quasi-euclidean'",
                    0, 0, "bwdist", "", "numkit:bwdist:badMethod");
    }

    Value D = bwdistCore(BW, metric, outs, mr);
    if (!outs.empty()) outs[0] = keel::move(D);
}

Value bweuler(const Value &BW, const Value &connVal, keel::Allocator *mr)
{
    keel::i32 conn = 8;
    if (!connVal.isUnset() && !connVal.isEmpty())
        conn = argcheck::expectedOneOf(
            argcheck::expectedReal(connVal, 2, "conn", "bweuler"),
            {4, 8}, 2, "conn", "bweuler");
    return bweulerCore(BW, conn, mr);
}

Value bwareafilt(const Value &BW, const Value &rangeOrN, const Value &opt1,
                 const Value &opt2, keel::Allocator *mr)
{
    keel::f64 lo = 0.0, hi = keel::Limits<keel::f64>::infinity();
    keel::usize n_keep = 0u;
    bool keep_largest = true;
    keel::i32 conn = 8;

    if (!rangeOrN.isNumeric())
        throw Error("bwareafilt: range or N must be numeric",
                    0, 0, "bwareafilt", "", "numkit:bwareafilt:range");
    if (rangeOrN.numel() >= 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto rv = rangeOrN.viewDouble(scratch);
        lo = rv[0];
        hi = rv[1];
    } else {
        n_keep = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(rangeOrN, 2, "N", "bwareafilt"), 2, "N", "bwareafilt"));
    }

    auto applyTrailingOpt = [&](const Value &a) {
        if (a.isUnset() || a.isEmpty()) return;
        if (a.isText()) {
            keel::String lo_s = a.toString();
            lo_s.to_ascii_lower_in_place();
            if      (lo_s == "largest")  keep_largest = true;
            else if (lo_s == "smallest") keep_largest = false;
            else throw Error("bwareafilt: keep must be 'largest' or 'smallest'",
                             0, 0, "bwareafilt", "", "numkit:bwareafilt:keep");
        } else if (a.numel() == 1u) {
            conn = argcheck::expectedOneOf(
                argcheck::expectedReal(a, 3, "conn", "bwareafilt"),
                {4, 8}, 3, "conn", "bwareafilt");
        }
    };
    applyTrailingOpt(opt1);
    applyTrailingOpt(opt2);

    return bwareafiltCore(BW, lo, hi, n_keep, keep_largest, conn, mr);
}

void bwselect(const Value &BW, const Value &c, const Value &r, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 6u, "bwselect");
    keel::i32 conn = 8;
    if (!opts.empty() && !opts[0].isEmpty())
        conn = argcheck::expectedOneOf(
            argcheck::expectedReal(opts[0], 4, "conn", "bwselect"),
            {4, 8}, 4, "conn", "bwselect");
    auto [m, idx] = bwselectCore(BW, c, r, conn, mr);
    if (!outs.empty()) outs[0] = keel::move(m);
    if (outs.size() >= 2u) outs[1] = keel::move(idx);
}

Value fchcode(const Value &bound, keel::ArrayRef<Value> /*opts*/, keel::Allocator *mr)
{
    return fchcodeCore(bound, mr);
}

Value roicolor(const Value &A, const Value &lowOrV, const Value &high, keel::Allocator *mr)
{
    if (!high.isUnset())
        return roicolorCore(A, lowOrV, high.toScalar(), /*is_range=*/true, mr);
    return roicolorCore(A, lowOrV, 0.0, /*is_range=*/false, mr);
}

} // namespace numkit::image
