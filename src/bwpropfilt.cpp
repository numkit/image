// toolboxes/image/src/region/bwpropfilt.cpp
//
// Thin Value/argcheck wrapper delegating all 17 bwpropfilt component
// attributes to stem::image::region_component_attrs.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/format.h>
#include <stem/image.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <numkit/image.hpp>
#include "type_gates.hpp"
#include "image_internal.hpp"
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::image {
namespace {

inline keel::String lower_str(keel::StringRef s)
{
    keel::String lo(s);
    lo.to_ascii_lower_in_place();
    return lo;
}

struct CCInfoBPF {
    keel::i32 H = 0, W = 0;
    keel::i32 conn = 8;
    keel::Array<keel::i32> pixel_rows;
    keel::Array<keel::i32> pixel_cols;
    keel::Array<keel::usize> comp_offsets;
};

CCInfoBPF parse_cc(const Value &CC, keel::StringRef fn, keel::Allocator *mr)
{
    CCInfoBPF info;
    info.pixel_rows = keel::Array<keel::i32>(mr);
    info.pixel_cols = keel::Array<keel::i32>(mr);
    info.comp_offsets = keel::Array<keel::usize>(mr);
    if (!CC.isStruct() || CC.numel() != 1)
        throw Error(keel::format("{}: CC must be a 1×1 struct", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notStruct", fn));
    const auto &el = structs::arrayElem(CC, 0);
    auto need = [&](keel::StringRef name) -> const Value & {
        const Value *v = el.get(name);
        if (!v)
            throw Error(keel::format("{}: CC missing '{}'", fn, name),
                        0, 0, fn, "", keel::format("numkit:{}:noField", fn));
        return *v;
    };
    const Value &sz = need("ImageSize");
    if (sz.numel() < 2)
        throw Error(keel::format("{}: CC.ImageSize too short", fn),
                    0, 0, fn, "", keel::format("numkit:{}:sizeDim", fn));
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto szv = coerce::viewDouble(sz, scratch);
    info.H = keel::as<keel::i32>(szv[0]);
    info.W = keel::as<keel::i32>(szv[1]);
    if (const Value *vConn = el.get("Connectivity"))
        info.conn = keel::as<keel::i32>(vConn->toScalar());
    const keel::usize K = keel::as<keel::usize>(need("NumObjects").toScalar());
    const Value &pl = need("PixelIdxList");
    info.comp_offsets.reserve(K + 1);
    info.comp_offsets.push_back(0);
    keel::for_each(cells::items(pl).as_ref().slice(0u, K), [&](const Value &cell) {
        stem::image::cc_append_linear_indices_1based(
            coerce::viewDouble(cell, scratch), info.H,
            info.pixel_rows, info.pixel_cols, info.comp_offsets);
    });
    return info;
}

stem::image::RegionAttr parse_region_attr(keel::StringRef attrib_lower, const Value &marker)
{
    using A = stem::image::RegionAttr;
    if (attrib_lower == "area")            return A::Area;
    if (attrib_lower == "equivdiameter")   return A::EquivDiameter;
    if (attrib_lower == "extent")          return A::Extent;
    if (attrib_lower == "majoraxislength") return A::MajorAxisLength;
    if (attrib_lower == "minoraxislength") return A::MinorAxisLength;
    if (attrib_lower == "eccentricity")    return A::Eccentricity;
    if (attrib_lower == "orientation")     return A::Orientation;
    if (attrib_lower == "perimeter")       return A::Perimeter;
    if (attrib_lower == "perimeterold")    return A::PerimeterOld;
    if (attrib_lower == "circularity")     return A::Circularity;
    if (attrib_lower == "convexarea")      return A::ConvexArea;
    if (attrib_lower == "solidity")        return A::Solidity;
    if (attrib_lower == "eulernumber")     return A::EulerNumber;
    if (attrib_lower == "filledarea")      return A::FilledArea;
    if (attrib_lower == "minintensity") {
        if (marker.isEmpty())
            throw Error("bwpropfilt: MinIntensity needs a marker image",
                        0, 0, "bwpropfilt", "", "numkit:bwpropfilt:needMarker");
        return A::MinIntensity;
    }
    if (attrib_lower == "maxintensity") {
        if (marker.isEmpty())
            throw Error("bwpropfilt: MaxIntensity needs a marker image",
                        0, 0, "bwpropfilt", "", "numkit:bwpropfilt:needMarker");
        return A::MaxIntensity;
    }
    if (attrib_lower == "meanintensity") {
        if (marker.isEmpty())
            throw Error("bwpropfilt: MeanIntensity needs a marker image",
                        0, 0, "bwpropfilt", "", "numkit:bwpropfilt:needMarker");
        return A::MeanIntensity;
    }
    throw Error(keel::format("bwpropfilt: unknown attribute '{}' "
                             "(supported: Area, Circularity, ConvexArea, "
                             "Eccentricity, EquivDiameter, EulerNumber, Extent, "
                             "FilledArea, MajorAxisLength, MaxIntensity, "
                             "MeanIntensity, MinIntensity, MinorAxisLength, "
                             "Orientation, Perimeter, PerimeterOld, Solidity)",
                             attrib_lower),
                0, 0, "bwpropfilt", "", "numkit:bwpropfilt:badAttr");
}

void checkBwpropfiltArgs(const Value &BW, const Value &CC)
{
    if (CC.isEmpty() && !BW.isEmpty())
        internal::requireImageClass(BW, "bwpropfilt", "IN", 1,
                                    internal::ImgClasses::LogicalOnly);
}

} // namespace

Value bwpropfiltCore(const Value &BW, const Value &CC, const Value &marker,
                     keel::StringRef attribute,
                     keel::f64 p_min, keel::f64 p_max,
                     keel::usize keep_n, bool keep_largest,
                     keel::i32 conn, keel::Allocator *mr)
{
    checkBwpropfiltArgs(BW, CC);
    const bool from_cc = !CC.isEmpty();
    const keel::String attrib_lo = lower_str(attribute);

    Value cc_owned;
    const Value *cc_use = nullptr;
    if (from_cc) {
        cc_use = &CC;
    } else {
        if (BW.isEmpty() || BW.numel() == 0) {
            return Value::matrix(BW.dims().rows(), BW.dims().cols(), ValueType::LOGICAL, mr);
        }
        if (conn != 4) conn = 8;
        cc_owned = detail::bwconncomp(BW, conn, mr);
        cc_use = &cc_owned;
    }
    CCInfoBPF info = parse_cc(*cc_use, "bwpropfilt", mr);
    const keel::usize K = info.comp_offsets.size() - 1;
    if (K == 0) {
        if (from_cc) return CC;
        return Value::matrix(keel::as<keel::usize>(info.H),
                             keel::as<keel::usize>(info.W), ValueType::LOGICAL, mr);
    }

    const stem::image::RegionAttr attr = parse_region_attr(attrib_lo, marker);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize hu = keel::as<keel::usize>(info.H);
    const keel::usize wu = keel::as<keel::usize>(info.W);
    const keel::MatRef<keel::f64> marker_ref =
        marker.isEmpty() ? keel::MatRef<keel::f64>{}
                         : keel::MatRef<keel::f64>(coerce::viewDouble(marker, scratch), hu, wu);
    keel::Array<keel::f64> vals(K, 0.0, scratch.allocator());
    keel::discard(stem::image::region_component_attrs(
        info.pixel_rows.as_ref(), info.pixel_cols.as_ref(), info.comp_offsets.as_ref(),
        hu, wu, info.conn, attr, marker_ref, vals.as_mut_ref(), scratch.allocator()));

    keel::Array<keel::u8> keep(K, 0u, scratch.allocator());
    const keel::usize Kkept = stem::image::filter_component_mask(
        vals.as_ref(), p_min, p_max, keep_n, keep_largest,
        keep.as_mut_ref(), scratch.allocator());

    if (from_cc) {
        Value out = structs::createArray(1, 1, mr);
        auto &el = structs::arrayElemMut(out, 0);
        const auto &src = structs::arrayElem(*cc_use, 0);
        if (const Value *v = src.get("Connectivity"))
            el.put(keel::String::from("Connectivity"), *v);
        if (const Value *v = src.get("ImageSize"))
            el.put(keel::String::from("ImageSize"), *v);
        el.put(keel::String::from("NumObjects"), Value::scalar(keel::as<keel::f64>(Kkept), mr));
        Value cell = cells::create(1, Kkept, mr);
        const Value &orig = *src.get("PixelIdxList");
        auto dstCells = cells::itemsMut(cell).as_mut_ref();
        keel::usize k = 0u, w = 0u;
        keel::for_each(cells::items(orig).as_ref().slice(0u, K), [&](const Value &c) {
            if (keep[k++]) dstCells[w++] = c;
        });
        el.put(keel::String::from("PixelIdxList"), keel::move(cell));
        return out;
    }

    Value outBW = Value::matrix(hu, wu, ValueType::LOGICAL, mr);
    stem::image::paint_kept_components(
        info.pixel_rows.as_ref(), info.pixel_cols.as_ref(), info.comp_offsets.as_ref(),
        keep.as_ref(), info.H,
        keel::MutArrayRef<keel::u8>(outBW.logicalSpanMut().data(), hu * wu));
    return outBW;
}

Value bwpropfilt(const Value &in1, const Value &in2, const Value &in3,
                 keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 6u, "bwpropfilt");
    const bool first_is_struct = in1.isStruct();
    const keel::usize tailCount = 2u + opts.size();
    auto tailAt = [&](keel::usize idx) noexcept -> const Value & {
        if (idx == 0u) return in2;
        if (idx == 1u) return in3;
        return opts[idx - 2u];
    };

    keel::usize i = 0u;
    Value marker;
    if (!tailAt(i).isText()) {
        marker = tailAt(i);
        ++i;
    }
    if (i >= tailCount || !tailAt(i).isText())
        throw Error("bwpropfilt: expected attribute string",
                    0, 0, "bwpropfilt", "", "numkit:bwpropfilt:noAttr");
    const keel::String attrib = tailAt(i).toString();
    ++i;
    if (i >= tailCount)
        throw Error("bwpropfilt: requires range or n",
                    0, 0, "bwpropfilt", "", "numkit:bwpropfilt:noRange");
    const Value &p = tailAt(i);
    ++i;

    keel::f64 p_min = 0.0, p_max = 0.0;
    keel::usize keep_n = 0u;
    bool keep_largest = true;
    if (!p.isNumeric())
        throw Error("bwpropfilt: p must be a numeric scalar n or 2-element range",
                    0, 0, "bwpropfilt", "", "numkit:bwpropfilt:pShape");
    if (p.numel() == 1u) {
        keep_n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(p, 2, "n", "bwpropfilt"), 2, "n", "bwpropfilt"));
    } else if (p.numel() == 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto pv = coerce::viewDouble(p, scratch);
        p_min = pv[0];
        p_max = pv[1];
        if (p_min > p_max)
            throw Error("bwpropfilt: range must be nondecreasing",
                        0, 0, "bwpropfilt", "", "numkit:bwpropfilt:rangeOrder");
    } else {
        throw Error("bwpropfilt: p must be scalar n or 2-element range",
                    0, 0, "bwpropfilt", "", "numkit:bwpropfilt:pShape");
    }

    keel::i32 conn = 8;
    if (i < tailCount && tailAt(i).isText()) {
        keel::String dir = tailAt(i).toString();
        dir.to_ascii_lower_in_place();
        if      (dir == "largest")  keep_largest = true;
        else if (dir == "smallest") keep_largest = false;
        else throw Error("bwpropfilt: keep direction must be 'largest' or 'smallest'",
                         0, 0, "bwpropfilt", "", "numkit:bwpropfilt:dirBad");
        ++i;
    }
    if (i < tailCount && !tailAt(i).isText()) {
        conn = argcheck::expectedOneOf(
            argcheck::expectedReal(tailAt(i), keel::i32(i) + 2, "conn", "bwpropfilt"),
            {4, 8}, keel::i32(i) + 2, "conn", "bwpropfilt");
        if (first_is_struct)
            throw Error("bwpropfilt: connectivity not allowed with CC input",
                        0, 0, "bwpropfilt", "", "numkit:bwpropfilt:connWithCC");
        ++i;
    }

    if (first_is_struct)
        return bwpropfiltCore(Value::Empty, in1, marker, attrib.as_ref(),
                              p_min, p_max, keep_n, keep_largest, conn, mr);
    return bwpropfiltCore(in1, Value::Empty, marker, attrib.as_ref(),
                          p_min, p_max, keep_n, keep_largest, conn, mr);
}

} // namespace numkit::image
