// tests/cpp_api_test.cpp — Direct C++20 public API tests for flat <numkit/image.hpp>.

#include <gtest/gtest.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/image.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/sys/lite_context.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/object.hpp>

using namespace numkit;

namespace {

Value makeRamp16(keel::Allocator *mr = nullptr)
{
    Value I = Value::matrix(16u, 16u, ValueType::UINT8, mr);
    keel::u8 *d = I.dataMut<keel::u8>();
    for (keel::usize c = 0u; c < 16u; ++c)
        for (keel::usize r = 0u; r < 16u; ++r)
            d[r + c * 16u] = static_cast<keel::u8>(r + c * 16u);
    return I;
}

} // namespace

TEST(ImageCppApiTest, AdapthisteqDefaultsAndClipLimit)
{
    Value I = makeRamp16();
    Value J = image::adapthisteq(I);
    EXPECT_EQ(J.type(), ValueType::UINT8);
    EXPECT_EQ(J.dims().rows(), 16u);
    EXPECT_EQ(J.dims().cols(), 16u);

    const keel::f64 tilesBuf[2] = {4.0, 4.0};
    const Value opts[4] = {
        Value::fromString("NumTiles"),
        fromBuffer(Dims{1u, 2u}, keel::ArrayRef<keel::f64>(tilesBuf, 2u), ValueType::DOUBLE),
        Value::fromString("ClipLimit"),
        Value::scalar(0.03),
    };
    Value J2 = image::adapthisteq(I, keel::ArrayRef<Value>(opts, 4u));
    EXPECT_EQ(J2.dims().rows(), 16u);
    EXPECT_EQ(J2.dims().cols(), 16u);

    Value I32 = Value::matrix(32u, 32u, ValueType::UINT8);
    keel::u8 *d = I32.dataMut<keel::u8>();
    for (keel::usize c = 0u; c < 32u; ++c) {
        for (keel::usize r = 0u; r < 32u; ++r) {
            const keel::f64 x = static_cast<keel::f64>(r + c) / 62.0;
            d[r + c * 32u] = static_cast<keel::u8>(x * x * 255.0);
        }
    }
    const Value oLow[2]  = {Value::fromString("ClipLimit"), Value::scalar(0.001)};
    const Value oHigh[2] = {Value::fromString("ClipLimit"), Value::scalar(0.05)};
    Value c1 = image::adapthisteq(I32, keel::ArrayRef<Value>(oLow, 2u));
    Value c2 = image::adapthisteq(I32, keel::ArrayRef<Value>(oHigh, 2u));
    bool differs = false;
    for (keel::usize i = 0u; i < 32u * 32u; ++i) {
        if (c1.data<keel::u8>()[i] != c2.data<keel::u8>()[i]) {
            differs = true;
            break;
        }
    }
    EXPECT_TRUE(differs);
}

TEST(ImageCppApiTest, ArithmeticAndTypeConversion)
{
    auto *mr = keel::default_allocator();
    const keel::f64 aData[] = {1.0, 2.0, 3.0, 4.0};
    Value a = fromBuffer(Dims{2u, 2u}, keel::ArrayRef<keel::f64>(aData, 4u), ValueType::DOUBLE, mr);
    Value sum = image::imadd(a, Value::scalar(10.0, mr), Value(), mr);
    EXPECT_NEAR(sum.data<keel::f64>()[0], 11.0, 1e-12);
    EXPECT_NEAR(sum.data<keel::f64>()[3], 14.0, 1e-12);

    Value diff = image::imabsdiff(sum, a, mr);
    EXPECT_NEAR(diff.data<keel::f64>()[0], 10.0, 1e-12);

    Value u8 = image::im2uint8(Value::scalar(1.0, mr), Value(), mr);
    EXPECT_EQ(u8.type(), ValueType::UINT8);
    EXPECT_EQ(u8.data<keel::u8>()[0], keel::u8{255});

    Value dbl = image::im2double(u8, Value(), mr);
    EXPECT_EQ(dbl.type(), ValueType::DOUBLE);
    EXPECT_NEAR(dbl.toScalar(), 1.0, 1e-12);
}

TEST(ImageCppApiTest, ColorContrastAndMultiOutput)
{
    auto *mr = keel::default_allocator();
    Value rgb = Value::matrix3d(2u, 2u, 3u, ValueType::DOUBLE, mr);
    keel::f64 *rp = rgb.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < 4u; ++i) {
        rp[i]       = 1.0;
        rp[4u + i]  = 0.0;
        rp[8u + i]  = 0.0;
    }
    Value gray = image::rgb2gray(rgb, {}, mr);
    EXPECT_EQ(gray.dims().rows(), 2u);
    EXPECT_EQ(gray.dims().cols(), 2u);
    EXPECT_NEAR(gray.data<keel::f64>()[0], 0.2989, 1e-3);

    Value I = makeRamp16(mr);
    auto [counts, bins] = image::imhist<2>(I, Value::scalar(16.0, mr), mr);
    EXPECT_EQ(counts.numel(), 16u);
    EXPECT_EQ(bins.numel(), 16u);

    auto [ind, map] = image::gray2ind<2>(Value::scalar(0.5, mr), Value::scalar(4.0, mr), mr);
    EXPECT_EQ(ind.type(), ValueType::UINT8);
    EXPECT_EQ(map.dims().rows(), 4u);
    EXPECT_EQ(map.dims().cols(), 3u);
}

TEST(ImageCppApiTest, FilteringAndNoiseWithExplicitRng)
{
    auto *mr = keel::default_allocator();
    Value h = image::fspecial(Value::fromString("average", mr), Value::scalar(3.0, mr), Value(), mr);
    EXPECT_EQ(h.dims().rows(), 3u);
    EXPECT_EQ(h.dims().cols(), 3u);
    EXPECT_NEAR(h.data<keel::f64>()[0], 1.0 / 9.0, 1e-12);

    const keel::f64 imgData[] = {
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    };
    Value img = fromBuffer(Dims{4u, 4u}, keel::ArrayRef<keel::f64>(imgData, 16u), ValueType::DOUBLE, mr);
    const Value fOpts[1] = {Value::fromString("replicate", mr)};
    Value filt = image::imfilter(img, h, keel::ArrayRef<Value>(fOpts, 1u), mr);
    EXPECT_NEAR(filt.data<keel::f64>()[5], 1.0, 1e-12);

    const Value fzOpts[1] = {Value::scalar(8.0, mr)};
    auto [H, fx, fy] = image::freqz2<3>(h, keel::ArrayRef<Value>(fzOpts, 1u), mr);
    EXPECT_EQ(H.dims().rows(), 8u);
    EXPECT_EQ(H.dims().cols(), 8u);
    EXPECT_EQ(fx.numel(), 8u);
    EXPECT_EQ(fy.numel(), 8u);

    auto [wn, noiseEst] = image::wiener2<2>(img, {}, mr);
    EXPECT_EQ(wn.dims().rows(), 4u);
    EXPECT_GT(noiseEst.toScalar(), 0.1);
    EXPECT_NEAR(wn.data<keel::f64>()[5], 1.0, 1e-12);

    sys::RngContext rng1;
    sys::RngContext rng2;
    rng1.seed(12345ULL);
    rng2.seed(12345ULL);
    Value halfImg = Value::matrix(4u, 4u, ValueType::DOUBLE, mr);
    for (keel::usize i = 0u; i < 16u; ++i)
        halfImg.dataMut<keel::f64>()[i] = 0.5;
    Value n1 = image::imnoise(halfImg, Value::fromString("gaussian", mr),
                              Value::scalar(0.0, mr), Value::scalar(0.01, mr), &rng1, mr);
    Value n2 = image::imnoise(halfImg, Value::fromString("gaussian", mr),
                              Value::scalar(0.0, mr), Value::scalar(0.01, mr), &rng2, mr);
    for (keel::usize i = 0u; i < 16u; ++i)
        EXPECT_DOUBLE_EQ(n1.data<keel::f64>()[i], n2.data<keel::f64>()[i]);
}

TEST(ImageCppApiTest, MorphologyRegionSegmentationAndPluginInstall)
{
    auto *mr = keel::default_allocator();
    Value se = image::strel(Value::fromString("square", mr), Value::scalar(3.0, mr), Value(), Value(), mr);
    EXPECT_TRUE(se.isObject());
    EXPECT_EQ(objects::classNameRef(se), "strel");

    Value bw = Value::matrix(5u, 5u, ValueType::LOGICAL, mr);
    bw.logicalSpanMut().data()[2 + 2u * 5u] = 1u;
    Value dil = image::imdilate(bw, se, Value(), Value(), Value(), mr);
    Value ero = image::imerode(dil, se, Value(), Value(), Value(), mr);
    EXPECT_EQ(ero.logicalSpan().data()[2 + 2u * 5u], keel::u8{1});

    auto [lbl, nObj] = image::bwlabel<2>(bw, Value::scalar(8.0, mr), mr);
    EXPECT_DOUBLE_EQ(nObj.toScalar(), 1.0);
    EXPECT_NEAR(lbl.data<keel::f64>()[2 + 2u * 5u], 1.0, 1e-12);

    auto [gx, gy] = image::imgradient<2>(image::im2double(bw, Value(), mr), Value(), mr);
    EXPECT_EQ(gx.dims().rows(), 5u);
    EXPECT_EQ(gy.dims().cols(), 5u);

    EXPECT_DOUBLE_EQ(image::dice(bw, bw, {}, mr).toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(image::jaccard(bw, bw, {}, mr).toScalar(), 1.0);

    const keel::f64 xv[] = {1.0, 4.0, 4.0, 1.0};
    const keel::f64 yv[] = {1.0, 1.0, 4.0, 4.0};
    Value x = fromBuffer(Dims{1u, 4u}, keel::ArrayRef<keel::f64>(xv, 4u), ValueType::DOUBLE, mr);
    Value y = fromBuffer(Dims{1u, 4u}, keel::ArrayRef<keel::f64>(yv, 4u), ValueType::DOUBLE, mr);
    Value pm = image::poly2mask(x, y, Value::scalar(5.0, mr), Value::scalar(5.0, mr), mr);
    EXPECT_EQ(pm.type(), ValueType::LOGICAL);

    const Value roiArgs[2] = {x, y};
    auto [roiBw, xiOut, yiOut] = image::roipoly<3>(pm, keel::ArrayRef<Value>(roiArgs, 2u), mr);
    EXPECT_EQ(roiBw.dims().rows(), 5u);
    EXPECT_EQ(xiOut.numel(), 5u);
    EXPECT_EQ(yiOut.numel(), 5u);

    Value ws = image::watershed(image::im2double(bw, Value(), mr), Value::scalar(8.0, mr), mr);
    EXPECT_EQ(ws.dims().rows(), 5u);

    sys::LitePluginContext ctx;
    image::install(ctx);
    EXPECT_TRUE(ctx.hasFunction("image", "imfilter"));
    EXPECT_TRUE(ctx.hasFunction("image", "watershed"));

    EXPECT_THROW(
        {
            try {
                (void)image::imregionalmax(bw, Value::scalar(5.0, mr), mr);
            } catch (const Error &e) {
                EXPECT_EQ(e.identifier(), "numkit:imregionalmax:connNotChoice");
                throw;
            }
        },
        Error);
}
