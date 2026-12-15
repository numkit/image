// toolboxes/image/tests/bmp_tga_pnm_test.cpp
//
// Tests for in-tree BMP, TGA, and PNM (PPM/PGM/PBM) codecs.

#include <keel/core.h>
#include <gtest/gtest.h>
#include "bmp_codec.hpp"
#include "tga_codec.hpp"
#include "pnm_codec.hpp"
#include <numkit/value/value.hpp>

#include <random>
#include <vector>

using namespace numkit;
using namespace numkit::image;

TEST(BmpCodecTest, Gray8RoundTrip) {
    const keel::usize H = 17, W = 23;
    Value orig = Value::matrix(H, W, ValueType::UINT8);
    for (keel::usize y = 0; y < H; ++y) {
        for (keel::usize x = 0; x < W; ++x) {
            orig.dataMut<keel::u8>()[x * H + y] = static_cast<keel::u8>((x * 11 + y * 7) % 256);
        }
    }

    keel::String bytes = writeBmpToBytes(orig);
    EXPECT_GT(bytes.size(), 14u + 40u + 1024u);

    keel::u32 w32 = 0, h32 = 0;
    keel::u16 bits = 0, channels = 0;
    EXPECT_TRUE(peekBmp(reinterpret_cast<const keel::u8*>(bytes.data()), bytes.size(), w32, h32, bits, channels));
    EXPECT_EQ(w32, W);
    EXPECT_EQ(h32, H);

    Value readBack = readBmp(reinterpret_cast<const keel::u8*>(bytes.data()), bytes.size());
    EXPECT_EQ(readBack.dims().rows(), H);
    EXPECT_EQ(readBack.dims().cols(), W);
    EXPECT_EQ(readBack.type(), ValueType::UINT8);

    for (keel::usize i = 0; i < H * W; ++i) {
        EXPECT_EQ(readBack.data<keel::u8>()[i], orig.data<keel::u8>()[i]);
    }
}

TEST(BmpCodecTest, Rgb8AndRgba8RoundTrip) {
    const keel::usize H = 15, W = 19;
    // 3-channel RGB
    Value rgb = Value::matrix3d(H, W, 3, ValueType::UINT8);
    for (keel::usize i = 0; i < H * W * 3; ++i) {
        rgb.dataMut<keel::u8>()[i] = static_cast<keel::u8>((i * 17) % 256);
    }
    keel::String rgbBytes = writeBmpToBytes(rgb);
    Value rgbBack = readBmp(reinterpret_cast<const keel::u8*>(rgbBytes.data()), rgbBytes.size());
    EXPECT_EQ(rgbBack.dims().pages(), 3u);
    for (keel::usize i = 0; i < H * W * 3; ++i) {
        EXPECT_EQ(rgbBack.data<keel::u8>()[i], rgb.data<keel::u8>()[i]);
    }

    // 4-channel RGBA
    Value rgba = Value::matrix3d(H, W, 4, ValueType::UINT8);
    for (keel::usize i = 0; i < H * W * 4; ++i) {
        rgba.dataMut<keel::u8>()[i] = static_cast<keel::u8>((i * 23) % 256);
    }
    keel::String rgbaBytes = writeBmpToBytes(rgba);
    Value rgbaBack = readBmp(reinterpret_cast<const keel::u8*>(rgbaBytes.data()), rgbaBytes.size());
    EXPECT_EQ(rgbaBack.dims().pages(), 4u);
    for (keel::usize i = 0; i < H * W * 4; ++i) {
        EXPECT_EQ(rgbaBack.data<keel::u8>()[i], rgba.data<keel::u8>()[i]);
    }
}

TEST(TgaCodecTest, GrayAndRgbRoundTrip) {
    const keel::usize H = 20, W = 30;
    // Grayscale
    Value gray = Value::matrix(H, W, ValueType::UINT8);
    for (keel::usize i = 0; i < H * W; ++i) gray.dataMut<keel::u8>()[i] = static_cast<keel::u8>(i % 256);

    keel::String grayBytes = writeTgaToBytes(gray);
    Value grayBack = readTga(reinterpret_cast<const keel::u8*>(grayBytes.data()), grayBytes.size());
    EXPECT_EQ(grayBack.dims().rows(), H);
    EXPECT_EQ(grayBack.dims().cols(), W);
    for (keel::usize i = 0; i < H * W; ++i) {
        EXPECT_EQ(grayBack.data<keel::u8>()[i], gray.data<keel::u8>()[i]);
    }

    // RGB
    Value rgb = Value::matrix3d(H, W, 3, ValueType::UINT8);
    for (keel::usize i = 0; i < H * W * 3; ++i) rgb.dataMut<keel::u8>()[i] = static_cast<keel::u8>((i * 13) % 256);

    keel::String rgbBytes = writeTgaToBytes(rgb);
    Value rgbBack = readTga(reinterpret_cast<const keel::u8*>(rgbBytes.data()), rgbBytes.size());
    EXPECT_EQ(rgbBack.dims().pages(), 3u);
    for (keel::usize i = 0; i < H * W * 3; ++i) {
        EXPECT_EQ(rgbBack.data<keel::u8>()[i], rgb.data<keel::u8>()[i]);
    }
}

TEST(PnmCodecTest, BinaryPgmPpm8BitAnd16BitRoundTrip) {
    const keel::usize H = 16, W = 24;

    // 8-bit PGM (P5)
    Value pgm8 = Value::matrix(H, W, ValueType::UINT8);
    for (keel::usize i = 0; i < H * W; ++i) pgm8.dataMut<keel::u8>()[i] = static_cast<keel::u8>((i * 7) % 256);

    keel::String pgm8Bytes = writePnmToBytes(pgm8);
    EXPECT_TRUE(pgm8Bytes.as_ref().substr(0, 3) == "P5\n");
    Value pgm8Back = readPnm(reinterpret_cast<const keel::u8*>(pgm8Bytes.data()), pgm8Bytes.size());
    EXPECT_EQ(pgm8Back.type(), ValueType::UINT8);
    for (keel::usize i = 0; i < H * W; ++i) {
        EXPECT_EQ(pgm8Back.data<keel::u8>()[i], pgm8.data<keel::u8>()[i]);
    }

    // 16-bit PGM (P5)
    Value pgm16 = Value::matrix(H, W, ValueType::UINT16);
    for (keel::usize i = 0; i < H * W; ++i) pgm16.dataMut<keel::u16>()[i] = static_cast<keel::u16>(i * 100);

    keel::String pgm16Bytes = writePnmToBytes(pgm16);
    Value pgm16Back = readPnm(reinterpret_cast<const keel::u8*>(pgm16Bytes.data()), pgm16Bytes.size());
    EXPECT_EQ(pgm16Back.type(), ValueType::UINT16);
    for (keel::usize i = 0; i < H * W; ++i) {
        EXPECT_EQ(pgm16Back.data<keel::u16>()[i], pgm16.data<keel::u16>()[i]);
    }

    // 8-bit PPM (P6)
    Value ppm8 = Value::matrix3d(H, W, 3, ValueType::UINT8);
    for (keel::usize i = 0; i < H * W * 3; ++i) ppm8.dataMut<keel::u8>()[i] = static_cast<keel::u8>((i * 19) % 256);

    keel::String ppm8Bytes = writePnmToBytes(ppm8);
    EXPECT_TRUE(ppm8Bytes.as_ref().substr(0, 3) == "P6\n");
    Value ppm8Back = readPnm(reinterpret_cast<const keel::u8*>(ppm8Bytes.data()), ppm8Bytes.size());
    EXPECT_EQ(ppm8Back.dims().pages(), 3u);
    for (keel::usize i = 0; i < H * W * 3; ++i) {
        EXPECT_EQ(ppm8Back.data<keel::u8>()[i], ppm8.data<keel::u8>()[i]);
    }
}
