// toolboxes/image/tests/image_e2e_io_test.cpp
//
// End-to-end interpreter integration tests for imread, imwrite, and imfinfo
// across PNG, JPEG, BMP, TGA, PNM, and TIFF.

#include <gtest/gtest.h>
#include <numkit/bundle/standard_engine.hpp>
#include <numkit/sys/vfs.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/struct_ops.hpp>

#include <keel/fs.h>
#include <random>

using namespace numkit;

class ImageE2EIoTest : public ::testing::Test {
public:
    StandardEngine engine;

    void SetUp() override {
            }

    void TearDown() override {
        for (const auto *f : {"test_gray.png", "test_rgb.png", "photo.jpg", "matrix.bmp", "image.tga", "image.pgm"}) {
            (void)keel::fs_remove(f);
        }
    }

    Value eval(const std::string &code) {
        return engine.eval(code);
    }
};

TEST_F(ImageE2EIoTest, PngGrayscaleAndRgbWorkflow) {
    eval(R"(
        gray = uint8([10 20 30; 40 50 60]);
        imwrite(gray, 'test_gray.png');
        read_gray = imread('test_gray.png');
        info_gray = imfinfo('test_gray.png');
    )");

    Value readGray = eval("read_gray;");
    EXPECT_EQ(readGray.dims().rows(), 2u);
    EXPECT_EQ(readGray.dims().cols(), 3u);
    EXPECT_EQ(readGray.type(), ValueType::UINT8);

    Value infoGray = eval("info_gray;");
    EXPECT_EQ(structs::field(infoGray, "Format").toString(), "png");
    EXPECT_EQ(structs::field(infoGray, "Width").toScalar(), 3.0);
    EXPECT_EQ(structs::field(infoGray, "Height").toScalar(), 2.0);
    EXPECT_EQ(structs::field(infoGray, "NumberOfChannels").toScalar(), 1.0);
    EXPECT_EQ(structs::field(infoGray, "NumberOfSamples").toScalar(), 1.0);
    EXPECT_EQ(structs::field(infoGray, "ColorType").toString(), "grayscale");

    // RGB 3D
    eval(R"(
        rgb = uint8(cat(3, [255 0; 0 255], [0 255; 0 0], [0 0; 255 0]));
        imwrite(rgb, 'test_rgb.png');
        read_rgb = imread('test_rgb.png');
        info_rgb = imfinfo('test_rgb.png');
    )");

    Value readRgb = eval("read_rgb;");
    EXPECT_EQ(readRgb.dims().rows(), 2u);
    EXPECT_EQ(readRgb.dims().cols(), 2u);
    EXPECT_EQ(readRgb.dims().pages(), 3u);

    Value infoRgb = eval("info_rgb;");
    EXPECT_EQ(structs::field(infoRgb, "NumberOfChannels").toScalar(), 3.0);
    EXPECT_EQ(structs::field(infoRgb, "NumberOfSamples").toScalar(), 3.0);
    EXPECT_EQ(structs::field(infoRgb, "ColorType").toString(), "truecolor");
}

TEST_F(ImageE2EIoTest, JpegWorkflow) {
    eval(R"(
        rgb = uint8(cat(3, [100 120; 140 160], [50 70; 90 110], [20 40; 60 80]));
        imwrite(rgb, 'photo.jpg');
        read_jpg = imread('photo.jpg');
        info_jpg = imfinfo('photo.jpg');
    )");

    Value readJpg = eval("read_jpg;");
    EXPECT_EQ(readJpg.dims().rows(), 2u);
    EXPECT_EQ(readJpg.dims().cols(), 2u);
    EXPECT_EQ(readJpg.dims().pages(), 3u);

    Value infoJpg = eval("info_jpg;");
    EXPECT_EQ(structs::field(infoJpg, "Format").toString(), "jpg");
    EXPECT_EQ(structs::field(infoJpg, "Width").toScalar(), 2.0);
    EXPECT_EQ(structs::field(infoJpg, "Height").toScalar(), 2.0);
}

TEST_F(ImageE2EIoTest, BmpWorkflow) {
    eval(R"(
        A = uint8([1 2 3 4 5; 6 7 8 9 10; 11 12 13 14 15]);
        imwrite(A, 'matrix.bmp');
        read_bmp = imread('matrix.bmp');
        info_bmp = imfinfo('matrix.bmp');
    )");

    Value readBmp = eval("read_bmp;");
    EXPECT_EQ(readBmp.dims().rows(), 3u);
    EXPECT_EQ(readBmp.dims().cols(), 5u);

    Value infoBmp = eval("info_bmp;");
    EXPECT_EQ(structs::field(infoBmp, "Format").toString(), "bmp");
    EXPECT_EQ(structs::field(infoBmp, "Width").toScalar(), 5.0);
    EXPECT_EQ(structs::field(infoBmp, "Height").toScalar(), 3.0);
}

TEST_F(ImageE2EIoTest, TgaWorkflow) {
    eval(R"(
        A = uint8([10 20; 30 40; 50 60]);
        imwrite(A, 'image.tga');
        read_tga = imread('image.tga');
        info_tga = imfinfo('image.tga');
    )");

    Value readTga = eval("read_tga;");
    EXPECT_EQ(readTga.dims().rows(), 3u);
    EXPECT_EQ(readTga.dims().cols(), 2u);

    Value infoTga = eval("info_tga;");
    EXPECT_EQ(structs::field(infoTga, "Format").toString(), "tga");
    EXPECT_EQ(structs::field(infoTga, "Width").toScalar(), 2.0);
    EXPECT_EQ(structs::field(infoTga, "Height").toScalar(), 3.0);
}

TEST_F(ImageE2EIoTest, PnmPpmPgmWorkflow) {
    eval(R"(
        pgm = uint8([100 200; 50 150]);
        imwrite(pgm, 'image.pgm');
        read_pgm = imread('image.pgm');
        info_pgm = imfinfo('image.pgm');
    )");

    Value readPgm = eval("read_pgm;");
    EXPECT_EQ(readPgm.dims().rows(), 2u);
    EXPECT_EQ(readPgm.dims().cols(), 2u);

    Value infoPgm = eval("info_pgm;");
    EXPECT_EQ(structs::field(infoPgm, "Format").toString(), "pnm");
    EXPECT_EQ(structs::field(infoPgm, "Width").toScalar(), 2.0);
    EXPECT_EQ(structs::field(infoPgm, "Height").toScalar(), 2.0);
}

TEST_F(ImageE2EIoTest, WebpRgbAndAlphaWorkflow) {
    eval(R"(
        R = uint8([10 20 30; 40 50 60]);
        G = uint8([70 80 90; 100 110 120]);
        B = uint8([130 140 150; 160 170 180]);
        RGB = cat(3, R, G, B);
        imwrite(RGB, 'image.webp');
        read_rgb = imread('image.webp');
        info_rgb = imfinfo('image.webp');

        A_ch = uint8([255 128 0; 64 192 255]);
        imwrite(RGB, 'alpha.webp', 'Alpha', A_ch);
        [read_a_rgb, read_a_map, read_a_alpha] = imread('alpha.webp');
        info_alpha = imfinfo('alpha.webp');
    )");

    Value readRgb = eval("read_rgb;");
    ASSERT_EQ(readRgb.dims().rows(), 2u);
    ASSERT_EQ(readRgb.dims().cols(), 3u);
    ASSERT_EQ(readRgb.dims().pages(), 3u);
    EXPECT_EQ(eval("isequal(read_rgb, RGB);").toScalar(), 1.0);

    Value infoRgb = eval("info_rgb;");
    EXPECT_EQ(structs::field(infoRgb, "Format").toString(), "webp");
    EXPECT_EQ(structs::field(infoRgb, "Width").toScalar(), 3.0);
    EXPECT_EQ(structs::field(infoRgb, "Height").toScalar(), 2.0);
    EXPECT_EQ(structs::field(infoRgb, "NumberOfChannels").toScalar(), 3.0);

    EXPECT_EQ(eval("isequal(read_a_rgb, RGB);").toScalar(), 1.0);
    EXPECT_EQ(eval("isempty(read_a_map);").toScalar(), 1.0);
    EXPECT_EQ(eval("isequal(read_a_alpha, A_ch);").toScalar(), 1.0);

    Value infoAlpha = eval("info_alpha;");
    EXPECT_EQ(structs::field(infoAlpha, "Format").toString(), "webp");
    EXPECT_EQ(structs::field(infoAlpha, "NumberOfChannels").toScalar(), 4.0);
}
