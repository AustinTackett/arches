#pragma once
#include "render.hpp"
#include <vector>
#include <cmath>
#include "util/stb_image_write.h"
#include <stdexcept>

namespace cachebench
{

struct HostBuffers
{
    std::vector<Vec> normals, albedo, noisy;
    std::vector<float> depth;
    std::vector<uint32_t> pixels;
    Args args;

    HostBuffers(unsigned width, unsigned height)
        : normals(width * height), albedo(width * height), noisy(width * height),
          depth(width * height), pixels(width * height),
          args{normals.data(), depth.data(), albedo.data(),  noisy.data(),
               width,          height,       width * height, pixels.data()}
    {
    }

    void reference(bool filter)
    {
        for(unsigned i = 0; i < args.framebuffer_size; ++i)
            render<Vec>(args, i);
        if(filter)
            for(unsigned i = 0; i < args.framebuffer_size; ++i)
                denoise<Vec>(args, i);
    }
};

inline bool close(float a, float b)
{
    return std::isfinite(a) && std::abs(a - b) <= 0.00001f;
}

inline bool close(Vec a, Vec b)
{
    return close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z);
}

inline unsigned compare(const Args& actual, const Args& expected, bool intermediates)
{
    unsigned mismatches = 0;
    for(unsigned i = 0; i < actual.framebuffer_size; ++i)
    {
        bool bad = false;
        for(unsigned channel = 0; channel < 4; ++channel)
        {
            const int shift = 8 * channel;
            const int a = (actual.framebuffer[i] >> shift) & 255;
            const int b = (expected.framebuffer[i] >> shift) & 255;
            bad |= std::abs(a - b) > 1;
        }
        if(intermediates)
        {
            bad |= !close(actual.pixel_normals[i], expected.pixel_normals[i]);
            bad |= !close(actual.pixel_depth[i], expected.pixel_depth[i]);
            bad |= !close(actual.pixel_albedo[i], expected.pixel_albedo[i]);
            bad |= !close(actual.pixel_noisy[i], expected.pixel_noisy[i]);
        }
        mismatches += bad;
    }
    return mismatches;
}

inline void write_png(const char* path, const Args& args)
{
    std::vector<uint8_t> rgb(size_t(args.framebuffer_size) * 3);
    for(unsigned i = 0; i < args.framebuffer_size; ++i)
    {
        for(unsigned channel = 0; channel < 3; ++channel)
        {
            rgb[size_t(i) * 3 + channel] = uint8_t((args.framebuffer[i] >> (8 * channel)) & 255);
        }
    }

    if(!stbi_write_png(path, int(args.framebuffer_width), int(args.framebuffer_height), 3,
                       rgb.data(), int(args.framebuffer_width * 3)))
    {
        throw std::runtime_error("PNG image write failed");
    }
}
} 
