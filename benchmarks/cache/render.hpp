#pragma once
#include <stdint.h>
#include <float.h>
#include <math.h>
#ifdef __CUDACC__
#define CACHE_HD __host__ __device__
#else
#define CACHE_HD
#endif
namespace cachebench
{
template <class V> CACHE_HD uint32_t encode_pixel(V v)
{
    return uint32_t(fminf(1, fmaxf(0, v.x)) * 255 + 0.5f) |
           (uint32_t(fminf(1, fmaxf(0, v.y)) * 255 + 0.5f) << 8) |
           (uint32_t(fminf(1, fmaxf(0, v.z)) * 255 + 0.5f) << 16) | 0xff000000u;
}
// Five-point depth/normal guided filter.
template <class V, class A> CACHE_HD void denoise(const A& args, unsigned index)
{
    const unsigned x = index % args.framebuffer_width;
    const unsigned y = index / args.framebuffer_width;

    // Check image bounds
    const bool has_l = x > 0;
    const bool has_r = x + 1 < args.framebuffer_width;
    const bool has_u = y + 1 < args.framebuffer_height;
    const bool has_d = y > 0;

    // Safe neighbor indices
    const unsigned l_pixel_index = has_l ? index - 1 : index;
    const unsigned r_pixel_index = has_r ? index + 1 : index;
    const unsigned u_pixel_index = has_u ? index + args.framebuffer_width : index;
    const unsigned d_pixel_index = has_d ? index - args.framebuffer_width : index;

    // Depth (FLT_MAX when out of bounds)
    const float c_depth = args.pixel_depth[index];
    const float l_depth = has_l ? args.pixel_depth[l_pixel_index] : FLT_MAX;
    const float r_depth = has_r ? args.pixel_depth[r_pixel_index] : FLT_MAX;
    const float u_depth = has_u ? args.pixel_depth[u_pixel_index] : FLT_MAX;
    const float d_depth = has_d ? args.pixel_depth[d_pixel_index] : FLT_MAX;

    // Noisy color samples; albedo is a separate guide buffer.
    const V c_color = args.pixel_noisy[index];
    const V l_color = args.pixel_noisy[l_pixel_index];
    const V r_color = args.pixel_noisy[r_pixel_index];
    const V u_color = args.pixel_noisy[u_pixel_index];
    const V d_color = args.pixel_noisy[d_pixel_index];

    // Normals (zero when out of bounds)
    const V zero(0.0f, 0.0f, 0.0f);
    const V c_normal = args.pixel_normals[index];
    const V l_normal = has_l ? args.pixel_normals[l_pixel_index] : zero;
    const V r_normal = has_r ? args.pixel_normals[r_pixel_index] : zero;
    const V u_normal = has_u ? args.pixel_normals[u_pixel_index] : zero;
    const V d_normal = has_d ? args.pixel_normals[d_pixel_index] : zero;

    constexpr float sigma_depth = 1.0f;
    constexpr float normal_power = 32.0f;
    auto calculate_weight = [&](float depth, const V& normal) -> float
    {
        const float dz = c_depth - depth;
        const float depth_weight = expf(-(dz * dz) / (2.0f * sigma_depth * sigma_depth));
        const float normal_weight = powf(
            fmaxf(0.0f, (c_normal.x * normal.x + c_normal.y * normal.y + c_normal.z * normal.z)),
            normal_power);
        return depth_weight * normal_weight;
    };

    // Skip invalid depth values
    const float c_weight = 1.0f;
    const float l_weight =
        (c_depth == FLT_MAX || l_depth == FLT_MAX) ? 0.0f : calculate_weight(l_depth, l_normal);
    const float r_weight =
        (c_depth == FLT_MAX || r_depth == FLT_MAX) ? 0.0f : calculate_weight(r_depth, r_normal);
    const float u_weight =
        (c_depth == FLT_MAX || u_depth == FLT_MAX) ? 0.0f : calculate_weight(u_depth, u_normal);
    const float d_weight =
        (c_depth == FLT_MAX || d_depth == FLT_MAX) ? 0.0f : calculate_weight(d_depth, d_normal);

    const float total_weight = c_weight + l_weight + r_weight + u_weight + d_weight;

    const V filtered_color = (c_color * c_weight + l_color * l_weight + r_color * r_weight +
                              u_color * u_weight + d_color * d_weight) /
                             total_weight;
    args.framebuffer[index] = encode_pixel(filtered_color);
}

struct Vec
{
    float x, y, z;
    CACHE_HD Vec(float a = 0, float b = 0, float c = 0) : x(a), y(b), z(c) {}
    CACHE_HD Vec operator+(Vec b) const
    {
        return Vec(x + b.x, y + b.y, z + b.z);
    }
    CACHE_HD Vec operator*(float b) const
    {
        return Vec(x * b, y * b, z * b);
    }
    CACHE_HD Vec operator/(float b) const
    {
        return Vec(x / b, y / b, z / b);
    }
};
static_assert(sizeof(Vec) == 12 && alignof(Vec) == 4, "packed float3");

struct Args
{
    Vec* pixel_normals;
    float* pixel_depth;
    Vec* pixel_albedo;
    Vec* pixel_noisy;
    unsigned framebuffer_width, framebuffer_height, framebuffer_size;
    uint32_t* framebuffer;
};

template <class V, class A> CACHE_HD void render(const A& args, unsigned index)
{
    const int x = int(index % args.framebuffer_width);
    const int y = int(index / args.framebuffer_width);
    const int width = int(args.framebuffer_width);
    const int height = int(args.framebuffer_height);
    int dx = 8 * x - 3 * width;
    int dy = 8 * y - 4 * height;
    const bool first = dx * dx + dy * dy < width * width;
    dx = 8 * x - 5 * width;
    dy = 8 * y - 5 * height;
    const bool second = dx * dx + dy * dy < width * width / 2;

    const V normal = first ? V(0, 0, 1) : second ? V(0, 0.6f, 0.8f) : V(0, 1, 0);
    const V albedo = first    ? V(0.75f, 0.25f, 0.125f)
                     : second ? V(0.125f, 0.5f, 0.75f)
                              : V(0.375f, 0.5f, 0.25f);
    const float depth = first ? 2.0f : second ? 3.0f : 5.0f + float(y) * 0.001f;
    const uint32_t noise = index * 1664525u + 1013904223u;
    const V color = albedo * (0.75f + float((noise >> 24) & 31) * 0.0078125f);

    args.pixel_normals[index] = normal;
    args.pixel_depth[index] = depth;
    args.pixel_albedo[index] = albedo;
    args.pixel_noisy[index] = color;
    args.framebuffer[index] = encode_pixel(color);
}

}