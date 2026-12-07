#include "stdafx.hpp"

#include "include.hpp"
#include "intersect.hpp"
#include "custom-instr.hpp"

inline static uint32_t encode_pixel(rtm::vec3 in)
{
	in = rtm::clamp(in, 0.0f, 1.0f);
	uint32_t out = 0u;
	out |= static_cast<uint32_t>(in.r * 255.0f + 0.5f) << 0;
	out |= static_cast<uint32_t>(in.g * 255.0f + 0.5f) << 8;
	out |= static_cast<uint32_t>(in.b * 255.0f + 0.5f) << 16;
	out |= 0xff << 24;
	return out;
}

void raytraceKernel(const TRaXKernelArgs& args)
{
	for (uint index = fchthrd(); index < args.framebuffer_size; index = fchthrd())
	{
		const uint x = index % args.framebuffer_width;
		const uint y = index / args.framebuffer_width;
		const uint fb_index = index;
		IntersectStats stats;

		rtm::Ray ray = args.pregen_rays ? args.rays[fb_index] : args.camera.generate_ray_through_pixel(x, y);
		rtm::Hit hit(ray.t_max, rtm::vec2(0.0f), ~0u);

	#if defined(__riscv) && TRAX_USE_RT_CORE
		_traceray<0x0u>(index, ray, hit);
	#else
		intersect(args.nodes, args.ft_blocks, ray, hit, stats);
	#endif

		if(hit.t < ray.t_max)
		{
			uint32_t mat_id = args.material_indices[hit.id];
			rtm::Material& mat = args.materials[mat_id];
			rtm::uvec3 tci = args.tex_coord_indices[hit.id];
			rtm::vec2 tc = args.tex_coords[tci[0]] * hit.bc[0] + args.tex_coords[tci[1]] * hit.bc[1] + args.tex_coords[tci[2]] * (1.0f - hit.bc[0] - hit.bc[1]);

			rtm::vec4 sampled_albedo;
			if(mat.use_am)
			{
				sampled_albedo = sample2d(&mat.albedo_texture, tc);
			}
			else
			{
				sampled_albedo = rtm::vec4(1.0f, 0.0f, 1.0f, 1.0f);
			}

			if (args.pixel_normals && args.pixel_depth && args.pixel_albedo)
			{
				const rtm::uvec3 vi = args.vertex_indices[hit.id];
				const rtm::vec3 edge1 = args.vertices[vi[1]] - args.vertices[vi[0]];
				const rtm::vec3 edge2 = args.vertices[vi[2]] - args.vertices[vi[0]];
				const rtm::vec3 normal = rtm::cross(edge1, edge2);
				// World-space geometric normal; zero for degenerate triangles.
				args.pixel_normals[fb_index] = rtm::dot(normal, normal) > 0.0f
					? rtm::normalize(normal) : rtm::vec3(0.0f);
				args.pixel_depth[fb_index] = hit.t; // Distance along the ray.
				args.pixel_albedo[fb_index] = rtm::vec3(sampled_albedo.x, sampled_albedo.y, sampled_albedo.z);
			}
			// Trace toward the directional light; skip near-zero hits to avoid self-shadowing.
			const rtm::Ray shadow_ray{ray.o + ray.d * hit.t, T_MIN, args.light_dir, T_MAX};
			rtm::Hit shadow_hit(shadow_ray.t_max, rtm::vec2(0.0f), ~0u);
		#if defined(__riscv) && TRAX_USE_RT_CORE
			_traceray<0x0u>(index, shadow_ray, shadow_hit);
		#else
			intersect(args.nodes, args.ft_blocks, shadow_ray, shadow_hit, stats);
		#endif
			const float lighting = shadow_hit.t < shadow_ray.t_max ? 0.2f : 1.0f;
			args.pixel_noisy[fb_index] = rtm::vec3(sampled_albedo.x, sampled_albedo.y, sampled_albedo.z) * lighting;
		}
		else
		{
			if (args.pixel_normals && args.pixel_depth && args.pixel_albedo)
			{
				args.pixel_normals[fb_index] = rtm::vec3(0.0f);
				args.pixel_depth[fb_index] = FLT_MAX; // Background / no hit.
				args.pixel_albedo[fb_index] = rtm::vec3(0.0f);
			}
			args.pixel_noisy[fb_index] = rtm::vec3(0.0f);
		}
		args.framebuffer[fb_index] = encode_pixel(args.pixel_noisy[fb_index]);
	}
}

void denoiseKernel(const TRaXKernelArgs& args)
{
#ifdef __riscv
	const uint worker = trax_block_id() * args.workers_per_tile + trax_local_thread_id();
	for(uint index = worker; index < args.framebuffer_size; index += args.num_workers)
#else
	for(uint index = fchthrd(); index < args.framebuffer_size; index = fchthrd())
#endif
	{
		const uint x = index % args.framebuffer_width;
		const uint y = index / args.framebuffer_width;

		// Check image bounds
		const bool has_l = x > 0;
		const bool has_r = x + 1 < args.framebuffer_width;
		const bool has_u = y + 1 < args.framebuffer_height;
		const bool has_d = y > 0;

		// Safe neighbor indices
		const uint l_pixel_index = has_l ? index - 1 : index;
		const uint r_pixel_index = has_r ? index + 1 : index;
		const uint u_pixel_index = has_u ? index + args.framebuffer_width : index;
		const uint d_pixel_index = has_d ? index - args.framebuffer_width : index;

		// Depth (FLT_MAX when out of bounds)
		const float c_depth = args.pixel_depth[index];
		const float l_depth = has_l ? args.pixel_depth[l_pixel_index] : FLT_MAX;
		const float r_depth = has_r ? args.pixel_depth[r_pixel_index] : FLT_MAX;
		const float u_depth = has_u ? args.pixel_depth[u_pixel_index] : FLT_MAX;
		const float d_depth = has_d ? args.pixel_depth[d_pixel_index] : FLT_MAX;

		// Noisy color samples; albedo is a separate guide buffer.
		const rtm::vec3 c_color = args.pixel_noisy[index];
		const rtm::vec3 l_color = args.pixel_noisy[l_pixel_index];
		const rtm::vec3 r_color = args.pixel_noisy[r_pixel_index];
		const rtm::vec3 u_color = args.pixel_noisy[u_pixel_index];
		const rtm::vec3 d_color = args.pixel_noisy[d_pixel_index];

		// Normals (zero when out of bounds)
		const rtm::vec3 zero(0.0f, 0.0f, 0.0f);
		const rtm::vec3 c_normal = args.pixel_normals[index];
		const rtm::vec3 l_normal = has_l ? args.pixel_normals[l_pixel_index] : zero;
		const rtm::vec3 r_normal = has_r ? args.pixel_normals[r_pixel_index] : zero;
		const rtm::vec3 u_normal = has_u ? args.pixel_normals[u_pixel_index] : zero;
		const rtm::vec3 d_normal = has_d ? args.pixel_normals[d_pixel_index] : zero;

		constexpr float sigma_depth = 1.0f;
		constexpr float normal_power = 32.0f;
		auto calculate_weight = [&](float depth, const rtm::vec3& normal) -> float
		{
			const float dz = c_depth - depth;
			const float depth_weight = expf(-(dz * dz) / (2.0f * sigma_depth * sigma_depth));
			const float normal_weight = powf(fmaxf(0.0f, rtm::dot(c_normal, normal)), normal_power);
			return depth_weight * normal_weight;
		};

		// Skip invalid depth values
		const float c_weight = 1.0f;
		const float l_weight = (c_depth == FLT_MAX || l_depth == FLT_MAX) ? 0.0f : calculate_weight(l_depth, l_normal);
		const float r_weight = (c_depth == FLT_MAX || r_depth == FLT_MAX) ? 0.0f : calculate_weight(r_depth, r_normal);
		const float u_weight = (c_depth == FLT_MAX || u_depth == FLT_MAX) ? 0.0f : calculate_weight(u_depth, u_normal);
		const float d_weight = (c_depth == FLT_MAX || d_depth == FLT_MAX) ? 0.0f : calculate_weight(d_depth, d_normal);

		const float total_weight = c_weight + l_weight + r_weight + u_weight + d_weight;

		const rtm::vec3 filtered_color = (
				c_color * c_weight +
				l_color * l_weight +
				r_color * r_weight +
				u_color * u_weight +
				d_color * d_weight
		) / total_weight;
		args.framebuffer[index] = encode_pixel(filtered_color);
	}
}

#ifdef __riscv 
int main()
{
	const auto& args = *(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS;
	if(args.cache_benchmark) {
		run_cache_benchmark(args);
		return 0;
	}
	raytraceKernel(args);
	if(args.denoise) {
		trax_grid_barrier(args.grid_counter, args.num_workers / args.workers_per_tile);
		denoiseKernel(args);
	}
	return 0;
}
#else

int main(int argc, char* argv[])
{
	const auto& args = *(const TRaXKernelArgs*)TRAX_KERNEL_ARGS_ADDRESS;
	std::cerr << "You are running host code";
	raytraceKernel(args);
	if(args.denoise) { reset_fchthrd(); denoiseKernel(args); }
	return 0;
}
#endif
