#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include "reference.hpp"

void check(cudaError_t result)
{
    if(result != cudaSuccess)
    {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

__global__ void cache_benchmark(cachebench::Args args, bool denoise)
{
    const unsigned start = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = blockDim.x * gridDim.x;
    for(unsigned index = start; index < args.framebuffer_size; index += stride)
        cachebench::render<cachebench::Vec>(args, index);

    if(denoise)
    {
        cooperative_groups::this_grid().sync();
        for(unsigned index = start; index < args.framebuffer_size; index += stride)
            cachebench::denoise<cachebench::Vec>(args, index);
    }
}

template <class T> T* allocate_pixels(size_t count)
{
    T* data = nullptr;
    check(cudaMalloc(&data, count * sizeof(T)));
    check(cudaMemset(data, 0, count * sizeof(T)));
    return data;
}

int main(int argc, char** argv)
{
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    printf("%s: %d SMs, %d bytes L2\n", device.name, device.multiProcessorCount,
           device.l2CacheSize);
    if(argc == 2 && !strcmp(argv[1], "--device"))
        return 0;
    if(argc != 5 && !(argc == 6 && !strcmp(argv[5], "--timing")))
    {
        fprintf(stderr, "Usage: cache-cuda width height render|denoise image.png [--timing]\n");
        return 1;
    }
    const int width = atoi(argv[1]);
    const int height = atoi(argv[2]);
    const bool denoise = !strcmp(argv[3], "denoise");
    if(width <= 0 || height <= 0 || width > 2048 || height > 2048 ||
       (!denoise && strcmp(argv[3], "render")))
        return 1;
    if(!device.cooperativeLaunch)
    {
        fprintf(stderr, "Cooperative launches are unsupported\n");
        return 1;
    }
    constexpr int threads = 128;
    int blocks_per_sm = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, cache_benchmark, threads, 0));
    if(blocks_per_sm == 0 || threads > device.maxThreadsPerBlock ||
       threads > device.maxThreadsDim[0])
        return 1;

    cachebench::HostBuffers actual(width, height), expected(width, height);
    cachebench::Args args = actual.args;
    const size_t count = args.framebuffer_size;
    printf("Allocated pixel buffers: %llu bytes\n",
           (unsigned long long)(count * (sizeof(*args.pixel_normals) + sizeof(*args.pixel_depth) +
                                         sizeof(*args.pixel_albedo) + sizeof(*args.pixel_noisy) +
                                         sizeof(*args.framebuffer))));
    args.pixel_normals = allocate_pixels<cachebench::Vec>(count);
    args.pixel_depth = allocate_pixels<float>(count);
    args.pixel_albedo = allocate_pixels<cachebench::Vec>(count);
    args.pixel_noisy = allocate_pixels<cachebench::Vec>(count);
    args.framebuffer = allocate_pixels<uint32_t>(count);

    // Only this kernel is profiled. Setup and validation are outside the window.
    bool filter = denoise;
    void* params[] = {&args, &filter};
    const int blocks = blocks_per_sm * device.multiProcessorCount;
    printf("Rendering %d x %d, %s (%d blocks x %d threads)\n", width, height, argv[3], blocks,
           threads);
    check(cudaLaunchCooperativeKernel((void*)cache_benchmark, dim3(blocks), dim3(threads), params));
    check(cudaDeviceSynchronize());
    if(argc == 6) {
        cudaEvent_t begin, end;
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        float samples[21];
        for(float& sample : samples)
        {
            check(cudaEventRecord(begin));
            check(cudaLaunchCooperativeKernel((void*)cache_benchmark, dim3(blocks), dim3(threads),
                                              params));
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&sample, begin, end));
        }
        std::sort(samples, samples + 21);
        printf("Unprofiled warm kernel time, 21 samples: min %.6f ms; median %.6f ms; max %.6f ms\n", samples[0], samples[10], samples[20]);
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
    }

    check(cudaMemcpy(actual.args.framebuffer, args.framebuffer, count * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost));
    const bool check_intermediates = width == 32 && height == 32;
    if(check_intermediates)
    {
        check(cudaMemcpy(actual.args.pixel_normals, args.pixel_normals, count * sizeof(cachebench::Vec), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.args.pixel_depth, args.pixel_depth, count * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.args.pixel_albedo, args.pixel_albedo, count * sizeof(cachebench::Vec), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.args.pixel_noisy, args.pixel_noisy, count * sizeof(cachebench::Vec), cudaMemcpyDeviceToHost));
    }
    
    expected.reference(denoise);
    const unsigned mismatches = cachebench::compare(actual.args, expected.args, check_intermediates);
    printf("Pixel mismatches: %u\n", mismatches);
    cachebench::write_png(argv[4], actual.args);

    check(cudaFree(args.pixel_normals));
    check(cudaFree(args.pixel_depth));
    check(cudaFree(args.pixel_albedo));
    check(cudaFree(args.pixel_noisy));
    check(cudaFree(args.framebuffer));
    return mismatches ? 2 : 0;
}
