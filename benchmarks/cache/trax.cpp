#include "../../src/trax-kernel/include.hpp"
#include "../../src/trax-kernel/custom-instr.hpp"
#include "render.hpp"

static void denoise_cache_benchmark(const TRaXKernelArgs& args)
{
    const uint worker = trax_block_id() * args.workers_per_tile + trax_local_thread_id();
    for(uint index = worker; index < args.framebuffer_size; index += args.num_workers)
        cachebench::denoise<rtm::vec3>(args, index);
}

void run_cache_benchmark(const TRaXKernelArgs& args)
{
    const uint worker = trax_block_id() * args.workers_per_tile + trax_local_thread_id();
    for(uint index = worker; index < args.framebuffer_size; index += args.num_workers)
        cachebench::render<rtm::vec3>(args, index);
    if(args.cache_benchmark == 2)
    {
        trax_grid_barrier(args.grid_counter, args.num_workers / args.workers_per_tile);
        denoise_cache_benchmark(args);
    }
}
