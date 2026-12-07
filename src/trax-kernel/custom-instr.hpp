#pragma once
#include "stdafx.hpp"

#ifndef __riscv
static std::atomic_uint _next_thread;
#endif

// uint32_t inline fchthrd()
// {
// #ifdef __riscv
// 	uint32_t value = 0;
// 	asm volatile("fchthrd %0\n\t" : "=r" (value));
// 	return value;
// #else
// 	return _next_thread++;
// #endif
// }

uint32_t inline fchthrd()
{
#ifdef __riscv
	uint32_t value = 0;
	asm volatile(".insn i 0x000b, 0, %0, x0, 0\n\t" : "=r" (value));
	return value;
#else
	return _next_thread++;
#endif
}

#ifndef __riscv
void reset_fchthrd()
{
 	_next_thread = 0;
}
#endif


#ifdef __riscv
inline void trax_block_barrier()
{
    asm volatile(".insn i 0xb, 7, x0, x0, 2" ::: "memory");
}
inline uint64_t trax_atomic_add(uint64_t* address, uint64_t value)
{
    uint64_t old;
    asm volatile("amoadd.d %0, %2, (%1)" : "=r"(old) : "r"(address), "r"(value) : "memory");
    return old;
}
inline uint64_t trax_load_l2(const uint64_t* address)
{
    uint64_t value;
    asm volatile(".insn i 0xb, 2, %0, %1, 0" : "=r"(value) : "r"(address) : "memory");
    return value;
}
inline uint32_t trax_block_id()
{
    uint64_t value;
    asm volatile(".insn i 0xb, 3, %0, x0, 0" : "=r"(value));
    return uint32_t(value);
}
inline uint32_t trax_local_thread_id()
{
    uint64_t value;
    asm volatile(".insn i 0xb, 3, %0, x0, 1" : "=r"(value));
    return uint32_t(value);
}
inline void trax_grid_barrier(uint64_t* counter, uint32_t block_count)
{
    trax_block_barrier();
    if(trax_local_thread_id() == 0)
    {
        constexpr uint64_t sense = uint64_t{1} << 63;
        const uint64_t increment = trax_block_id() == 0 ? sense - (block_count - 1) : 1;
        const uint64_t previous = trax_atomic_add(counter, increment) & sense;
        while((trax_load_l2(counter) & sense) == previous) {}
    }
    trax_block_barrier();
}
#endif

inline void ebreak()
{
	#ifdef __riscv
	asm volatile
	(
		"ebreak\n\t"
	);
	#endif
}

rtm::vec4 inline sample2d(Texture2D* texture, rtm::vec2 uv)
{
#ifdef __riscv
	uint32_t addr = (uint64_t)texture;
	register float src0 asm("f0") = *(float*)&addr;
	register float src1 asm("f1") = uv.x;
	register float src2 asm("f2") = uv.y;

	register float dst0 asm("f28");
	register float dst1 asm("f29");
	register float dst2 asm("f30");
	register float dst3 asm("f31");

	asm volatile(".insn i 0xb, 0x6, %0, %4, 0\n\t" : "=f" (dst0), "=f" (dst1), "=f" (dst2), "=f" (dst3) : "f" (src0), "f" (src1), "f" (src2));
	return rtm::vec4(dst0, dst1, dst2, dst3);
#else
	return texture->sample(uv);
#endif
}
