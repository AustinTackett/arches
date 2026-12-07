#pragma once

#include "stdafx.hpp"

#include "registers.hpp"

namespace Arches { namespace ISA { namespace RISCV {

	struct ExecutionItem
	{
		vaddr_t                    pc;
		IntegerRegisterFile*       int_regs{nullptr};
		FloatingPointRegisterFile* float_regs{nullptr};
        uint32_t block_id{0}, local_thread_id{0};
	};
}}}
