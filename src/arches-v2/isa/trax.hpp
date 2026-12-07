#pragma once

#include "riscv.hpp"

namespace Arches { namespace ISA { namespace RISCV { namespace TRaX {

// TRaX extension of the RISC-V CUSTOM_OPCODE0 instruction space.
extern const InstructionInfo isa_custom0_000_imm[8];
extern const InstructionInfo isa_custom0_funct3[8];
extern const InstructionInfo custom0;

}}}}
