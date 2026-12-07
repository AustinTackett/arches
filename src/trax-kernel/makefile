.PHONY: make riscv riscv-dissasm clean
make: riscv riscv-dissasm

riscv: main.cpp include.hpp custom-instr.hpp ../../benchmarks/cache/trax.cpp ../../benchmarks/cache/render.hpp
	mkdir -p riscv
	riscv64-unknown-elf-g++ -mno-relax -nostartfiles -emain -Wstack-usage=512 -march=rv64imaf -mabi=lp64f -Ofast -I ../../include ./main.cpp ../../benchmarks/cache/trax.cpp -o ./riscv/kernel

riscv-dissasm: riscv
	riscv64-unknown-elf-objdump -d -x ./riscv/kernel > ./riscv/kernel.dump

clean:
	rm -f riscv/*
