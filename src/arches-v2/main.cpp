#include "stdafx.hpp"

#include "shared-utils.hpp"
#include "units/trax/unit-tp.hpp"
#include "units/trax/unit-rt-core.hpp"
#include "trax-kernel/include.hpp"
#include "trax-kernel/intersect.hpp"
#include "units/unit-texture.hpp"
#include "isa/trax.hpp"
#include "../../benchmarks/cache/reference.hpp"

namespace Arches {

namespace TRaX {

typedef Units::UnitDRAMRamulator UnitDRAM;
typedef Units::UnitCache UnitL2Cache;
typedef Units::UnitCache UnitL1Cache;
typedef rtm::FTB PrimBlocks;
typedef Units::TRaX::UnitRTCore<rtm::CWBVH::Node, PrimBlocks> UnitRTCore;

static TRaXKernelArgs initilize_buffers(Units::UnitMainMemoryBase** drams, const Units::UnitCrossbar& xbar, paddr_t& heap_address, const SimulationConfig& sim_config, uint page_size, uint num_workers)
{
	std::string scene_name = sim_config.get_string("scene-name");
	std::string project_folder = get_project_folder_path();
	std::string datasets_folder = sim_config.get_string("dataset-dir") + "/";
	std::string cache_folder = sim_config.get_string("dataset-dir") + "/cache/";

	TRaXKernelArgs args{};
	args.num_workers = num_workers;
	args.framebuffer_width = sim_config.get_int("framebuffer-width");
	args.framebuffer_height = sim_config.get_int("framebuffer-height");
	args.framebuffer_size = args.framebuffer_width * args.framebuffer_height;
	heap_address = align_to(page_size, heap_address);
	args.framebuffer = reinterpret_cast<uint32_t*>(heap_address);
	heap_address += args.framebuffer_size * sizeof(uint32_t);
	auto allocate_buffer = [&](size_t bytes) -> paddr_t
	{
		heap_address = align_to(256, heap_address);
		paddr_t address = heap_address;
		heap_address += bytes;
		return address;
	};
	args.pixel_normals = reinterpret_cast<rtm::vec3*>(allocate_buffer(args.framebuffer_size * sizeof(rtm::vec3)));
	args.pixel_depth = reinterpret_cast<float*>(allocate_buffer(args.framebuffer_size * sizeof(float)));
	args.pixel_albedo = reinterpret_cast<rtm::vec3*>(allocate_buffer(args.framebuffer_size * sizeof(rtm::vec3)));
	args.pixel_noisy = reinterpret_cast<rtm::vec3*>(allocate_buffer(args.framebuffer_size * sizeof(rtm::vec3)));

	static_assert(sizeof(rtm::vec3) == 12 && alignof(rtm::vec3) == 4, "Packed float3 required");
	const int benchmark = sim_config.get_int("cache-benchmark");
	args.cache_benchmark = benchmark;
	args.denoise = benchmark ? benchmark == 2 : sim_config.get_int("denoise");
	if(args.denoise > 1) throw std::runtime_error("Denoise must be 0 or 1");
	if(benchmark)
	{
		if(heap_address > (256ull << 20)) throw std::runtime_error("Benchmark exceeds simulated address space");
		// Match CUDA's zeroed allocations, outside the measurement window.
		std::vector<uint8_t> zero(args.framebuffer_size * 12, 0);
		for(auto buffer : {std::make_pair((paddr_t)args.framebuffer, 4u),
			std::make_pair((paddr_t)args.pixel_normals, 12u), std::make_pair((paddr_t)args.pixel_depth, 4u),
			std::make_pair((paddr_t)args.pixel_albedo, 12u), std::make_pair((paddr_t)args.pixel_noisy, 12u)})
		{
			paddr_t address = buffer.first;
			write_array(drams, xbar, 256, zero.data(), args.framebuffer_size * buffer.second, address);
		}
		return args;
	}

	args.pregen_rays = sim_config.get_int("pregen-rays");
	uint pregen_bounce = sim_config.get_int("pregen-bounce");

	args.light_dir = rtm::normalize(rtm::vec3(4.5f, 42.5f, 5.0f));
	args.camera = sim_config.camera;

	rtm::Mesh mesh(datasets_folder + scene_name + ".obj");
	rtm::CWBVH bvh(mesh, (cache_folder + scene_name + ".bvh").c_str(), sim_config.get_int("bvh-preset"), sim_config.get_int("bvh-merging"));

	std::vector<rtm::Ray> rays(args.framebuffer_size);
	if(args.pregen_rays)
	{
		std::string ray_file = scene_name + "-" + std::to_string(args.framebuffer_width) + "-" + std::to_string(pregen_bounce) + ".rays";
	#if USE_HECWBVH_V1
		pregen_rays(&bvh.nodes[0], &bvh.nodes[0].ftb, mesh, args.framebuffer_width, args.framebuffer_height, args.camera, pregen_bounce, rays);
	#else
		pregen_rays(&bvh.nodes[0], &bvh.ftbs[0], mesh, args.framebuffer_width, args.framebuffer_height, args.camera, pregen_bounce, rays);
	#endif
		args.rays = write_vector(drams, xbar, 256, rays, heap_address);
	}

	args.materials = write_vector(drams, xbar, 256, mesh.materials, heap_address);

	args.nodes = write_vector(drams, xbar, 256, bvh.nodes, heap_address);

#if USE_HECWBVH_V1
	args.ftbs = (rtm::FTB*)args.nodes;
#else 
	args.ft_blocks = write_vector(drams, xbar, 256, bvh.ftbs, heap_address);
#endif

	args.vertex_indices = write_vector(drams, xbar, 256, mesh.vertex_indices, heap_address);
	args.normal_indices = write_vector(drams, xbar, 256, mesh.normal_indices, heap_address);
	args.tex_coord_indices = write_vector(drams, xbar, 256, mesh.tex_coord_indices, heap_address);

	args.vertices = write_vector(drams, xbar, 256, mesh.vertices, heap_address);
	args.normals = write_vector(drams, xbar, 256, mesh.normals, heap_address);
	args.tex_coords = write_vector(drams, xbar, 256, mesh.tex_coords, heap_address);

	args.material_indices = write_vector(drams, xbar, 256, mesh.material_indices, heap_address);

	for(uint32_t i = 0; i < mesh.materials.size(); ++i)
	{
		if(!mesh.materials[i].use_am)
			continue;
		Texture2D& tex = mesh.materials[i].albedo_texture;
		Texture2D::Texel* dev_tex = write_array(drams, xbar, 256, tex.texels, tex.width * tex.height, heap_address);
		free(tex.texels);
		tex.texels = dev_tex;
	}

	paddr_t mat_addr = (paddr_t)args.materials;
	args.materials = write_vector(drams, xbar, 256, mesh.materials, mat_addr);

	for(uint32_t i = 0; i < mesh.materials.size(); ++i)
		mesh.materials[i].albedo_texture.texels = nullptr;  // to not free device memory textures

	return args;
}

static void run_sim_trax(SimulationConfig& sim_config)
{
	std::string project_folder_path = get_project_folder_path();

	const char* hardware_preset = "Legacy TRaX";
	bool laptop_4060 = false;

#if 0 //RTX 4090 ish
	//Compute
	double core_clock = 2235.0e6;
	double dram_clock = 5250.0e6;
	uint64_t stack_size = 512;
	uint num_tms = 128;
	uint num_tps = 128;
	uint num_threads = 12;

	//Memory
	uint64_t block_size = CACHE_BLOCK_SIZE;
	uint num_partitions = 12;
	uint partition_stride = 1 << 12;

	//DRAM
	UnitDRAM::Configuration dram_config;
	dram_config.config_path = project_folder_path + "build\\src\\arches-v2\\config-files\\gddr6x_21000_config.yaml";
	dram_config.size = 1ull << 30; //1GB per partition
	dram_config.clock_ratio = dram_clock / core_clock;
	dram_config.latency = 254;

	//L2$
	UnitL2Cache::Configuration l2_config;
	l2_config.level = 2;
	l2_config.block_prefetch = true;
	l2_config.miss_alloc = true;
	l2_config.size = 6 << 20;
	l2_config.associativity = 16;
	l2_config.policy = Units::UnitCacheBase::Policy::LRU;
	l2_config.num_slices = 6;
	l2_config.crossbar_width = l2_config.num_slices;
	l2_config.num_mshr = 256;
	l2_config.num_subentries = 4;
	l2_config.latency = 187;

	UnitL2Cache::PowerConfig l2_power_config;

	Units::UnitCrossbar::Configuration xbar_config;
	xbar_config.num_slices = l2_config.num_slices;
	xbar_config.slice_stride = l2_config.block_size;
	xbar_config.num_partitions = num_partitions;
	xbar_config.partition_stride = partition_stride;

	//L1d$
	UnitL1Cache::Configuration l1d_config;
	l1d_config.level = 1;
	l1d_config.miss_alloc = true;
	l1d_config.size = 128 << 10;
	l1d_config.associativity = 32;
	l1d_config.policy = Units::UnitCacheBase::Policy::LRU;
	l1d_config.num_banks = 8;
	l1d_config.crossbar_width = l1d_config.num_banks;
	l1d_config.num_mshr = 512;
	l1d_config.num_subentries = 16;
	l1d_config.latency = 39;

	UnitL1Cache::PowerConfig l1d_power_config;

	UnitRTCore::Configuration rtc_config;
	rtc_config.max_rays = 64;
	rtc_config.num_cache_ports = 4;

#elif 0 //RTX 3070 ish
	//Compute
	double core_clock = 1500.0e6;
	uint64_t stack_size = 512;
	uint num_tms = 46;
	uint num_tps = 128;
	uint num_threads = 12;

	//Memory
	double dram_clock = 3500.0e6;
	uint num_partitions = 8;
	uint partition_stride = 1 << 12;

	//DRAM
	UnitDRAM::Configuration dram_config;
	dram_config.config_path = project_folder_path + "build\\src\\arches-v2\\config-files\\gddr6_14000_config.yaml";
	dram_config.size = 1ull << 30; //1GB per partition
	dram_config.clock_ratio = dram_clock / core_clock;
	dram_config.latency = 254;

	//L2$
	UnitL2Cache::Configuration l2_config;
	l2_config.level = 2;
	l2_config.miss_alloc = true;
	l2_config.size = 512 << 10;
	l2_config.associativity = 16;
	l2_config.policy = Units::UnitCacheBase::Policy::LRU;
	l2_config.num_slices = 4;
	l2_config.crossbar_width = l2_config.num_slices;
	l2_config.num_mshr = 192;
	l2_config.num_subentries = 4;
	l2_config.latency = 187;

	UnitL2Cache::PowerConfig l2_power_config;

	Units::UnitCrossbar::Configuration xbar_config;
	xbar_config.num_slices = l2_config.num_slices;
	xbar_config.slice_stride = l2_config.block_size;
	xbar_config.num_partitions = num_partitions;
	xbar_config.partition_stride = partition_stride;

	//L1d$
	UnitL1Cache::Configuration l1d_config;
	l1d_config.level = 1;
	l1d_config.miss_alloc = true;
	l1d_config.size = 128 << 10;
	l1d_config.associativity = 32;
	l1d_config.policy = Units::UnitCacheBase::Policy::FIFO;
	l1d_config.num_banks = 4;
	l1d_config.crossbar_width = l1d_config.num_banks;
	l1d_config.num_mshr = 384;
	l1d_config.num_subentries = 48;
	l1d_config.latency = 39;

	UnitL1Cache::PowerConfig l1d_power_config;

	UnitRTCore::Configuration rtc_config;
	rtc_config.max_rays = 128;
	rtc_config.num_cache_ports = 4;

#elif 1 //RTX 4060 Laptop / Turing configurations
#if 1 //RTX 4060 Laptop-inspired TRaX (set to 0 to select Turing below)
	hardware_preset = "RTX 4060 Laptop-inspired TRaX";
	laptop_4060 = true;
	double core_clock = 1890.0e6;
	uint num_threads = 8;
	uint num_tps = 64;
	uint num_tms = 24;
	uint64_t stack_size = 1024;

	double dram_clock = 4000.0e6;
	uint num_partitions = 4;
	uint partition_stride = 1 << 12;
#elif 1 //RTX 2080
	hardware_preset = "RTX 2080-inspired TRaX";
	double core_clock = 1515.0e6;
	uint num_threads = 8;
	uint num_tps = 64;
	uint num_tms = 46;
	uint64_t stack_size = 1024;

	double dram_clock = 3500.0e6;
	uint num_partitions = 8;
	uint partition_stride = 1 << 12;
#else //RTX 2060
	hardware_preset = "RTX 2060-inspired TRaX";
	double core_clock = 1365.0e6;
	uint num_threads = 1;
	uint num_tps = 64;
	uint num_tms = 30;
	uint64_t stack_size = 512;

	double dram_clock = 3500.0e6;
	uint num_partitions = 6;
	uint partition_stride = 1 << 12;
#endif

	//DRAM
	UnitDRAM::Configuration dram_config;
	dram_config.config_path = project_folder_path + "build/src/arches-v2/config-files/" +
		(laptop_4060 ? "gddr6_16000_config.yaml" : "gddr6_14000_config.yaml");
	dram_config.size = laptop_4060 ? (2ull << 30) : (1ull << 30);
	dram_config.clock_ratio = dram_clock / core_clock;
	dram_config.latency = 92;

	//L2$
	UnitL2Cache::Configuration l2_config;
	l2_config.level = 2;
	l2_config.miss_alloc = true;
	l2_config.size = laptop_4060 ? (32u << 20) / num_partitions : (512u << 10);
	l2_config.associativity = 16;
	l2_config.num_slices = 4;
	l2_config.crossbar_width = l2_config.num_slices;
	l2_config.num_mshr = 192;
	l2_config.num_subentries = 4;
	l2_config.latency = 160;

	UnitL2Cache::PowerConfig l2_power_config;

	Units::UnitCrossbar::Configuration xbar_config;
	xbar_config.num_slices = l2_config.num_slices;
	xbar_config.slice_stride = l2_config.block_size;
	xbar_config.num_partitions = num_partitions;
	xbar_config.partition_stride = partition_stride;

	//L1d$
	UnitL1Cache::Configuration l1d_config;
	l1d_config.level = 1;
	l1d_config.miss_alloc = true;
	l1d_config.size = laptop_4060 ? (96u << 10) : (64u << 10);
	l1d_config.associativity = 32;
	l1d_config.num_banks = 16;
	l1d_config.crossbar_width = l1d_config.num_banks;
	l1d_config.num_mshr = 256;
	l1d_config.num_subentries = 16;
	l1d_config.latency = 20;

	UnitL1Cache::PowerConfig l1d_power_config;

	Units::UnitTexture::Configuration tu_config;

	UnitRTCore::Configuration rtc_config;
	rtc_config.max_rays = 64;
	rtc_config.num_cache_ports = 4;
#else //TRaX 1.0
	double core_clock = 1000.0e6;
	uint num_threads = 1;
	uint num_tps = 32;
	uint num_tms = 32;
	uint num_rays = 32;
	uint64_t stack_size = 4096;

	double dram_clock = 2000.0e6;
	uint num_partitions = 4;
	uint partition_stride = 1 << 12;

	//DRAM
	UnitDRAM::Configuration dram_config;
	dram_config.config_path = project_folder_path + "build\\src\\arches-v2\\config-files\\gddr6_pch_config.yaml";
	dram_config.size = 1ull << 30; //1GB
	dram_config.clock_ratio = dram_clock / core_clock;
	dram_config.latency = 1;
	//dram_config.latency = 56;

	//L2$
	UnitL2Cache::Configuration l2_config;
	l2_config.level = 2;
	l2_config.miss_alloc = false;
	l2_config.size = 256 << 10;
	l2_config.associativity = 16;
	l2_config.num_slices = 1;
	l2_config.crossbar_width = l2_config.num_slices;
	l2_config.num_mshr = 1;
	l2_config.num_subentries = 1;
	l2_config.latency = 10;

	UnitL2Cache::PowerConfig l2_power_config;

	Units::UnitCrossbar::Configuration xbar_config;
	xbar_config.num_slices = l2_config.num_slices;
	xbar_config.slice_stride = l2_config.block_size;
	xbar_config.num_partitions = num_partitions;
	xbar_config.partition_stride = partition_stride;

	//L1d$
	UnitL1Cache::Configuration l1d_config;
	l1d_config.level = 1;
	l1d_config.miss_alloc = false;
	l1d_config.size = 32 << 10;
	l1d_config.associativity = 4;
	l1d_config.num_banks = 8;
	l1d_config.crossbar_width = l1d_config.num_banks;
	l1d_config.num_mshr = 256;
	l1d_config.num_subentries = 16;
	l1d_config.latency = 1;

	UnitL1Cache::PowerConfig l1d_power_config;
#endif


	l2_config.lazy_fetch_on_read = laptop_4060;
	const int dirty_threshold = sim_config.get_int("l2-dirty-threshold");
	if(dirty_threshold < -1 || dirty_threshold > 100) throw std::runtime_error("Invalid L2 dirty threshold");
	l2_config.dirty_threshold_percent = dirty_threshold < 0 ? (laptop_4060 ? 50 : 0) : dirty_threshold;
	const int lazy_fetch = sim_config.get_int("l2-lazy-fetch");
	if(lazy_fetch < -1 || lazy_fetch > 1) throw std::runtime_error("Invalid L2 lazy-fetch override");
	if(lazy_fetch >= 0) l2_config.lazy_fetch_on_read = lazy_fetch != 0;
	const int requested_l2 = sim_config.get_int("l2-total-bytes");
	const int requested_tiles = sim_config.get_int("tile-count");
	const int benchmark = sim_config.get_int("cache-benchmark");
	if(requested_l2 < 0 || requested_tiles < 0 || benchmark < 0 || benchmark > 2 ||
		sim_config.get_int("framebuffer-width") <= 0 || sim_config.get_int("framebuffer-height") <= 0)
		throw std::runtime_error("Invalid benchmark dimensions/configuration");
	if(requested_l2) {
		const uint quantum = num_partitions * l2_config.block_size * l2_config.associativity;
		if(requested_l2 % quantum) throw std::runtime_error("L2 capacity must contain whole sets per partition");
		l2_config.size = requested_l2 / num_partitions;
	}
	if(requested_tiles) num_tms = requested_tiles;
	// Set indexing uses division/modulo, so 96 KiB / (128 B * 32 ways) = 24 sets is valid.
	if(l1d_config.size % (l1d_config.block_size * l1d_config.associativity) ||
		(l1d_config.size / l1d_config.block_size) % l1d_config.num_banks)
		throw std::runtime_error("L1 capacity must contain whole sets and balanced banks");
	printf("L2 write allocation: %s\n", l2_config.lazy_fetch_on_read ? "lazy fetch-on-read" : "fetch-on-write");
	const uint dram_bus_bits = num_partitions * 2 * 16; // Two x16 channels per GDDR6 device.
	const double dram_data_rate = dram_clock * 4; // Existing Arches bandwidth convention.
	printf("L2 dirty threshold: %u%% (trigger %u dirty ways; target %u)\n", l2_config.dirty_threshold_percent, (l2_config.associativity * l2_config.dirty_threshold_percent + 99) / 100, l2_config.dirty_threshold_percent ? (l2_config.associativity * l2_config.dirty_threshold_percent + 99) / 100 - 1 : 0);
	printf("Hardware preset: %s (architectural approximation)\n", hardware_preset);
	printf("Core: %.0f MHz; tiles: %u; processors/tile: %u; threads/processor: %u; workers/tile: %u\n",
		core_clock / 1e6, num_tms, num_tps, num_threads, num_tps * num_threads);
	printf("L2: %u bytes total, %u partitions, %u bytes/partition; L1: %u bytes/tile\n",
		l2_config.size * num_partitions, num_partitions, l2_config.size, l1d_config.size);
	printf("Modeled DRAM: %u bits; nominal data rate: %.0f Gbps; nominal bandwidth: %.0f GB/s\n",
		dram_bus_bits, dram_data_rate / 1e9, dram_data_rate * dram_bus_bits / 8e9);
	// GDDR6A derives tCK from rate/8: 16 GT/s gives 500 ps (2 GHz).
	// UnitDRAM ticks it at dram_clock (4 GHz here), without applying YAML clock_ratio.
	// The tick rate and preset tCK differ; DRAM timing is unvalidated.
	if(laptop_4060) printf("Timing assumption: Arches ticks DRAM at %.0f MHz; preset tCK implies %.0f MHz; not cycle accurate.\n",
		dram_clock / 1e6, dram_data_rate / 8e6);
	ELF elf(project_folder_path + "src/trax-kernel/riscv/kernel");

	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM0] = "FCHTHRD";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM8] = "BLOCK_BARRIER";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM1] = "BOXISECT";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM2] = "TRIISECT";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM3] = "SAMPLE2D";
	ISA::RISCV::InstructionTypeNameDatabase::get_instance()[ISA::RISCV::InstrType::CUSTOM7] = "TRACERAY";
	ISA::RISCV::isa[ISA::RISCV::CUSTOM_OPCODE0] = ISA::RISCV::TRaX::custom0;

	uint num_sfus = static_cast<uint>(ISA::RISCV::InstrType::NUM_TYPES) * num_tms;

	Simulator simulator;
	std::vector<Units::UnitTP*> tps;
	std::vector<Units::UnitSFU*> sfus;
	std::vector<Units::UnitThreadScheduler*> thread_schedulers;
	std::vector<UnitRTCore*> rtcs;
	std::vector<Units::UnitTexture*> tus;
	std::vector<UnitL1Cache*> l1ds;
	std::vector<std::vector<Units::UnitBase*>> unit_tables; unit_tables.reserve(num_tms);
	std::vector<std::vector<Units::UnitSFU*>> sfu_lists; sfu_lists.reserve(num_tms);
	std::vector<std::vector<Units::UnitMemoryBase*>> mem_lists; mem_lists.reserve(num_tms);

	// UnitBase requires aligned new/delete; CRT debug-placement _new does not provide it.
	//construct memory partitions
	std::vector<UnitDRAM*> drams;
	std::vector<UnitL2Cache*> l2s;
	dram_config.num_ports = l2_config.num_slices;
	l2_config.num_ports = l2_config.num_slices;
	for(uint i = 0; i < num_partitions; ++i)
	{
		drams.push_back(new UnitDRAM(dram_config));
		simulator.register_unit(drams.back());

		l2_config.mem_higher_port = 0;
		l2_config.mem_highers = {drams.back()};
		l2s.push_back(new UnitL2Cache(l2_config));
		simulator.register_unit(l2s.back());
		simulator.new_unit_group();

		xbar_config.mem_highers.push_back(l2s.back());
	}

	xbar_config.num_clients = num_tms;
	Units::UnitCrossbar xbar(xbar_config);
	simulator.register_unit(&xbar);
	simulator.new_unit_group();

	std::vector<uint8_t> vec_mem;
	vec_mem.resize(256 << 20);

	paddr_t heap_address = elf.load(vec_mem.data());
	for(uint addr = 0; addr < heap_address; addr += partition_stride)
		drams[xbar.get_partition(addr)]->direct_write(vec_mem.data() + addr, partition_stride, xbar.strip_partition_bits(addr));

	TRaXKernelArgs kernel_args = initilize_buffers((Units::UnitMainMemoryBase**)drams.data(), xbar, heap_address, sim_config, partition_stride, num_tms * num_tps * num_threads);
	// Private runtime storage for the leaders' L2 fetch-add/poll protocol.
	uint8_t grid_barrier_storage[CACHE_BLOCK_SIZE]{};
	paddr_t grid_barrier_address = (paddr_t)write_array((Units::UnitMainMemoryBase**)drams.data(), xbar,
		CACHE_BLOCK_SIZE, grid_barrier_storage, sizeof(grid_barrier_storage), heap_address);
    kernel_args.grid_counter = reinterpret_cast<uint64_t*>(grid_barrier_address);
    kernel_args.workers_per_tile = num_tps * num_threads;
    if(!num_tms || !kernel_args.workers_per_tile || kernel_args.num_workers / kernel_args.workers_per_tile != num_tms)
        throw std::runtime_error("Invalid resident launch dimensions");
    paddr_t argument_address = TRAX_KERNEL_ARGS_ADDRESS;
    write_array((Units::UnitMainMemoryBase**)drams.data(), xbar, 256, (uint8_t*)&kernel_args, sizeof(kernel_args), argument_address);
	heap_address = align_to(partition_stride, heap_address);
	if(heap_address > vec_mem.size())
		throw std::runtime_error("Kernel buffers exceed the 256 MiB simulated address space");

	for(uint addr = 0; addr < (256 << 20); addr += partition_stride)
		drams[xbar.get_partition(addr)]->direct_read(vec_mem.data() + addr, partition_stride, xbar.strip_partition_bits(addr));

	//bool warm_l2 = false;
	//if(warm_l2)
	//{
	//	paddr_t start = (paddr_t)kernel_args.nodes & ~(1 - partition_stride);
	//	paddr_t end = start + l2_config.size * num_partitions;
	//	for(paddr_t block_addr = end - l2_config.block_size; block_addr >= start; block_addr -= l2_config.block_size)
	//		l2s[xbar.get_partition(block_addr)]->direct_write(xbar.strip_partition_bits(block_addr), device_mem + block_addr);
	//}

	//bool deserialize_l2 = false, serialize_l2 = !deserialize_l2;
	//if(deserialize_l2)
	//	for(uint i = 0; i < num_partitions; ++i)
	//		serialize_l2 = !l2s[i]->deserialize("l2-p" + std::to_string(i) + ".bin", *drams[i]);

	Units::UnitAtomicRegfile atomic_regs(num_tms);
	simulator.register_unit(&atomic_regs);
	simulator.new_unit_group();

	l1d_config.num_ports = num_tps;
	l1d_config.mem_highers = {&xbar};
#if TRAX_USE_RT_CORE
	l1d_config.num_ports += num_tps;
	l1d_config.crossbar_width *= 2;
#endif

	for(uint tm_index = 0; tm_index < num_tms; ++tm_index)
	{
		std::vector<Units::UnitBase*> unit_table((uint)ISA::RISCV::InstrType::NUM_TYPES, nullptr);
		std::vector<Units::UnitMemoryBase*> mem_list;
		std::vector<Units::UnitSFU*> sfu_list;

		l1d_config.mem_higher_port = tm_index;
		l1ds.push_back(new UnitL1Cache(l1d_config));
		simulator.register_unit(l1ds.back());
		mem_list.push_back(l1ds.back());
		unit_table[(uint)ISA::RISCV::InstrType::LOAD] = l1ds.back();
		unit_table[(uint)ISA::RISCV::InstrType::STORE] = l1ds.back();

		// Reserve 32 work indices per tile to amortize shared allocator requests.
		thread_schedulers.push_back(new Units::UnitThreadScheduler(num_tps, tm_index, &atomic_regs, 32, num_threads, *l1ds.back()));
		simulator.register_unit(thread_schedulers.back());
		mem_list.push_back(thread_schedulers.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM0] = thread_schedulers.back();
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM8] = thread_schedulers.back();
		unit_table[(uint)ISA::RISCV::InstrType::ATOMIC] = l1ds.back();

		//sfu_list.push_back(new Units::UnitSFU(num_tps_per_tm, 2, 1, num_tps_per_tm));
		//simulator.register_unit(sfu_list.back());
		//unit_table[(uint)ISA::RISCV::InstrType::FADD] = sfu_list.back();
		//unit_table[(uint)ISA::RISCV::InstrType::FMUL] = sfu_list.back();
		//unit_table[(uint)ISA::RISCV::InstrType::FFMAD] = sfu_list.back();

		sfu_list.push_back(new Units::UnitSFU(num_tps / 8, 1, 1, num_tps));
		simulator.register_unit(sfu_list.back());
		unit_table[(uint)ISA::RISCV::InstrType::IMUL] = sfu_list.back();
		unit_table[(uint)ISA::RISCV::InstrType::IDIV] = sfu_list.back();

		sfu_list.push_back(new Units::UnitSFU(num_tps / 16, 6, 1, num_tps));
		simulator.register_unit(sfu_list.back());
		unit_table[(uint)ISA::RISCV::InstrType::FDIV] = sfu_list.back();
		unit_table[(uint)ISA::RISCV::InstrType::FSQRT] = sfu_list.back();

	#if TRAX_USE_HARDWARE_INTERSECTORS
		sfu_list.push_back(new Units::UnitSFU(2, 3, 1, num_tps_per_tm));
		simulator.register_unit(sfu_list.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM1] = sfu_list.back();

		sfu_list.push_back(new Units::UnitSFU(1, 22, 8, num_tps_per_tm));
		simulator.register_unit(sfu_list.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM2] = sfu_list.back();
	#endif

		for(auto& sfu : sfu_list)
			sfus.push_back(sfu);

		//l1s_config.mem_higher_port = tm_index * 2 + 1;
		//l1ss.push_back(new Units::UnitStreamCache(l1s_config));
		//simulator.register_unit(l1ss.back());

		tu_config.num_clients = num_tps;
		tu_config.cache = l1ds.back();
		tu_config.cache_port = num_tps + 1;
		tu_config.cheat_mem = vec_mem.data();

		tus.push_back(new Units::UnitTexture(tu_config));
		simulator.register_unit(tus.back());
		mem_list.push_back(tus.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM3] = tus.back();

	#if TRAX_USE_RT_CORE
		rtc_config.num_clients = num_tps;
		rtc_config.node_base_addr = (paddr_t)kernel_args.nodes;
		rtc_config.tri_base_addr = (paddr_t)kernel_args.ft_blocks;
		rtc_config.cache = l1ds.back();
		rtc_config.cache_port = num_tps;
		rtc_config.cache_port_stride = num_tps / l1d_config.num_banks;

		rtcs.push_back(new UnitRTCore(rtc_config));
		simulator.register_unit(rtcs.back());
		mem_list.push_back(rtcs.back());
		unit_table[(uint)ISA::RISCV::InstrType::CUSTOM7] = rtcs.back();
	#endif

		unit_tables.emplace_back(unit_table);
		sfu_lists.emplace_back(sfu_list);
		mem_lists.emplace_back(mem_list);

		Units::UnitTP::Configuration tp_config;
		tp_config.tm_index = tm_index;
		tp_config.stack_size = stack_size;
		tp_config.cheat_memory = vec_mem.data();
		tp_config.unique_mems = &mem_lists.back();
		tp_config.unique_sfus = &sfu_lists.back();
		tp_config.num_threads = num_threads;
		for(uint tp_index = 0; tp_index < num_tps; ++tp_index)
		{
			tp_config.tp_index = tp_index;
			tp_config.unit_table = &unit_tables.back();
			tps.push_back(new Units::TRaX::UnitTP(tp_config));
			simulator.register_unit(tps.back());
		}

		simulator.new_unit_group();
	}

	// One launched persistent group per supplied tile; unlisted tiles do not join.

	printf("Starting TRaX\n");

	//master logs
	UnitDRAM::Log dram_log;
	UnitL2Cache::Log l2_log;
	UnitL1Cache::Log l1d_log;
	Units::UnitTP::Log tp_log;

	UnitRTCore::Log rtc_log;
	Units::UnitTexture::Log tu_log;

	uint delta = sim_config.get_int("logging-interval");
	float delta_s = delta / core_clock;
	float delta_ns = delta_s * 1e9;
	float delta_dram_cycles = delta_s * dram_clock;
	float peak_dram_bandwidth = dram_data_rate / core_clock * dram_bus_bits / 8;
	float peak_l2_bandwidth = num_partitions * l2_config.num_slices * MemoryRequest::MAX_SIZE;
	float peak_l1d_bandwidth = num_tms * l1d_config.num_banks * MemoryRequest::MAX_SIZE;

	//peak_dram_bandwidth = 32 * core_clock * num_partitions;
	//peak_l2_bandwidth = 32 * num_tms / 2;

	auto start = std::chrono::high_resolution_clock::now();
	auto interval_logger = [&]() -> void
	{
		UnitDRAM::Log dram_delta_log = delta_log(dram_log, drams);
		UnitL2Cache::Log l2_delta_log = delta_log(l2_log, l2s);
		UnitL1Cache::Log l1d_delta_log = delta_log(l1d_log, l1ds);
		UnitRTCore::Log rtc_delta_log = delta_log(rtc_log, rtcs);
		Units::UnitTexture::Log tu_delta_log = delta_log(tu_log, tus);

		double simulation_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - start).count() / 1000.0;

		printf("                            \n");
		printf("Cycle: %lld                 \n", simulator.current_cycle);
		printf("Fetch counter (current pass): %u; resident threads: %u\n",
			atomic_regs.iregs[0], kernel_args.num_workers);
		printf("DRAM write requests accepted: %llu; kernel stores awaiting L2: %u\n",
			static_cast<unsigned long long>(dram_log.stores), simulator.pending_kernel_stores.load());
		printf("Simulation rate: %.2f KHz\n", simulator.current_cycle / simulation_time / 1000.0);
		printf("                            \n");
		printf("DRAM Read: %8.1f GB/s  (%.2f%%)\n", (float)dram_delta_log.bytes_read / delta_ns, 100.0f * dram_delta_log.bytes_read / delta / peak_dram_bandwidth);
		printf(" L2$ Read: %8.1f B/clk (%.2f%%)\n", (float)l2_delta_log.bytes_read / delta, 100.0f * l2_delta_log.bytes_read / delta / peak_l2_bandwidth);
		printf("L1d$ Read: %8.1f B/clk (%.2f%%)\n", (float)l1d_delta_log.bytes_read / delta, 100.0 * l1d_delta_log.bytes_read / delta / peak_l1d_bandwidth);
		printf("                            \n");
		printf(" L2$ Hit/Half/Miss: %3.1f%%/%3.1f%%/%3.1f%%\n", 100.0 * l2_delta_log.hits / l2_delta_log.get_total(), 100.0 * l2_delta_log.half_misses / l2_delta_log.get_total(), 100.0 * l2_delta_log.misses / l2_delta_log.get_total());
		printf("L1d$ Hit/Half/Miss: %3.1f%%/%3.1f%%/%3.1f%%\n", 100.0 * l1d_delta_log.hits / l1d_delta_log.get_total(), 100.0 * l1d_delta_log.half_misses / l1d_delta_log.get_total(), 100.0 * l1d_delta_log.misses / l1d_delta_log.get_total());
		printf("                            \n");
		printf(" L2$ Stalls: %0.2f%%\n", 100.0 * l2_delta_log.mshr_stalls / num_partitions / l2_config.num_slices / l2_config.num_banks / delta);
		printf("L1d$ Stalls: %0.2f%%\n", 100.0 * l1d_delta_log.mshr_stalls / num_tms / l1d_config.num_banks / delta);
		printf("                            \n");
		printf("L2$  Occ: %0.2f%%\n", 100.0 * l2_delta_log.get_total() / num_partitions / l2_config.num_slices / l2_config.num_banks / delta);
		printf("L1d$ Occ: %0.2f%%\n", 100.0 * l1d_delta_log.get_total() / num_tms / l1d_config.num_banks / delta);
		printf("                            \n");
		
		tu_delta_log.print(delta, tus.size());
		fflush(stdout);
		

	};

	printf("Launching %s\n", benchmark == 1 ? "procedural render" :
		benchmark == 2 ? "procedural render -> grid barrier -> denoise" :
		(kernel_args.denoise ? "ray tracing -> grid barrier -> denoise" : "ray tracing"));
	for(auto* tp : tps) tp->set_entry_point(elf.elf_header->e_entry.u64);
	simulator.execute(delta, interval_logger);
	for(auto* tp : tps) tp_log.accumulate(tp->log);

	auto stop = std::chrono::high_resolution_clock::now();

	delta_log(dram_log, drams);
	delta_log(l2_log, l2s);

	// Host readback must include dirty L2 sectors; a barrier does not flush them.
	for(uint addr = 0; addr < (256 << 20); addr += partition_stride)
		l2s[xbar.get_partition(addr)]->direct_read(vec_mem.data() + addr, partition_stride,
			xbar.strip_partition_bits(addr), *drams[xbar.get_partition(addr)]);

	if(benchmark)
	{
		cachebench::HostBuffers expected(kernel_args.framebuffer_width, kernel_args.framebuffer_height);
		expected.reference(benchmark == 2);
		cachebench::Args actual{
			reinterpret_cast<cachebench::Vec*>(vec_mem.data()+(size_t)kernel_args.pixel_normals),
			reinterpret_cast<float*>(vec_mem.data()+(size_t)kernel_args.pixel_depth),
			reinterpret_cast<cachebench::Vec*>(vec_mem.data()+(size_t)kernel_args.pixel_albedo),
			reinterpret_cast<cachebench::Vec*>(vec_mem.data()+(size_t)kernel_args.pixel_noisy),
			kernel_args.framebuffer_width, kernel_args.framebuffer_height, kernel_args.framebuffer_size,
			reinterpret_cast<uint32_t*>(vec_mem.data()+(size_t)kernel_args.framebuffer)};
		unsigned mismatches = cachebench::compare(actual, expected.args,
			kernel_args.framebuffer_width == 32 && kernel_args.framebuffer_height == 32);
		cachebench::write_png("arches.png", actual);
		uint64_t bus_reads = 0, bus_writes = 0;
		bool bus_known = true;
		for(auto* dram : drams)
		{
			const auto [reads, writes] = dram->issued_data_bytes();
			bus_reads += reads;
			bus_writes += writes;
			bus_known &= dram->transaction_bytes != 0;
		}
		const double pixels = kernel_args.framebuffer_size;
        printf("Allocated pixel buffers: %llu bytes\n", (unsigned long long)(kernel_args.framebuffer_size *
            (sizeof(*kernel_args.pixel_normals) + sizeof(*kernel_args.pixel_depth) + sizeof(*kernel_args.pixel_albedo) + sizeof(*kernel_args.pixel_noisy) + sizeof(*kernel_args.framebuffer))));
		printf("\nCache benchmark: %u x %u, %s\n", kernel_args.framebuffer_width,
			kernel_args.framebuffer_height, benchmark == 1 ? "render" : "render + denoise");
		printf("L2 capacity: %u bytes; tiles: %u\n", l2_config.size * num_partitions, num_tms);
		printf("DRAM read payload bytes: %llu\n", (unsigned long long)dram_log.bytes_read);
		printf("DRAM write payload bytes: %llu\n", (unsigned long long)dram_log.bytes_written);
		if(bus_known)
		{
			printf("DRAM issued read bytes: %llu (%.3f bytes/pixel)\n", (unsigned long long)bus_reads, bus_reads / pixels);
			printf("DRAM issued write bytes: %llu (%.3f bytes/pixel)\n", (unsigned long long)bus_writes, bus_writes / pixels);
		}
		else printf("DRAM issued bytes: unavailable for this DRAM model\n");
		printf("L2 load requests (hit/miss/merged): %llu / %llu / %llu\n",
			(unsigned long long)l2_log.load_hits, (unsigned long long)l2_log.load_misses, (unsigned long long)l2_log.load_merged);
		printf("L2 store requests (hit/miss/merged): %llu / %llu / %llu\n",
			(unsigned long long)l2_log.store_hits, (unsigned long long)l2_log.store_misses, (unsigned long long)l2_log.store_merged);
		printf("L2 no-fill store allocations / incomplete demand fills / partial eviction fills: %llu / %llu / %llu\n",
			(unsigned long long)l2_log.store_no_fill_allocations, (unsigned long long)l2_log.incomplete_demand_fills, (unsigned long long)l2_log.partial_eviction_fills);
		printf("L2 proactive operations: %llu; proactive bytes: %llu; eviction bytes: %llu; partial cleaning fills: %llu; cleaning stalls: %llu; max dirty ways: %llu\n", l2_log.proactive_operations, l2_log.proactive_bytes, l2_log.eviction_bytes, l2_log.partial_cleaning_fills, l2_log.cleaning_stalls, l2_log.max_dirty_ways);
		printf("L2 dirty writeback bytes: %llu\n", (unsigned long long)l2_log.dirty_writeback_bytes);
		printf("Simulated cycles: %llu\n", (unsigned long long)simulator.current_cycle);
		printf("Pixel mismatches: %u\n", mismatches);
		if(mismatches) throw std::runtime_error("Cache benchmark CPU reference mismatch");
	}

	//if(serialize_l2)
	//	for(uint i = 0; i < num_partitions; ++i)
	//		l2s[i]->serialize("l2-p" + std::to_string(i) + ".bin");

	cycles_t frame_cycles = simulator.current_cycle;
	double frame_time = frame_cycles / core_clock;
	double frame_time_ns = frame_time * 1e9;
	double simulation_time = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count() / 1000.0;

	tp_log.print_profile(vec_mem.data());

	float total_power = 0.0f;
	for(auto& dram : drams)
	{
		dram->print_stats(4, frame_cycles);
		total_power += dram->total_power();
	}
	print_header("DRAM");
	delta_log(dram_log, drams);
	printf("DRAM Read: %.1f GB/s (%.2f%%)\n", (float)dram_log.bytes_read / frame_time_ns, 100.0f * dram_log.bytes_read / frame_cycles / peak_dram_bandwidth);
	dram_log.print(frame_cycles);

	print_header("L2$");
	delta_log(l2_log, l2s);
	printf(" L2$ Read: %.1f B/clk (%.2f%%)\n", (float)l2_log.bytes_read / frame_cycles, 100.0f * l2_log.bytes_read / frame_cycles / peak_l2_bandwidth);
	l2_log.print(frame_cycles);
	total_power += l2_log.print_power(l2_power_config, frame_time);

	print_header("L1d$");
	delta_log(l1d_log, l1ds);
	printf("L1d$ Read: %.1f B/clk (%.2f%%)\n", (float)l1d_log.bytes_read / frame_cycles, 100.0 * l1d_log.bytes_read / frame_cycles / peak_l1d_bandwidth);
	l1d_log.print(frame_cycles);
	total_power += l1d_log.print_power(l1d_power_config, frame_time);

	print_header("Texture Unit");
	delta_log(tu_log, tus);
	tu_log.print(frame_cycles, tus.size());

	print_header("TP");
	tp_log.print(tps.size());

	if(rtc_log.rays > 0)
	{
		print_header("RT Core");
		delta_log(rtc_log, rtcs);
		rtc_log.print(rtcs.size());
	}

	float total_energy = total_power * frame_time;

	print_header("Performance Summary");
	printf("Cycles: %lld\n", simulator.current_cycle);
	printf("Clock rate: %.0f MHz\n", core_clock / 1'000'000.0);
	printf("Frame time: %.3g ms\n", frame_time * 1000.0);
	printf("MPixels/s: %.0f\n", kernel_args.framebuffer_size / frame_time / 1'000'000.0);

	print_header("Power Summary");
	printf("Energy: %.2f mJ\n", total_power * frame_time * 1000.0);
	printf("Power: %.2f W\n", total_power);
	printf("MPixels/J: %.2f\n", kernel_args.framebuffer_size / total_energy / 1'000'000.0);

	print_header("Simulation Summary");
	printf("Simulation rate: %.2f KHz\n", simulator.current_cycle / simulation_time / 1000.0);
	printf("Simulation time: %.0f s\n", simulation_time);
	printf("MSIPS: %.2f\n", simulator.current_cycle * tps.size() / simulation_time / 1'000'000.0);

	if(!benchmark)
	{
		stbi_flip_vertically_on_write(true);
		stbi_write_png("out.png", (int)kernel_args.framebuffer_width, (int)kernel_args.framebuffer_height, 4, vec_mem.data() + (size_t)kernel_args.framebuffer, 0);
	}

	for(auto& tp : tps) delete tp;
	for(auto& sfu : sfus) delete sfu;
	for(auto& l1d : l1ds) delete l1d;
	for(auto& thread_scheduler : thread_schedulers) delete thread_scheduler;
	for(auto& rtc : rtcs) delete rtc;
	for(auto& l2 : l2s) delete l2;
	for(auto& dram : drams) delete dram;
}}}

int main(int argc, char* argv[])
{
	Arches::set_full_exe_name(argv[0]);
	Arches::SimulationConfig sim_config(argc, argv);
	Arches::TRaX::run_sim_trax(sim_config);
	return 0;
}
