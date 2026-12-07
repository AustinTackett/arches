#pragma once 
#include "stdafx.hpp"

#include "util/arbitration.hpp"
#include "unit-cache-base.hpp"

namespace Arches {
namespace Units {

class UnitCache : public UnitCacheBase
{
public:
	struct Configuration
	{
		uint level{0};
		
		bool lazy_fetch_on_read{false};
		uint dirty_threshold_percent{0};
		bool miss_alloc{false}; // L1 placement policy; write-back L2 always allocates on fill.
		bool block_prefetch{false};
		UnitCacheBase::Policy policy{UnitCacheBase::Policy::LRU};

		uint size{1024};
		uint block_size{CACHE_BLOCK_SIZE};
		uint sector_size{CACHE_SECTOR_SIZE};
		uint associativity{1};

		uint num_mshr{1};
		uint num_subentries{1};
		uint return_queue_size{32};
		uint latency{1};

		uint num_ports{1};
		uint crossbar_width{1};
		uint num_slices{1};
		uint num_banks{1};


		uint64_t slice_select_mask;
		uint64_t bank_select_mask;

		std::vector<UnitMemoryBase*> mem_highers{nullptr};
		uint                         mem_higher_port{0};
		uint                         mem_higher_port_stride{1};
	};

	struct PowerConfig
	{
		//Energy is joules, power in watts
		float tag_energy{0.0f};
		float read_energy{0.0f};
		float write_energy{0.0f};
		float leakage_power{0.0f};
	};

	UnitCache(Configuration config);
	virtual ~UnitCache();

	void clock_rise() override;
	void clock_fall() override;
	void reset() override
	{
		_invalidation_requested.store(0);
		_invalidation_completed.store(0);
	}

	bool request_port_write_valid(uint port_index) override;
	void write_request(const MemoryRequest& request) override;

	bool return_port_read_valid(uint port_index) override;
	const MemoryReturn& peek_return(uint port_index) override;
	const MemoryReturn read_return(uint port_index) override;

	// L1 only: stop speculation, drain demand requests and fills, discard clean
	// global copies, then acknowledge. L2 retains the authoritative dirty data.
	void request_barrier_invalidation(uint64_t epoch) { _assert(_level == 1); _invalidation_requested.store(epoch); }
	bool barrier_invalidation_done(uint64_t epoch) const { return _invalidation_completed.load() == epoch; }
	// Sample on clock fall, after L2 acknowledgments were consumed on rise.
	bool stores_drained() const { return _pending_stores.load() == 0; }
	// Untimed host readback after simulation: overlay resident L2 data on DRAM.
	void direct_read(uint8_t* data, uint size, paddr_t addr, const UnitMainMemoryBase& memory);


protected:
	std::atomic_uint _pending_requests{0};
	std::atomic_uint _pending_stores{0}; // L1 stores awaiting visibility acknowledgments from L2.
	std::atomic<uint64_t> _invalidation_requested{0};
	std::atomic<uint64_t> _invalidation_completed{0};
	void _process_barrier_invalidation();
	bool _busy{false};
	void _update_busy();

	struct Bank
	{
		//request path (per bank)
		FIFO<MemoryReturn> return_queue;
		LatencyFIFO<MemoryRequest> request_pipline;
		LatencyFIFO<MemoryReturn> return_pipline;
		Bank(Configuration config);
	};

	struct MSHR //Miss Status Handling Register
	{
		std::queue<MemoryRequest> subentries;
		// L2 retains the fill here while replaying loads/stores in sector order.
		uint8_t data[CACHE_SECTOR_SIZE]{};
		uint32_t valid_mask{0};
		bool fill_pending{false}, dirty{false};
		uint64_t store_stamp{0};
		MSHR() = default;
	};

	struct Slice
	{
		std::vector<Bank> banks;

		//miss path (per partition)
		Cascade<MemoryRequest> miss_network;
		std::map<paddr_t, MSHR> mshrs;

		std::queue<MemoryRequest> mem_higher_request_queue;
		uint mem_higher_port;

		Slice(Configuration config);
	};

	std::vector<UnitMemoryBase*> _mem_highers;
	RequestCrossBar _request_network;

	std::vector<Slice> _slices;
	ReturnCrossBar _return_network;

	uint _level;
	uint _num_mshr;
	uint _num_subentries;
	bool _block_prefetch;
	bool _miss_alloc;
	bool _lazy_fetch_on_read;
	uint _dirty_way_threshold{0}, _clean_cursor{0};
	uint64_t _store_clock{0};
	std::vector<uint64_t> _store_stamps;
	std::set<uint> _dirty_sets; // At most one retry per set; visit one per cycle.
	std::map<paddr_t, uint8_t*> _cleaning;
	void _dirty_resident(paddr_t addr, uint64_t stamp);
	void _clean_set();
	bool _cleaning_set(paddr_t addr) const;


	uint _get_bank(paddr_t addr)
	{
		return (addr / _block_size) % _slices[0].banks.size();
	}

	void _recive_return();
	void _recive_request();
	void _send_request();
	bool _accept_l2_request(Slice& slice, Bank& bank, const MemoryRequest& request);
	void _replay_l2_mshrs(Slice& slice);
	bool _commit_l2_access(Bank& bank, const MemoryRequest& request, uint8_t* data, bool& dirty, uint32_t& valid_mask);
	void _allocate_l2_block(paddr_t addr, Slice& slice);
	void _request_l2_fill(Slice& slice, paddr_t addr, MSHR& mshr);
	struct PartialWriteback { MemoryRequest request; uint32_t valid_mask; };
	std::map<paddr_t, PartialWriteback> _partial_writebacks;
	std::set<paddr_t> _writebacks; // Block re-fetch until DRAM acknowledges the victim.

	virtual UnitMemoryBase* _get_mem_higher(paddr_t addr) { return _mem_highers[0]; }

public:
	class Log
	{
	public:
		const static uint NUM_COUNTERS = 26;
		union
		{
			struct
			{
				uint64_t hits;
				uint64_t misses;
				uint64_t half_misses;
				uint64_t uncached_requests;
				uint64_t mshr_stalls;
				uint64_t bytes_read;
				uint64_t tag_array_access;
				uint64_t data_array_reads;
				uint64_t data_array_writes;
				uint64_t load_hits, load_misses, load_merged;
				uint64_t store_hits, store_misses, store_merged;
				uint64_t dirty_writeback_sectors, dirty_writeback_bytes;
				uint64_t store_no_fill_allocations, incomplete_demand_fills, partial_eviction_fills;
				uint64_t proactive_operations, proactive_bytes, eviction_bytes, partial_cleaning_fills, cleaning_stalls, max_dirty_ways;
			};
			uint64_t counters[NUM_COUNTERS];
		};
		std::map<paddr_t, uint64_t> profile_counters;

	public:
		Log() { reset(); }

		void reset()
		{
			for(uint i = 0; i < NUM_COUNTERS; ++i)
				counters[i] = 0;

			profile_counters.clear();
		}

		void accumulate(const Log& other)
		{
			uint64_t maximum = std::max(max_dirty_ways, other.max_dirty_ways);
			for(uint i = 0; i < NUM_COUNTERS; ++i)
				counters[i] += other.counters[i];
			max_dirty_ways = maximum;

			for(auto& a : other.profile_counters)
				profile_counters[a.first] += a.second;
		}

		uint64_t get_total() { return hits + half_misses + misses; }
		uint64_t get_total_data_array_accesses() { return data_array_reads + data_array_writes; }

		void print(cycles_t cycles, uint units = 1)
		{
			uint64_t total = get_total();
			printf("Total: %lld\n", total / units);
			printf("Hits: %lld (%.2f%%)\n", hits / units, 100.0f * hits / total);
			printf("Half Misses: %lld (%.2f%%)\n", half_misses / units, 100.0f * half_misses / total);
			printf("Misses: %lld (%.2f%%)\n", misses / units, 100.0f * misses / total);
			printf("\n");
			printf("Uncached Requests: %lld\n", uncached_requests / units);
			printf("\n");
			printf("MSHR Stalls: %lld\n", mshr_stalls / units);
			printf("\n");
			printf("Tag Array Access: %lld\n", tag_array_access / units);
			printf("Data Array Reads: %lld\n", data_array_reads / units);
			printf("Data Array Writes: %lld\n", data_array_writes / units);
		}

		void print_short(cycles_t cycles, uint units = 1)
		{
			uint64_t total = get_total();
			printf("Hits/Half/Misses: %3.1f%%/%3.1f%%/%3.1f%%\n", 100.0 * hits / total, 100.0 * half_misses / total, 100.0 * misses / total);
		}

		float print_power(PowerConfig power_config, float time_delta, uint units = 1)
		{
			float read_energy = data_array_reads * power_config.read_energy / units;
			float write_energy = data_array_writes * power_config.write_energy / units;
			float tag_energy = tag_array_access * power_config.tag_energy / units;
			float leakage_energy = time_delta * power_config.leakage_power / units;

			float total_energy = read_energy + write_energy + tag_energy + leakage_energy;
			float total_power = total_energy / time_delta;

			printf("\n");
			printf("Total Energy: %.2f mJ\n", total_energy * 1000.0f);
			printf("Total Power: %.2f W\n", total_power);

			return total_power;
		}
	}
	log;
};

}
}
