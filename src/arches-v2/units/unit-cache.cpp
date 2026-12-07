#include "unit-cache.hpp"

namespace Arches {namespace Units {

UnitCache::UnitCache(Configuration config) :
	UnitCacheBase(config.size, config.block_size, config.associativity, config.sector_size, config.policy),
	_request_network(config.num_ports, config.num_slices * config.num_banks, config.block_size, config.crossbar_width),
	_return_network(config.num_slices * config.num_banks, config.num_ports, config.crossbar_width),
	_mem_highers(config.mem_highers),
	_level(config.level), _block_prefetch(config.block_prefetch), _num_mshr(config.num_mshr), _num_subentries(config.num_subentries), _miss_alloc(config.miss_alloc), _lazy_fetch_on_read(config.lazy_fetch_on_read)
{
	_assert(_sector_size <= MemoryRequest::MAX_SIZE);
	if(_lazy_fetch_on_read) {
		if(_level != 2 || _sector_size != 32 || _block_size / _sector_size > 4)
			throw std::runtime_error("Lazy fetch requires L2 with 32-byte sectors and at most four sectors/block");
		_valid_masks.resize(config.size / _sector_size, 0);
	}
	if(config.dirty_threshold_percent > 100 || (config.dirty_threshold_percent && _level != 2))
		throw std::runtime_error("Dirty threshold requires L2 and a percentage in 0..100");
	_dirty_way_threshold = (_associativity * config.dirty_threshold_percent + 99) / 100;
	if(_dirty_way_threshold) _store_stamps.resize(_tag_array.size(), 0);
	_slices.reserve(config.num_slices);
	for(uint i = 0; i < config.num_slices; ++i)
	{
		_slices.push_back(config);
		config.mem_higher_port += config.mem_higher_port_stride;
	}
}

bool UnitCache::_commit_l2_access(Bank& bank, const MemoryRequest& request, uint8_t* data, bool& dirty, uint32_t& valid_mask)
{
	// Hits and filled MSHRs use the same commit point. Every operation returns
	// through the interconnect; L1 consumes store acknowledgments locally.
	if(!bank.return_queue.is_write_valid()) return false;
	uint offset = _get_sector_offset(request.paddr);
	MemoryReturn ret(request, data + offset);
	switch(request.type)
	{
	case MemoryRequest::Type::LOAD:
		++log.data_array_reads;
		break;
	case MemoryRequest::Type::STORE:
		std::memcpy(data + offset, request.data, request.size);
		valid_mask |= uint32_t(((uint64_t{1} << request.size) - 1) << offset);
		ret.size = 0; // Store visibility acknowledgment to L1.
		if(request.flags.kernel_store) --simulator->pending_kernel_stores;
		dirty = true;
		++log.data_array_writes;
		break;
	case MemoryRequest::Type::AMO_ADD:
	{
		// Aligned global 64-bit fetch-add.
		if(request.size != sizeof(uint64_t) || offset % sizeof(uint64_t))
            throw std::runtime_error("Unsupported L2 atomic size/alignment");
		uint64_t next = ret.data_u64 + request.data_u64;
		std::memcpy(data + offset, &next, sizeof(next));
		dirty = true;
		++log.data_array_reads;
		++log.data_array_writes;
		break;
	}
	default:
		_assert(false);
	}
	bank.return_queue.write(ret);
	return true;
}

void UnitCache::_allocate_l2_block(paddr_t addr, Slice& slice)
{
	bool resident = false;
	if(_dirty_way_threshold)
		for(uint i = uint(_get_set_index(addr)) * _associativity; i < (uint(_get_set_index(addr)) + 1) * _associativity; ++i)
			resident |= _tag_array[i].tag == _get_tag(addr);
	Victim victim = _allocate_block(addr);
	if(_dirty_way_threshold && !resident)
		for(uint i = uint(_get_set_index(addr)) * _associativity; i < (uint(_get_set_index(addr)) + 1) * _associativity; ++i)
			if(_tag_array[i].tag == _get_tag(addr)) _store_stamps[i] = 0;
	for(uint i = 0; i < _block_size / _sector_size; ++i)
	{
		if(!(victim.dirty & (1u << i))) continue;
		MemoryRequest writeback;
		writeback.type = MemoryRequest::Type::STORE;
		writeback.flags.writeback = true;
		writeback.paddr = victim.addr + i * _sector_size;
		writeback.size = _sector_size;
		writeback.port = slice.mem_higher_port;
		// Copy before the cache slot is reused; Victim.data aliases the data array.
		std::memcpy(writeback.data, victim.data + i * _sector_size, _sector_size);
		_assert(_writebacks.insert(writeback.paddr).second);
		if(_lazy_fetch_on_read && victim.valid_masks[i] != ~0u) {
			_partial_writebacks.emplace(writeback.paddr, PartialWriteback{writeback, victim.valid_masks[i]});
			MemoryRequest fill = writeback;
			fill.type = MemoryRequest::Type::LOAD;
			slice.mem_higher_request_queue.push(fill);
			++log.partial_eviction_fills;
		} else slice.mem_higher_request_queue.push(writeback);
		++log.dirty_writeback_sectors;
		log.dirty_writeback_bytes += _sector_size;
		log.eviction_bytes += _sector_size;
	}
}

bool UnitCache::_accept_l2_request(Slice& slice, Bank& bank, const MemoryRequest& request)
{
	_assert(request.type == MemoryRequest::Type::LOAD || request.type == MemoryRequest::Type::STORE ||
		request.type == MemoryRequest::Type::AMO_ADD);
	paddr_t addr = _get_sector_addr(request.paddr);
	uint offset = _get_sector_offset(request.paddr);
	_assert(offset + request.size <= _sector_size); // Current ISA uses aligned scalar accesses.
	if(_writebacks.count(addr)) { if(_cleaning.count(addr)) ++log.cleaning_stalls; return false; }
	if(request.type != MemoryRequest::Type::LOAD)
		for(const auto& pending : _cleaning)
			if(_get_block_addr(pending.first) == _get_block_addr(addr)) { ++log.cleaning_stalls; return false; }
	auto it = slice.mshrs.find(addr);
	if(it != slice.mshrs.end())
	{
		if(it->second.subentries.size() == _num_subentries) return false;
		it->second.subentries.push(request);
		++log.half_misses;
		
		{
			if(request.type == MemoryRequest::Type::LOAD) ++log.load_merged;
			else if(request.type == MemoryRequest::Type::STORE) ++log.store_merged;
		}
		return true;
	}

	uint8_t* data = _read_sector(addr);
	++log.tag_array_access;
	uint32_t mask = data ? _sector_mask(data) : 0;
	if(data && (request.type == MemoryRequest::Type::STORE || mask == ~0u))
	{
		uint8_t updated[CACHE_SECTOR_SIZE];
		std::memcpy(updated, data, _sector_size);
		bool dirty = false;
		if(!_commit_l2_access(bank, request, updated, dirty, mask)) return false;
		if(dirty) { _write_sector(addr, updated, true, mask); _dirty_resident(addr, ++_store_clock); }
		++log.hits;
		
		{
			if(request.type == MemoryRequest::Type::LOAD) ++log.load_hits;
			else if(request.type == MemoryRequest::Type::STORE) ++log.store_hits;
		}
		return true;
	}
	if(slice.mshrs.size() >= _num_mshr) return false;
	MSHR& mshr = slice.mshrs[addr];
	mshr.subentries.push(request);
	if(data) {
		std::memcpy(mshr.data, data, _sector_size);
		mshr.valid_mask = mask;
		if(_dirty_way_threshold) mshr.store_stamp = _store_stamps[(data - _data_array.data()) / _block_size];
		mshr.dirty = _take_sector(data); // MSHR becomes the only authoritative copy.
	}
	if(request.type == MemoryRequest::Type::STORE && (_lazy_fetch_on_read || request.size == _sector_size))
		++log.store_no_fill_allocations;
	else _request_l2_fill(slice, addr, mshr);
	++log.misses;
	
	{
		if(request.type == MemoryRequest::Type::LOAD) ++log.load_misses;
		else if(request.type == MemoryRequest::Type::STORE) ++log.store_misses;
	}
	// L2 allocates on fill so dirty victims are never discarded by miss allocation.
	// Speculative siblings use the same MSHRs and cannot overwrite a resident sector.
	if(_block_prefetch)
		for(uint i = 0; i < _block_size; i += _sector_size)
		{
			paddr_t sibling = _get_block_addr(addr) + i;
			if(slice.mshrs.size() >= _num_mshr) break;
			if(slice.mshrs.count(sibling) || _writebacks.count(sibling) || _read_sector(sibling)) continue;
			auto& prefetch = slice.mshrs[sibling];
			_request_l2_fill(slice, sibling, prefetch);
		}
	return true;
}

void UnitCache::_request_l2_fill(Slice& slice, paddr_t addr, MSHR& mshr)
{
	_assert(!mshr.fill_pending);
	MemoryRequest fill;
	fill.type = MemoryRequest::Type::LOAD;
	fill.paddr = addr;
	fill.size = _sector_size;
	fill.port = slice.mem_higher_port;
	slice.mem_higher_request_queue.push(fill);
	mshr.fill_pending = true;
	if(mshr.valid_mask != 0 && mshr.valid_mask != ~0u) ++log.incomplete_demand_fills;
}

void UnitCache::_replay_l2_mshrs(Slice& slice)
{
	for(auto it = slice.mshrs.begin(); it != slice.mshrs.end(); ++it)
	{
		MSHR& mshr = it->second;
		if(mshr.fill_pending) continue;
		if(!mshr.subentries.empty())
		{
			const MemoryRequest& request = mshr.subentries.front();
			if(request.type != MemoryRequest::Type::STORE && mshr.valid_mask != ~0u) {
				_request_l2_fill(slice, it->first, mshr);
				continue;
			}
			Bank& bank = slice.banks[_get_bank(request.paddr)];
			if(!_commit_l2_access(bank, request, mshr.data, mshr.dirty, mshr.valid_mask)) continue;
			if(request.type != MemoryRequest::Type::LOAD) mshr.store_stamp = ++_store_clock;
			mshr.subentries.pop();
		}
		// Bound outstanding evictions. Keep the authoritative sector in the MSHR
		// under backpressure; requests to it still join this ordered queue.
		if(mshr.subentries.empty() && _writebacks.size() + _block_size / _sector_size <= _num_mshr * (_block_size / _sector_size))
		{
			// Conservatively stall allocation in a cleaning set; retain the existing
			// replacement policy and never reuse a slot before its acknowledgment.
			if(_cleaning_set(it->first)) { ++log.cleaning_stalls; continue; }
			_allocate_l2_block(it->first, slice);
			_write_sector(it->first, mshr.data, mshr.dirty, mshr.valid_mask);
			if(mshr.dirty) _dirty_resident(it->first, mshr.store_stamp);
			slice.mshrs.erase(it);
		}
		break; // One sector replay per slice per cycle.
	}
}

bool UnitCache::_cleaning_set(paddr_t addr) const
{
	for(const auto& entry : _cleaning)
		if(entry.first / _block_size % _sets == addr / _block_size % _sets) return true;
	return false;
}

void UnitCache::_dirty_resident(paddr_t addr, uint64_t stamp)
{
	if(!_dirty_way_threshold) return;
	uint set = uint(_get_set_index(addr));
	uint dirty = 0;
	for(uint way = 0; way < _associativity; ++way) {
		uint index = set * _associativity + way;
		dirty += _tag_array[index].dirty != 0;
		if(_tag_array[index].tag == _get_tag(addr))
			_store_stamps[index] = std::max(_store_stamps[index], stamp); // Sibling MSHRs may install out of order.
	}
	log.max_dirty_ways = std::max(log.max_dirty_ways, uint64_t(dirty));
	_dirty_sets.insert(set);
}

void UnitCache::_clean_set()
{
	if(_dirty_sets.empty()) return;
	auto retry = _dirty_sets.lower_bound(_clean_cursor);
	if(retry == _dirty_sets.end()) retry = _dirty_sets.begin();
	uint set = *retry;
	_clean_cursor = set + 1;
	_dirty_sets.erase(retry);
	uint dirty = 0, pending = 0, candidate = uint(-1);
	for(uint way = 0; way < _associativity; ++way) {
		uint index = set * _associativity + way;
		const auto& tag = _tag_array[index];
		if(!tag.dirty) continue;
		++dirty;
		paddr_t addr = _get_block_addr(tag.tag, set);
		bool cleaning = false, active = false;
		for(uint offset = 0; offset < _block_size; offset += _sector_size) {
			cleaning |= _cleaning.count(addr + offset) != 0;
			for(const auto& slice : _slices) active |= slice.mshrs.count(addr + offset) != 0;
		}
		if(cleaning) { ++pending; continue; }
		if(!active && (candidate == uint(-1) || _store_stamps[index] < _store_stamps[candidate])) candidate = index;
	}
	log.max_dirty_ways = std::max(log.max_dirty_ways, uint64_t(dirty));
	if(dirty - pending < _dirty_way_threshold) return;
	_dirty_sets.insert(set);
	if(candidate == uint(-1) || _writebacks.size() + _block_size / _sector_size > _num_mshr * (_block_size / _sector_size)) {
		++log.cleaning_stalls;
		return;
	}
	auto& tag = _tag_array[candidate];
	paddr_t addr = _get_block_addr(tag.tag, set);
	// Same slice selection as the request crossbar (block-interleaved banks).
	auto& slice = _slices[(addr / _block_size / _slices[0].banks.size()) % _slices.size()];
	++log.proactive_operations;
	for(uint sector = 0; sector < _block_size / _sector_size; ++sector) {
		if(!(tag.dirty & (1u << sector))) continue;
		MemoryRequest request;
		request.type = MemoryRequest::Type::STORE;
		request.flags.writeback = true;
		request.paddr = addr + sector * _sector_size;
		request.size = _sector_size;
		request.port = slice.mem_higher_port;
		uint8_t* data = _data_array.data() + candidate * _block_size + sector * _sector_size;
		std::memcpy(request.data, data, _sector_size);
		_writebacks.insert(request.paddr);
		_cleaning.emplace(request.paddr, data);
		uint32_t mask = _sector_mask(data);
		if(mask != ~0u) {
			_partial_writebacks.emplace(request.paddr, PartialWriteback{request, mask});
			request.type = MemoryRequest::Type::LOAD;
			++log.partial_cleaning_fills;
		}
		slice.mem_higher_request_queue.push(request);
		++log.dirty_writeback_sectors;
		log.dirty_writeback_bytes += _sector_size;
		log.proactive_bytes += _sector_size;
	}
}

void UnitCache::direct_read(uint8_t* data, uint size, paddr_t addr, const UnitMainMemoryBase& memory)
{
	_assert(_level == 2 && !_busy);
	memory.direct_read(data, size, addr);
	for(uint offset = 0; offset < size;)
	{
		uint sector_offset = _get_sector_offset(addr + offset);
		uint count = std::min(size - offset, _sector_size - sector_offset);
		if(uint8_t* cached = _read_sector(_get_sector_addr(addr + offset)))
			for(uint i = 0; i < count; ++i)
				if(_valid_masks.empty() || (_sector_mask(cached) & (1u << (sector_offset + i))))
					data[offset + i] = cached[sector_offset + i];
		offset += count;
	}
}

UnitCache::Slice::Slice(Configuration config) :
	miss_network(config.num_banks, 1, config.num_banks, 1)
{
	mem_higher_port = config.mem_higher_port;

	banks.reserve(config.num_banks);
	for(uint i = 0; i < config.num_banks; ++i)
		banks.push_back(config);
}

UnitCache::Bank::Bank(Configuration config) :
	request_pipline(config.latency), return_pipline(1), return_queue(config.return_queue_size) {}

UnitCache::~UnitCache()
{

}

void UnitCache::_recive_return()
{
	for(uint s = 0; s < _slices.size(); ++s)
	{ 
		Slice& slice = _slices[s];
		for(UnitMemoryBase* mem_higher : _mem_highers)
		{
			if(mem_higher->return_port_read_valid(slice.mem_higher_port))
			{
				MemoryReturn ret = mem_higher->peek_return(slice.mem_higher_port);
				if(ret.flags.writeback)
				{
					if(ret.type == MemoryRequest::Type::LOAD) {
						auto victim = _partial_writebacks.find(ret.paddr);
						_assert(victim != _partial_writebacks.end());
						for(uint i = 0; i < _sector_size; ++i)
							if(!(victim->second.valid_mask & (1u << i))) victim->second.request.data[i] = ret.data[i];
						if(_cleaning.count(ret.paddr))
							_write_sector(ret.paddr, victim->second.request.data, true, ~0u);
						slice.mem_higher_request_queue.push(victim->second.request);
						_partial_writebacks.erase(victim);
						mem_higher->read_return(slice.mem_higher_port);
						continue;
					}
					auto cleaning = _cleaning.find(ret.paddr);
					if(cleaning != _cleaning.end()) {
						uint index = uint(cleaning->second - _data_array.data()) / _block_size;
						_tag_array[index].dirty &= ~(1u << _get_sector_index(ret.paddr));
						_cleaning.erase(cleaning);
						_dirty_sets.insert(uint(_get_set_index(ret.paddr)));
					}
					_assert(_level == 2 && _writebacks.erase(ret.paddr) == 1);
					mem_higher->read_return(slice.mem_higher_port);
					continue;
				}
				if(ret.type == MemoryRequest::Type::STORE)
				{
					_assert(_level == 1 && _pending_stores.load() > 0);
					mem_higher->read_return(slice.mem_higher_port);
					--_pending_requests;
					--_pending_stores;
					continue;
				}
				bool cached = !(ret.flags.omit_cache & (0x1 << _level));
				if(cached)
				{
					paddr_t sector_addr = _get_sector_addr(ret.paddr);
					MSHR& mshr = slice.mshrs[sector_addr];
					uint b = _get_bank(ret.paddr);
					Bank& bank = slice.banks[b];
					if(_level == 2)
					{
						// Consume once. Replaying from this buffer prevents an old fill
						// from overwriting stores merged while consumers are stalled.
						for(uint i = 0; i < _sector_size; ++i)
							if(!(mshr.valid_mask & (1u << i))) mshr.data[i] = ret.data[i];
						mshr.valid_mask = ~0u;
						mshr.fill_pending = false;
						mem_higher->read_return(slice.mem_higher_port);
						continue;
					}

					if(!_miss_alloc) _allocate_block(sector_addr);
					_write_sector(sector_addr, ret.data, false);

					//fill a subentry and queue for return
					if(bank.return_pipline.is_write_valid() && !mshr.subentries.empty())
					{
						MemoryRequest& sube_req = mshr.subentries.front();
						uint sector_offset = _get_sector_offset(sube_req.paddr);
						bank.return_pipline.write(MemoryReturn(sube_req, ret.data + sector_offset));
						mshr.subentries.pop();
					}

					if(mshr.subentries.empty())
					{
						mem_higher->read_return(slice.mem_higher_port);
						slice.mshrs.erase(sector_addr); //free mshr
					}
				}
				else
				{
					uint b = _get_bank(ret.paddr);
					Bank& bank = slice.banks[b];
					if(bank.return_pipline.is_write_valid())
					{
						uint i = s * slice.banks.size() + b;
						ret.port = ret.dst.pop(8);
						bank.return_pipline.write(ret);
						mem_higher->read_return(slice.mem_higher_port);
					}
				}
			}
		}
		if(_level == 2) _replay_l2_mshrs(slice);
	}
}

void UnitCache::_recive_request()
{
	for(uint s = 0; s < _slices.size(); ++s)
	{
		Slice& slice = _slices[s];
		for(uint b = 0; b < slice.banks.size(); ++b)
		{
			Bank& bank = slice.banks[b];
			if(!bank.request_pipline.is_read_valid()) continue;
			if(!bank.return_queue.is_write_valid() || !slice.miss_network.is_write_valid(b))
			{
				log.mshr_stalls++;
				continue;
			}

			MemoryRequest request = bank.request_pipline.peek();
			paddr_t sector_addr = _get_sector_addr(request.paddr);
			paddr_t sector_offset = _get_sector_offset(request.paddr);
			uint8_t sector_index = _get_sector_index(request.paddr);

			bool cached = !(request.flags.omit_cache & (0x1 << _level));
			if(_level == 2)
			{
				// All global traffic reaching L2 participates in its coherence order.
				_assert(cached);
				if(!_accept_l2_request(slice, bank, request)) { ++log.mshr_stalls; continue; }
			}
			else if(!cached)
			{
				//Forward request
				request.dst.push(request.port, 8);
				request.port = slice.mem_higher_port;
				slice.mem_higher_request_queue.push(request);
				log.uncached_requests++;
			}
			else if(request.type == MemoryRequest::Type::LOAD)
			{
				//check data array
				uint8_t* sector_data = _read_sector(sector_addr);
				log.tag_array_access++;

				if(sector_data)
				{
					//Hit: fill request and insert into return queue
					bank.return_queue.write(MemoryReturn(request, sector_data + sector_offset));
					log.data_array_reads++;
					log.hits++;
				}
				else
				{
					//Miss: allocate a block and insert into miss queue
					if(_miss_alloc) _allocate_block(sector_addr);
					slice.miss_network.write(request, b);
				}
			}
			else _assert(false);

			//pop the request
			bank.request_pipline.read();
		}

		//Proccess misses
		slice.miss_network.clock();
		if(!slice.miss_network.is_read_valid(0)) continue;
		const MemoryRequest& miss = slice.miss_network.peek(0);

		//Try to fetch an mshr for the line or allocate a new mshr for the line
		bool request_sector = false;
		paddr_t sector_addr = _get_sector_addr(miss.paddr);
		if(slice.mshrs.find(sector_addr) == slice.mshrs.end())
		{
			//Didn't find mshr. Try to allocate one
			if(slice.mshrs.size() < _num_mshr) 
				MSHR& mshr = slice.mshrs[sector_addr]; //Allocated a new MSHR
			else continue; //Out of MSHRs
			request_sector = true;
		}

		MSHR& mshr = slice.mshrs[sector_addr];
		if(mshr.subentries.size() < _num_subentries)
		{
			mshr.subentries.push(miss);
			slice.miss_network.read(0);
			if(request_sector)
			{
				MemoryRequest mshr_fill_req;
				mshr_fill_req.type = MemoryRequest::Type::LOAD;
				mshr_fill_req.paddr = sector_addr;
				mshr_fill_req.size = _sector_size;
				mshr_fill_req.port = slice.mem_higher_port;
				slice.mem_higher_request_queue.push(mshr_fill_req);
				log.misses++;
			}
			else log.half_misses++;
		}

		if(_block_prefetch && _invalidation_requested.load() == _invalidation_completed.load())
		{
			paddr_t block_address = _get_block_addr(sector_addr);
			for(uint i = 0; i < _block_size; i += _sector_size)
			{
				sector_addr = block_address + i;
				if(slice.mshrs.find(sector_addr) == slice.mshrs.end())
				{
					slice.mshrs.insert({sector_addr, MSHR()});
					MemoryRequest mshr_fill_req;
					mshr_fill_req.type = MemoryRequest::Type::LOAD;
					mshr_fill_req.paddr = sector_addr;
					mshr_fill_req.size = _sector_size;
					mshr_fill_req.port = slice.mem_higher_port;
					slice.mem_higher_request_queue.push(mshr_fill_req);
				}
			}
		}
	}
}

void UnitCache::_send_request()
{
	for(uint s = 0; s < _slices.size(); ++s)
	{
		Slice& slice = _slices[s];
		if(slice.mem_higher_request_queue.empty()) continue;

		const MemoryRequest& request = slice.mem_higher_request_queue.front();
		UnitMemoryBase* mem_higher = _get_mem_higher(request.paddr);

		_assert(request.port == slice.mem_higher_port);
		if(!mem_higher->request_port_write_valid(request.port)) continue;

		mem_higher->write_request(request);
		slice.mem_higher_request_queue.pop();
	}
}

void UnitCache::clock_rise()
{
	_request_network.clock();

	for(uint s = 0; s < _slices.size(); ++s)
	{
		Slice& slice = _slices[s];
		for(uint b = 0; b < slice.banks.size(); ++b)
		{
			Bank& bank = slice.banks[b];
			uint port = s * slice.banks.size() + b;

			if(_request_network.is_read_valid(port) && bank.request_pipline.is_write_valid())
				bank.request_pipline.write(_request_network.read(port));
			bank.request_pipline.clock();
		}
	}

	_recive_return();
	_recive_request();
	_clean_set();
	_process_barrier_invalidation();
	_update_busy();
}

void UnitCache::_update_busy()
{
	// Kernel stores can finish before eviction traffic. Keep clocks running until
	// all cache requests/fills/writebacks drain, even after the final TP exits.
	bool busy = _pending_requests.load() != 0 || !_writebacks.empty() || !_dirty_sets.empty();
	for(const auto& slice : _slices)
		busy |= !slice.mshrs.empty() || !slice.mem_higher_request_queue.empty();
	if(busy != _busy)
	{
		if(busy) ++simulator->units_executing;
		else --simulator->units_executing;
		_busy = busy;
	}
}

void UnitCache::_process_barrier_invalidation()
{
	uint64_t epoch = _invalidation_requested.load();
	if(epoch == _invalidation_completed.load() || _pending_requests.load() != 0) return;
	for(const auto& slice : _slices)
		if(!slice.mshrs.empty() || !slice.mem_higher_request_queue.empty()) return;

	for(auto& tag : _tag_array)
	{
		// Both barrier scopes discard all modeled L1 global data, not just addresses
		// written this phase. There is no per-address stale/shared classification.
		_assert(_level == 1 && tag.dirty == 0); // Global stores bypass L1; stacks live in the TP.
		tag.valid = 0;
	}
	_invalidation_completed.store(epoch);
}

void UnitCache::clock_fall()
{
	_send_request();

	for(uint s = 0; s < _slices.size(); ++s)
	{
		Slice& slice = _slices[s];
		for(uint b = 0; b < slice.banks.size(); ++b)
		{
			Bank& bank = slice.banks[b];
			uint port = s * slice.banks.size() + b;

			if(bank.return_pipline.is_write_valid() && bank.return_queue.is_read_valid())
				bank.return_pipline.write(bank.return_queue.read());

			bank.return_pipline.clock();
			if(bank.return_pipline.is_read_valid() && _return_network.is_write_valid(port))
			{
				log.bytes_read += bank.return_pipline.peek().size;
				_return_network.write(bank.return_pipline.read(), port);
			}
		}
	}

	_return_network.clock();
}

bool UnitCache::request_port_write_valid(uint port_index)
{
	return _invalidation_requested.load() == _invalidation_completed.load() && _request_network.is_write_valid(port_index);
}

void UnitCache::write_request(const MemoryRequest& request)
{
	++_pending_requests;
	if(_level == 1 && request.type == MemoryRequest::Type::STORE) ++_pending_stores;
	_request_network.write(request, request.port);
}

bool UnitCache::return_port_read_valid(uint port_index)
{
	return _return_network.is_read_valid(port_index);
}

const MemoryReturn& UnitCache::peek_return(uint port_index)
{
	return _return_network.peek(port_index);
}

const MemoryReturn UnitCache::read_return(uint port_index)
{
	--_pending_requests;
	return _return_network.read(port_index);
}

}}
