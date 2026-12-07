#pragma once
#include "stdafx.hpp"
#include "unit-memory-base.hpp"
#include "unit-atomic-reg-file.hpp"
#include "unit-cache.hpp"
#include <stdexcept>

namespace Arches { namespace Units {

class UnitThreadScheduler : public UnitMemoryBase
{
public:
	// One resident thread block per tile.
	struct BarrierStatus
	{
		uint64_t generation{0}; // Local L1 maintenance epoch.
		uint arrived{0};
		uint released{0};
		bool missing_exited_thread{false};
	};

private:
	UnitAtomicRegfile* _atomic_regs;
	UnitCache& _l1;
	Cascade<MemoryRequest> _request_network;
	FIFOArray<MemoryReturn> _return_network;
	bool _current_request_valid{false};
	MemoryRequest _current_request;
	bool _stalled_for_atomic_reg{false};

	struct BarrierWaiter
	{
		bool arrived{false};
		MemoryRequest request;
	};
	std::vector<BarrierWaiter> _barrier_waiters;
	BarrierStatus _barrier;
	
	bool _invalidating{false};
	bool _releasing{false};
	std::deque<std::atomic<uint16_t>> _exited_threads;
	std::atomic<uint> _exit_version{0};
	uint _checked_exit_version{0};
	bool _check_exits{false};

	uint _num_tp;
	uint _num_threads_per_tp;
	uint _tm_index;
	uint _block_size;
	uint _current_block;
	uint _current_offset;

	void _advance_barrier()
	{
		if(_releasing || _barrier.arrived != barrier_participants()) return;
		// Local stores must reach L2 before invalidation and release.
		if(!_l1.stores_drained()) return;
		if(!_invalidating)
		{
			_l1.request_barrier_invalidation(_barrier.generation + 1);
			_invalidating = true;
		}
		else if(_l1.barrier_invalidation_done(_barrier.generation + 1)) _releasing = true;
	}

	void _release_barrier_thread()
	{
		// Releases retain priority when both responses target the same TP port.
		if(!_releasing) return;
		const auto& request = _barrier_waiters[_barrier.released].request;
		if(!_return_network.is_write_valid(request.port)) return;

		uint32_t value = 0;
		MemoryReturn ret(request, &value);
		ret.type = MemoryRequest::Type::BARRIER_RELEASE;
		_return_network.write(ret, ret.port);
		if(++_barrier.released != _barrier_waiters.size()) return;

		// Start the next local generation only after every thread was released.
		for(auto& waiter : _barrier_waiters) waiter.arrived = false;
		uint64_t next_local = _barrier.generation + 1;
		_barrier = {};
		_barrier.generation = next_local;
		_releasing = false;
		_invalidating = false;
		_check_exits = true;
	}

	void _accept_barrier_arrival()
	{
		if(_releasing) return;
		_assert(_current_request.size == sizeof(uint32_t));

		BitStack58 dst = _current_request.dst;
		uint thread = dst.pop(4);
		_assert(_current_request.port < _num_tp && thread < _num_threads_per_tp);
		auto& waiter = _barrier_waiters[_current_request.port * _num_threads_per_tp + thread];
		if(waiter.arrived) throw std::runtime_error("Duplicate block barrier arrival");
		if(!waiter.arrived)
		{
			waiter = BarrierWaiter{true, _current_request};
			++_barrier.arrived;
			_check_exits = true;
		}
		_current_request_valid = false;
	}

	void _check_barrier_exits()
	{
		// Recheck only when an arrival, exit, or generation changes.
		uint exit_version = _exit_version.load();
		if(exit_version != _checked_exit_version || _check_exits)
		{
			_barrier.missing_exited_thread = false;
			for(uint tp = 0; tp < _num_tp; ++tp)
			{
				uint16_t exited = _exited_threads[tp].load();
				if(!exited) continue;
				for(uint thread = 0; thread < _num_threads_per_tp; ++thread)
					if((exited & (1u << thread)) && !_barrier_waiters[tp * _num_threads_per_tp + thread].arrived)
						_barrier.missing_exited_thread = true;
			}
			_check_exits = false;
			_checked_exit_version = exit_version;
		}
		if(_barrier.arrived && _barrier.missing_exited_thread)
			throw std::runtime_error("Block barrier: thread exited without arriving");
	}

public:
	UnitThreadScheduler(uint num_tp, uint tm_index, UnitAtomicRegfile* atomic_regs,
	                    uint block_size, uint num_threads_per_tp, UnitCache& l1) :
		_atomic_regs(atomic_regs), _l1(l1), _request_network(num_tp, 1), _return_network(num_tp),
		_barrier_waiters(num_tp * num_threads_per_tp), _exited_threads(num_tp),
		_num_tp(num_tp), _num_threads_per_tp(num_threads_per_tp), _tm_index(tm_index),
		_block_size(block_size), _current_offset(block_size)
	{
		_assert(num_tp > 0 && num_threads_per_tp > 0 && num_threads_per_tp <= 16);
		for(auto& mask : _exited_threads) mask.store(0);
	}

	void reset() override
	{
		_barrier = {};
		for(auto& waiter : _barrier_waiters) waiter.arrived = false;
		_invalidating = false;
		_releasing = false;
		_exit_version.store(0);
		_checked_exit_version = 0;
		_check_exits = false;
		for(auto& mask : _exited_threads) mask.store(0);
	}

	void notify_thread_exit(uint tp, uint thread)
	{
		_exited_threads.at(tp).fetch_or(uint16_t(1u << thread));
		++_exit_version;
	}

	// Every configured context participates in this tile's one persistent block.
	uint barrier_participants() const { return static_cast<uint>(_barrier_waiters.size()); }

	const BarrierStatus& barrier_status() const { return _barrier; }

	void clock_rise() override
	{
		_request_network.clock();
		if(_stalled_for_atomic_reg && _atomic_regs->return_port_read_valid(_tm_index))
		{
			_current_block = _atomic_regs->read_return(_tm_index).data_u32;
			_current_offset = 0;
			_stalled_for_atomic_reg = false;
		}
		if(!_current_request_valid && _request_network.is_read_valid(0))
		{
			_current_request = _request_network.read(0);
			_current_request_valid = true;
		}
	}

	void clock_fall() override
	{
		_release_barrier_thread();
		if(_current_request_valid)
		{
			// Barrier request: keep next-generation arrivals queued until local releases finish.
			if(_current_request.type == MemoryRequest::Type::BLOCK_BARRIER)
			{
				_accept_barrier_arrival();
			}
			else if(!_stalled_for_atomic_reg)
			{
				if(_current_offset == _block_size)
				{
					// Reserve another block of work indices.
					if(_atomic_regs->request_port_write_valid(_tm_index))
					{
						MemoryRequest request;
						request.type = MemoryRequest::Type::AMO_ADD;
						request.size = sizeof(uint32_t);
						request.port = _tm_index;
						request.paddr = 0;
						request.data_u32 = _block_size;
						_atomic_regs->write_request(request);
						_stalled_for_atomic_reg = true;
					}
				}
				else if(_return_network.is_write_valid(_current_request.port))
				{
					uint32_t index = _current_block + _current_offset;
					MemoryReturn ret(_current_request, &index);
					_return_network.write(ret, ret.port);
					++_current_offset;
					_current_request_valid = false;
				}
			}
		}

		_check_barrier_exits();
		_advance_barrier();
		_return_network.clock();
	}

	bool request_port_write_valid(uint port) override { return _request_network.is_write_valid(port); }
	void write_request(const MemoryRequest& request) override { _request_network.write(request, request.port); }
	bool return_port_read_valid(uint port) override { return _return_network.is_read_valid(port); }
	const MemoryReturn& peek_return(uint port) override { return _return_network.peek(port); }
	const MemoryReturn read_return(uint port) override { return _return_network.read(port); }
};

}}
