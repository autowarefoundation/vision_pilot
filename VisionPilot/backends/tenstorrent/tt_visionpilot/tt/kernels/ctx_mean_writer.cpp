// Copyright 2026 The Autoware Contributors
// SPDX-License-Identifier: Apache-2.0

// SPDX-License-Identifier: Apache-2.0
// ctx_mean (tt/fused.py), writer (BRISC):
// Each worker ci writes row 0 of its CT fp32 partial tiles (2 x 64 B per tile) directly into row
// (ci % 32) of tile (ci / 32) of core 0's cb_gath, flushes writes, and increments core 0's
// semaphore. When NW == 16, worker ci also zeroes row (ci + 16) so all 32 rows of tile 0 are
// deterministically written with zero race. Core 0 waits for NW workers, pushes cb_gath to TRISC,
// waits cb_out, and writes the CT bf16 output tiles to DRAM.
#include "api/dataflow/dataflow_api.h"

#include <stdint.h>

constexpr uint32_t CT = get_compile_time_arg_val(0);
constexpr uint32_t NW = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t RN = get_compile_time_arg_val(3);
constexpr uint32_t CORE0_X = get_compile_time_arg_val(4);
constexpr uint32_t CORE0_Y = get_compile_time_arg_val(5);
constexpr uint32_t SEM_ID = get_compile_time_arg_val(6);
constexpr uint32_t cb_part = get_compile_time_arg_val(7);
constexpr uint32_t cb_gath = get_compile_time_arg_val(8);
constexpr uint32_t cb_out = get_compile_time_arg_val(9);
constexpr auto o_args = TensorAccessorArgs<10>();

constexpr uint32_t TB16 = 2048;
constexpr uint32_t TB32 = 4096;

FORCE_INLINE uint32_t f32_row_off(uint32_t row)
{
  return ((row >> 4) << 11) + ((row & 15) << 6);
}

void kernel_main()
{
  const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
  if (ci >= NW) {
    return;
  }
  const uint32_t sem_addr = get_semaphore(SEM_ID);
  const uint32_t gath_base = get_write_ptr(cb_gath);

  cb_wait_front(cb_part, CT);
  const uint32_t rb = get_read_ptr(cb_part);
  const uint32_t rt = ci >> 5;
  const uint32_t roff = f32_row_off(ci & 31);
  for (uint32_t c = 0; c < CT; ++c) {
    const uint32_t src = rb + c * TB32;
    const uint32_t dst = gath_base + (rt * CT + c) * TB32;
    noc_async_write(src, get_noc_addr(CORE0_X, CORE0_Y, dst + roff), 64);
    noc_async_write(src + 1024, get_noc_addr(CORE0_X, CORE0_Y, dst + roff + 1024), 64);
    if constexpr (NW == 16) {
      const uint32_t roff2 = f32_row_off((ci & 15) + 16);
      noc_async_write(MEM_ZEROS_BASE, get_noc_addr(CORE0_X, CORE0_Y, dst + roff2), 64);
      noc_async_write(MEM_ZEROS_BASE, get_noc_addr(CORE0_X, CORE0_Y, dst + roff2 + 1024), 64);
    }
  }
  noc_async_write_barrier();
  cb_pop_front(cb_part, CT);
  noc_semaphore_inc(get_noc_addr(CORE0_X, CORE0_Y, sem_addr), 1);
  noc_async_atomic_barrier();

  if (ci == 0) {
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB16);
    volatile tt_l1_ptr uint32_t * sem_ptr =
      reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_addr);
    cb_reserve_back(cb_gath, RN * CT);
    noc_semaphore_wait(sem_ptr, NW);
    noc_semaphore_set(sem_ptr, 0);
    cb_push_back(cb_gath, RN * CT);

    cb_wait_front(cb_out, CT);
    const uint32_t ob = get_read_ptr(cb_out);
    for (uint32_t c = 0; c < CT; ++c) {
      noc_async_write(ob + c * TB16, o_acc.get_noc_addr(c), TB16);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, CT);
  }
}
