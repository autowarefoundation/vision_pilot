// Copyright 2026 The Autoware Contributors
// SPDX-License-Identifier: Apache-2.0

// SPDX-License-Identifier: Apache-2.0
// vp_stem (tt/fused.py), writer (BRISC):
// Per work unit u = j * OH + y, writes the 2 bf16 output tiles (channels 0..31 and 32..63) to DRAM
// [1, 1, OH * OW, 64] bf16 TILE at pages (y * CT + j) * 2 + {0, 1}.
#include "api/dataflow/dataflow_api.h"

#include <stdint.h>

constexpr uint32_t U = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t OH = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);
constexpr uint32_t cb_out = get_compile_time_arg_val(5);
constexpr auto o_args = TensorAccessorArgs<6>();

constexpr uint32_t TB16 = 2048;

void kernel_main()
{
  const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
  if (ci >= NC) {
    return;
  }
  const uint32_t u0 = ci * U / NC;
  const uint32_t u1 = (ci + 1) * U / NC;
  if (u0 >= u1) {
    return;
  }

  const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), TB16);
  for (uint32_t u = u0; u < u1; ++u) {
    const uint32_t j = u / OH;
    const uint32_t y = u % OH;
    const uint32_t tr = y * CT + j;
    cb_wait_front(cb_out, 2);
    const uint32_t rb = get_read_ptr(cb_out);
    noc_async_write(rb, o_acc.get_noc_addr(tr * 2), TB16);
    noc_async_write(rb + TB16, o_acc.get_noc_addr(tr * 2 + 1), TB16);
    noc_async_writes_flushed();
    cb_pop_front(cb_out, 2);
  }
  noc_async_write_barrier();
}
