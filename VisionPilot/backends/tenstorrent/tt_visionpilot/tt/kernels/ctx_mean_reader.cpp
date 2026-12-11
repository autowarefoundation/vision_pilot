// Copyright 2026 The Autoware Contributors
// SPDX-License-Identifier: Apache-2.0

// SPDX-License-Identifier: Apache-2.0
// ctx_mean (tt/fused.py): 120-core parallel spatial mean over [1, 1, MT*32, CT*32] bf16 TILE -> [1,
// 1, 1, CT*32] bf16 TILE. Reader (NCRISC): builds scale row tile (row 0 = 1/(MT*32), exact power of
// 2 in bf16) and on core 0 an fp32 ones row tile (row 0 = 1.0f), then streams this worker's slice
// [t0, t1) of x tile rows into cb_x.
#include "api/dataflow/dataflow_api.h"

#include <stdint.h>

constexpr uint32_t MT = get_compile_time_arg_val(0);
constexpr uint32_t CT = get_compile_time_arg_val(1);
constexpr uint32_t NW = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t SCALE_BF16 = get_compile_time_arg_val(4);  // 1 / (MT * 32) as bf16 bits
constexpr uint32_t cb_s = get_compile_time_arg_val(5);
constexpr uint32_t cb_one = get_compile_time_arg_val(6);
constexpr uint32_t cb_x = get_compile_time_arg_val(7);
constexpr auto x_args = TensorAccessorArgs<8>();

constexpr uint32_t TB16 = 2048;
constexpr uint32_t TB32 = 4096;

void kernel_main()
{
  const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
  if (ci >= NW) {
    return;
  }
  const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TB16);
  const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

  // cb_s: bf16 tile with row 0 = SCALE_BF16, rows 1..31 = 0
  cb_reserve_back(cb_s, 1);
  const uint32_t sb = get_write_ptr(cb_s);
  for (uint32_t q = 0; q < TB16; q += 512) {
    noc_async_read(zeros, sb + q, 512);
  }
  if (ci == 0) {
    // cb_one: bf16 tile with row 0 = 1.0 (0x3F80), rows 1..31 = 0
    cb_reserve_back(cb_one, 1);
    const uint32_t ob = get_write_ptr(cb_one);
    for (uint32_t q = 0; q < TB16; q += 512) {
      noc_async_read(zeros, ob + q, 512);
    }
  }
  noc_async_read_barrier();
  const uint32_t s2 = SCALE_BF16 | (SCALE_BF16 << 16);
  volatile tt_l1_ptr uint32_t * ps0 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sb);
  volatile tt_l1_ptr uint32_t * ps1 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sb + 512);
  for (uint32_t i = 0; i < 8; ++i) {
    ps0[i] = s2;
    ps1[i] = s2;
  }
  cb_push_back(cb_s, 1);
  if (ci == 0) {
    const uint32_t ob = get_write_ptr(cb_one);
    constexpr uint32_t one2 = 0x3F803F80u;
    volatile tt_l1_ptr uint32_t * po0 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(ob);
    volatile tt_l1_ptr uint32_t * po1 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(ob + 512);
    for (uint32_t i = 0; i < 8; ++i) {
      po0[i] = one2;
      po1[i] = one2;
    }
    cb_push_back(cb_one, 1);
  }

  const uint32_t t0 = ci * MT / NW;
  const uint32_t t1 = (ci + 1) * MT / NW;
  for (uint32_t t = t0; t < t1; ++t) {
    cb_reserve_back(cb_x, CT);
    const uint32_t xb = get_write_ptr(cb_x);
    for (uint32_t c = 0; c < CT; ++c) {
      noc_async_read(x_acc.get_noc_addr(t * CT + c), xb + c * TB16, TB16);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, CT);
  }
}
