// Copyright 2026 The Autoware Contributors
// SPDX-License-Identifier: Apache-2.0

// SPDX-License-Identifier: Apache-2.0
// ctx_mean (tt/fused.py), compute (TRISC):
// Stage 1 (all NW workers): accumulate sum_{t in [t0,t1)} cb_s @ x[t, c] in fp32 DEST[0..CT-1],
// pack fp32 to cb_part. Stage 2 (core 0 only): wait cb_gath (RN * CT fp32 tiles whose rows 0..NW-1
// hold all workers' row-0 partial sums), accumulate sum_{rt=0..RN-1} cb_one @ cb_gath[rt, c] in
// fp32 DEST[0..CT-1], pack bf16 to cb_out.
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

#include <cstdint>

constexpr uint32_t MT = get_compile_time_arg_val(0);
constexpr uint32_t CT = get_compile_time_arg_val(1);
constexpr uint32_t NW = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t RN = get_compile_time_arg_val(4);
constexpr uint32_t cb_s = get_compile_time_arg_val(5);
constexpr uint32_t cb_one = get_compile_time_arg_val(6);
constexpr uint32_t cb_x = get_compile_time_arg_val(7);
constexpr uint32_t cb_part = get_compile_time_arg_val(8);
constexpr uint32_t cb_gath = get_compile_time_arg_val(9);
constexpr uint32_t cb_out = get_compile_time_arg_val(10);

void kernel_main()
{
  const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
  if (ci >= NW) {
    return;
  }
  const uint32_t t0 = ci * MT / NW;
  const uint32_t t1 = (ci + 1) * MT / NW;

  compute_kernel_hw_startup(cb_s, cb_x, cb_part);
  reconfig_data_format(cb_x, cb_s);
  pack_reconfig_data_format(cb_part);
  matmul_init(cb_s, cb_x);

  cb_wait_front(cb_s, 1);
  tile_regs_acquire();
  for (uint32_t t = t0; t < t1; ++t) {
    cb_wait_front(cb_x, CT);
    for (uint32_t c = 0; c < CT; ++c) {
      matmul_tiles(cb_s, cb_x, 0, c, c);
    }
    cb_pop_front(cb_x, CT);
  }
  tile_regs_commit();
  cb_reserve_back(cb_part, CT);
  tile_regs_wait();
  for (uint32_t c = 0; c < CT; ++c) {
    pack_tile(c, cb_part);
  }
  tile_regs_release();
  cb_push_back(cb_part, CT);
  cb_pop_front(cb_s, 1);

  if (ci == 0) {
    cb_wait_front(cb_one, 1);
    cb_wait_front(cb_gath, RN * CT);
    reconfig_data_format(cb_gath, cb_one);
    matmul_init(cb_one, cb_gath);
    pack_reconfig_data_format(cb_out);

    tile_regs_acquire();
    for (uint32_t rt = 0; rt < RN; ++rt) {
      for (uint32_t c = 0; c < CT; ++c) {
        matmul_tiles(cb_one, cb_gath, 0, rt * CT + c, c);
      }
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, CT);
    tile_regs_wait();
    for (uint32_t c = 0; c < CT; ++c) {
      pack_tile(c, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, CT);
    cb_pop_front(cb_gath, RN * CT);
    cb_pop_front(cb_one, 1);
  }
}
