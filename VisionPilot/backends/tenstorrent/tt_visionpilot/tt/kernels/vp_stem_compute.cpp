// Copyright 2026 The Autoware Contributors
// SPDX-License-Identifier: Apache-2.0

// SPDX-License-Identifier: Apache-2.0
// vp_stem (tt/fused.py), compute (TRISC):
// Per work unit u = j * OH + y (32 output pixels (y, 32*j .. 32*j+31) x 64 channels = 2 bf16
// tiles):
// 1. fast_tilize_block(cb_rm, 6, cb_x) tilizes the [32, 192] bf16 row-major staging block into 6
// bf16 tiles.
// 2. Accumulates NT bf16 weight/bias decomposition terms (default NT=3 -> bit-exact fp32 weights,
// bias & border
//    offsets without TF32 SrcA truncation) in fp32 DEST[0..1]: 6 K-tiles from cb_x + 1 border-mask
//    tile cb_m[mt].
// 3. Optional exact fp32 SFPU SiLU (silu_tile(0..1)), then packs 2 bf16 output tiles to cb_out.
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"

#include <cstdint>

constexpr uint32_t U = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t OH = get_compile_time_arg_val(3);
constexpr uint32_t NT = get_compile_time_arg_val(4);  // bf16 decomposition terms (1, 2, or 3)
constexpr uint32_t DO_SILU = get_compile_time_arg_val(5);
constexpr uint32_t cb_w = get_compile_time_arg_val(6);
constexpr uint32_t cb_m = get_compile_time_arg_val(7);
constexpr uint32_t cb_rm = get_compile_time_arg_val(8);
constexpr uint32_t cb_x = get_compile_time_arg_val(9);
constexpr uint32_t cb_out = get_compile_time_arg_val(10);

constexpr uint32_t WT = NT * 14;  // per term: (6 K-tiles + 1 bias/border tile) * 2 N-tiles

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

  compute_kernel_hw_startup(cb_rm, cb_x);
  cb_wait_front(cb_w, WT);
  cb_wait_front(cb_m, 4);

  for (uint32_t u = u0; u < u1; ++u) {
    const uint32_t j = u / OH;
    const uint32_t y = u % OH;
    const uint32_t mt = (y == 0 ? 1u : 0u) | (j == 0 ? 2u : 0u);

    pack_reconfig_data_format(cb_x);
    fast_tilize_init_with_dt(cb_rm, 6, cb_x);
    cb_wait_front(cb_rm, 6);
    cb_reserve_back(cb_x, 6);
    fast_tilize_block(cb_rm, 6, cb_x, 0, 0);
    cb_push_back(cb_x, 6);
    cb_pop_front(cb_rm, 6);
    fast_tilize_uninit(cb_rm, cb_x, 6);

    cb_wait_front(cb_x, 6);
    reconfig_data_format(cb_w, cb_x);  // matmul: in1 (cb_w) -> srcA, in0 (cb_x / cb_m) -> srcB
    matmul_block_init(cb_x, cb_w, 0, 2, 1, 6);
    tile_regs_acquire();
    for (uint32_t p = 0; p < NT; ++p) {
      const uint32_t wb = p * 14;
      for (uint32_t k = 0; k < 6; ++k) {
        matmul_block(cb_x, cb_w, k, wb + k * 2, 0, 0, 2, 1, 6);
      }
      matmul_block(cb_m, cb_w, mt, wb + 12, 0, 0, 2, 1, 6);
    }
    if constexpr (DO_SILU) {
      silu_tile_init();
      silu_tile(0);
      silu_tile(1);
    }
    tile_regs_commit();
    cb_pop_front(cb_x, 6);

    cb_reserve_back(cb_out, 2);
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile(0, cb_out);
    pack_tile(1, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 2);
  }

  cb_pop_front(cb_m, 4);
  cb_pop_front(cb_w, WT);
}
