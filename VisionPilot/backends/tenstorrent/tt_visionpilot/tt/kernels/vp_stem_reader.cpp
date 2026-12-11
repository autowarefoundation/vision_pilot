// Copyright 2026 The Autoware Contributors
// SPDX-License-Identifier: Apache-2.0

// SPDX-License-Identifier: Apache-2.0
// vp_stem (tt/fused.py), reader (NCRISC):
// 1. Startup: streams WT bf16 weight+bias tiles (bank-staggered) into cb_w, builds the 4 constant
// bf16 border-mask
//    tiles in cb_m (0=interior, 1=top y==0, 2=left x==0, 3=top-left y==0 & x==0), and builds the
//    exact 256-entry uint8 -> bf16 LUT in local SRAM.
// 2. Per contiguous column segment (j, y in [ya, yb)): reads 33 cells (1,584 B -> 1,600 B,
// 64B-aligned at both DRAM
//    offset j * 1,536 and L1 scratch) per row from [1, 1, Hc, Wp * 48] uint8 ROW_MAJOR, reusing row
//    y + 1 across consecutive units while overlapping DRAM prefetch of row y + 2 with CPU LUT
//    conversion and local L1 copies into the [32, 192] bf16 row-major staging block cb_rm (6
//    tiles).
#include "api/dataflow/dataflow_api.h"

#include <stdint.h>

constexpr uint32_t U = get_compile_time_arg_val(0);   // OH * CT work units
constexpr uint32_t NC = get_compile_time_arg_val(1);  // total compute cores
constexpr uint32_t GX = get_compile_time_arg_val(2);  // grid X
constexpr uint32_t OH = get_compile_time_arg_val(3);  // output height (H / 4)
constexpr uint32_t WT = get_compile_time_arg_val(4);  // total weight+bias tiles (NT * 14)
constexpr uint32_t cb_w = get_compile_time_arg_val(5);
constexpr uint32_t cb_m = get_compile_time_arg_val(6);
constexpr uint32_t cb_rm = get_compile_time_arg_val(7);
constexpr uint32_t cb_scr = get_compile_time_arg_val(8);
constexpr auto x_args = TensorAccessorArgs<9>();
constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

constexpr uint32_t TB16 = 2048;
constexpr uint32_t COL_STRIDE = 1536;   // 32 cells * 48 B = 24 * 64 B (always 64B-aligned)
constexpr uint32_t READ_BYTES = 1600;   // ceil64(33 * 48 = 1,584 B) = 25 * 64 B
constexpr uint32_t ROW_U8_WORDS = 396;  // 33 * 48 / 4 = 1,584 / 4 uint32 words
constexpr uint32_t BF16_STRIDE = 3200;  // ceil64(33 * 48 * 2 = 3,168 B) = 50 * 64 B

static FORCE_INLINE void u8_to_bf16_row(uint32_t src_addr, uint32_t dst_addr, const uint16_t * lut)
{
  const volatile tt_l1_ptr uint32_t * s =
    reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(src_addr);
  volatile tt_l1_ptr uint32_t * d = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(dst_addr);
  for (uint32_t i = 0; i < ROW_U8_WORDS; ++i) {
    const uint32_t w = s[i];
    const uint32_t lo =
      static_cast<uint32_t>(lut[w & 0xFFu]) | (static_cast<uint32_t>(lut[(w >> 8) & 0xFFu]) << 16);
    const uint32_t hi =
      static_cast<uint32_t>(lut[(w >> 16) & 0xFFu]) | (static_cast<uint32_t>(lut[w >> 24]) << 16);
    d[2 * i] = lo;
    d[2 * i + 1] = hi;
  }
}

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

  const auto x_acc =
    TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));  // aligned row page size
  const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), TB16);
  const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

  // 1. Load resident weight+bias tiles (bank-staggered across cores)
  cb_reserve_back(cb_w, WT);
  const uint32_t wb = get_write_ptr(cb_w);
  for (uint32_t i = 0; i < WT; ++i) {
    const uint32_t t = (i + ci) % WT;
    noc_async_read(w_acc.get_noc_addr(t), wb + t * TB16, TB16);
  }

  // 2. Zero the 4 constant border-mask tiles in cb_m (4 * 2048 = 8192 B)
  cb_reserve_back(cb_m, 4);
  const uint32_t mb = get_write_ptr(cb_m);
  for (uint32_t q = 0; q < 4 * TB16; q += 512) {
    noc_async_read(zeros, mb + q, 512);
  }

  // 3. Build exact uint8 (0..255) -> bf16 LUT in local SRAM while NOC reads are in flight
  uint16_t lut[256];
  lut[0] = 0;
  for (uint32_t v = 1; v < 256; ++v) {
    uint32_t e = 0;
    while ((1u << (e + 1)) <= v) {
      ++e;
    }
    lut[v] = static_cast<uint16_t>(((127u + e) << 7) | ((v ^ (1u << e)) << (7u - e)));
  }

  // 4. 64B-aligned L1 scratch buffers inside cb_scr (5 * 2048 = 10240 B >= 63 + 9600 B)
  cb_reserve_back(cb_scr, 5);
  const uint32_t scr_base = (get_write_ptr(cb_scr) + 63u) & ~63u;
  const uint32_t u8_buf[2] = {scr_base, scr_base + READ_BYTES};
  const uint32_t bf16_buf[2] = {scr_base + 2 * READ_BYTES, scr_base + 2 * READ_BYTES + BF16_STRIDE};

  noc_async_read_barrier();
  cb_push_back(cb_w, WT);

  // 5. Populate the 4 bf16 border-mask tiles (4-face layout: face 0 rows 0..15 at words 0..127,
  //    face 2 rows 16..31 at words 256..383; word r*8 holds (col 0, col 1), word r*8+1 holds (col
  //    2, col 3))
  constexpr uint32_t ONE_0 = 0x00003F80u;   // col0 = 1.0, col1 = 0.0
  constexpr uint32_t ONE_01 = 0x3F803F80u;  // col0 = 1.0, col1 = 1.0
  constexpr uint32_t ONE_2 = 0x00003F80u;   // col2 = 1.0, col3 = 0.0
  constexpr uint32_t ONE_3 = 0x3F800000u;   // col2 = 0.0, col3 = 1.0
  volatile tt_l1_ptr uint32_t * m0 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(mb);
  volatile tt_l1_ptr uint32_t * m1 = m0 + 512;
  volatile tt_l1_ptr uint32_t * m2 = m0 + 1024;
  volatile tt_l1_ptr uint32_t * m3 = m0 + 1536;
  for (uint32_t r = 0; r < 16; ++r) {
    m0[r * 8] = ONE_0;
    m0[256 + r * 8] = ONE_0;
    m1[r * 8] = ONE_01;
    m1[256 + r * 8] = ONE_01;
    m2[r * 8] = ONE_0;
    m2[256 + r * 8] = ONE_0;
    m3[r * 8] = (r == 0) ? ONE_0 : ONE_01;
    m3[256 + r * 8] = ONE_01;
  }
  m2[1] = ONE_2;  // tile 2 (y > 0, j == 0), row 0: col2 = 1.0 (left border)
  m3[1] = ONE_3;  // tile 3 (y == 0, j == 0), row 0: col3 = 1.0 (top-left corner)
  cb_push_back(cb_m, 4);

  // 6. Stream contiguous column segments (j, y in [ya, yb))
  uint32_t u = u0;
  while (u < u1) {
    const uint32_t j = u / OH;
    const uint32_t ya = u % OH;
    uint32_t yb = OH;
    if (yb - ya > u1 - u) {
      yb = ya + (u1 - u);
    }
    u += yb - ya;
    const uint32_t col_off = j * COL_STRIDE;

    // Prime row ya and prefetch row ya + 1 while converting row ya
    noc_async_read(x_acc.get_noc_addr(ya, col_off), u8_buf[0], READ_BYTES);
    noc_async_read_barrier();
    noc_async_read(x_acc.get_noc_addr(ya + 1, col_off), u8_buf[1], READ_BYTES);
    u8_to_bf16_row(u8_buf[0], bf16_buf[0], lut);
    noc_async_read_barrier();

    uint32_t bf_cur = 0;
    uint32_t u8_ready = 1;
    for (uint32_t y = ya; y < yb; ++y) {
      // Overlap DRAM prefetch of row y + 2 with LUT conversion of row y + 1 and local L1 staging
      // copies
      if (y + 1 < yb) {
        noc_async_read(x_acc.get_noc_addr(y + 2, col_off), u8_buf[u8_ready ^ 1], READ_BYTES);
      }
      u8_to_bf16_row(u8_buf[u8_ready], bf16_buf[bf_cur ^ 1], lut);

      cb_reserve_back(cb_rm, 6);
      const uint32_t blk = get_write_ptr(cb_rm);
      const uint32_t r0 = bf16_buf[bf_cur];
      const uint32_t r1 = bf16_buf[bf_cur ^ 1];
      for (uint32_t t = 0; t < 32; ++t) {
        noc_async_read(get_noc_addr(r0 + t * 96), blk + t * 384, 192);
        noc_async_read(get_noc_addr(r1 + t * 96), blk + t * 384 + 192, 192);
      }
      noc_async_read_barrier();
      cb_push_back(cb_rm, 6);

      bf_cur ^= 1;
      u8_ready ^= 1;
    }
  }
}
