"""Sparse MLA prefill with fused RoPE, attention sink and grouped FP8 output on PPU 1.5.

Each query uses eight warps. For BF16 QK, each warp pair splits D512
into two D256 dot products for 16 heads. The optional E4M3 path splits
keys instead. For PV, each warp owns 64 columns across all heads and
keeps its FP32 output local until quantization.
"""

import ctypes
import math
import threading
import weakref
from functools import lru_cache

import tilelang
import tilelang.ppu.language as T
import torch

# All launches tile exactly; the sparse KV loads explicitly clamp both bounds.
CFG = {
    "tl.disable_safe_memory_legalize": True,
    "tl.enable_fast_math": True,
    "tl.disable_thread_storage_sync": True,
}
FLAGS = ["-mllvm", "-ppu-max-vreg-count=256", "-mllvm", "-ppu-force-warpage=true"]


@T.macro
def ldm(src, si, dst, di, trans, block):
    T.tix_ldmatrix_swzl(
        T.bool(trans),
        4,
        T.access_ptr(src[si], "r", extent=8),
        T.access_ptr(dst[di], "w", extent=8),
        0,
        T.bool(block),
    )


@T.macro
def mma(a, ai, b, bi, c, ci):
    T.ptx_mma(
        "float32",
        "m16n16k16",
        "row",
        "col",
        "bf16",
        "bf16",
        "fp32",
        a.data,
        ai,
        b.data,
        bi,
        c.data,
        ci,
        T.bool(False),
    )


@T.macro
def copy8(dst, di, src):
    T.ptx_cp_async(T.access_ptr(dst[di], "w", extent=8), T.access_ptr(src, "r", extent=8), 8)


@T.macro
def finish_fp8(o, fp, Out, Sf, m, x, w, column_tile, lane, bar, kv_scale, fp8_pv, wide_store, ten_tile_fast):
    # Lanes with matching low bits normalize one group of eight heads.
    # The two rotary warps reuse these four pairs for all eight output
    # groups. Fetch them while the first two warps normalize the heads.
    cos_out = T.alloc_local((4,), "float32")
    sin_out = T.alloc_local((4,), "float32")
    if ten_tile_fast:
        for j in T.unroll(4, explicit=True):
            col = w % 2 * 16 + j * 4 + lane % 4
            cos_out[j] = fp[256 + col]
            sin_out[j] = fp[288 + col]
    if w < 2:
        h = w * 32 + lane % 4 * 8 + lane // 4
        total = fp[h] + fp[64 + h]
        if ten_tile_fast:
            sink_log = T.max(fp[320 + h] * 1.4426950408889634, -1e37)
            # On the ten-tile path these two slots still contain the partial
            # maxima of the first tile. Each lane reads its own pair before
            # replacing the upper slot with the inverse denominator.
            norm_peak = T.max(sink_log, T.max(fp[128 + h], fp[192 + h]))
            fp[192 + h] = T.if_then_else(total == 0.0, 0.0, kv_scale / (total + T.exp2(sink_log - norm_peak)))
        else:
            fp[192 + h] = T.if_then_else(
                total == 0.0,
                0.0,
                kv_scale / (total + T.exp2(T.max(fp[320 + h] * 1.4426950408889634, -1e37) - fp[192 + h])),
            )
    # The first 32-channel strip never needs inverse RoPE. Reduce its
    # magnitude while the normalization factors are being written.
    am = T.alloc_local((8,), "float32")
    T.clear(am)
    for g in T.unroll(8, explicit=True):
        for j in T.unroll(4, explicit=True):
            i = g // 2 * 32 + j * 4 + g % 2 * 2
            am[g] = T.max(am[g], T.max(T.abs(o[i]), T.abs(o[i + 1])))
    # Rotate D448:512 before folding the second strip into the maxima.
    if column_tile == 3:
        for g in T.unroll(8, explicit=True):
            for j in T.unroll(4, explicit=True):
                base = g // 2 * 32 + 16 + g % 2 * 2
                i = base + (j // 2 * 8 + j % 2 if fp8_pv else j * 4)
                col = w % 2 * 16 + (j // 2 * 8 + lane % 4 * 2 + j % 2 if fp8_pv else j * 4 + lane % 4)
                delta = 4 if fp8_pv else 1
                co = cos_out[j] if ten_tile_fast else fp[256 + col]
                si = sin_out[j] if ten_tile_fast else fp[288 + col]
                e = o[i] * co + o[i + delta] * si
                o[i + delta] = o[i + delta] * co - o[i] * si
                o[i] = e
    T.sync_threads(bar, 256)
    for g in T.unroll(8, explicit=True):
        for j in T.unroll(4, explicit=True):
            i = g // 2 * 32 + 16 + j * 4 + g % 2 * 2
            am[g] = T.max(am[g], T.max(T.abs(o[i]), T.abs(o[i + 1])))
    # Butterfly selects one head group per lane before reducing the eight rows.
    for g in T.unroll(2, explicit=True):
        for i in T.unroll(2, explicit=True):
            k = g * 4 + i * 2
            keep = T.if_then_else(lane % 2 == 0, am[k], am[k + 1])
            send = T.if_then_else(lane % 2 == 0, am[k + 1], am[k])
            am[k] = T.max(keep, T.shfl_xor(send, 1))
        keep2 = T.if_then_else(lane % 4 < 2, am[g * 4], am[g * 4 + 2])
        send2 = T.if_then_else(lane % 4 < 2, am[g * 4 + 2], am[g * 4])
        am[g * 4] = T.max(keep2, T.shfl_xor(send2, 2)) * fp[192 + (g * 4 + lane % 4) * 8 + lane // 4]
        if not ten_tile_fast:
            for j in T.unroll(3, explicit=True):
                am[g * 4] = T.max(am[g * 4], T.shfl_xor(am[g * 4], 4 << j))
            if lane < 4:
                fp[128 + w * 8 + g * 4 + lane] = am[g * 4]
    if ten_tile_fast:
        # Complete both head selections before reducing across the rows.
        for j in T.unroll(3, explicit=True):
            for g in T.unroll(2, explicit=True):
                am[g * 4] = T.max(am[g * 4], T.shfl_xor(am[g * 4], 4 << j))
        if lane < 4:
            fp[128 + w * 8 + lane] = am[0]
            fp[132 + w * 8 + lane] = am[4]
    T.sync_threads(bar, 256)
    scales = T.alloc_local((1,), "float32")
    scales[0] = T.max(fp[128 + lane], fp[160 + lane])
    scales[0] = T.max(scales[0], T.shfl_xor(scales[0], 8))
    scales[0] = T.max(scales[0], T.shfl_xor(scales[0], 16))
    sf = T.max(scales[0], 1e-12) * (1.0 / 448.0)
    if x < 8:
        Sf[m, x, 0] = sf
    # Clamping before division by 448 keeps both a finite scale and its
    # reciprocal in the normal FP32 range. The native reciprocal avoids
    # the redundant subnormal checks emitted for a general division.
    inv_sf = T.call_extern("float32", "__ppu_rcpf", sf) if ten_tile_fast else 1.0 / sf
    packed = T.alloc_local((16,), "float8_e4m3fn")
    words = T.view(packed, (4,), dtype="uint32")
    perm = T.alloc_local((4,), "uint32")
    out8 = T.view(perm, (16,), dtype="float8_e4m3fn")
    for z in T.unroll(8, explicit=True):
        g = 7 - z
        mul = fp[192 + g * 8 + lane // 4] * T.shfl_sync(inv_sf, g)
        for j in T.unroll(8, explicit=True):
            pair = T.alloc_local((2,), "float32")
            for k in T.unroll(2, explicit=True):
                offset = j // 2 * 8 + j % 2 + k * 4 if fp8_pv else j * 4 + k
                pair[k] = o[g // 2 * 32 + g % 2 * 2 + offset]
            for k in T.vectorized(2):
                packed[j * 2 + k] = T.cast(pair[k] * mul, "float8_e4m3fn")
        if fp8_pv:
            # The FP8 PV accumulator already gives each lane four consecutive
            # output bytes. Store each word at its final column.
            for i in T.unroll(4, explicit=True):
                j = i ^ 1
                block = (column_tile + 4 * (j // 2)) * 512 + w % 2 * 256
                col = lane // 4 * 32 + j % 2 * 16 + lane % 4 * 4
                for k in T.vectorized(4):
                    Out[m, g, block + col + k] = packed[j * 4 + k]
        elif wide_store:
            # Streaming indices and the 16-tile fixed-scale kernel run faster with fewer stores.
            # Keep the two lane-pair exchanges in local-first order. The byte
            # selectors account for lane parity, saving one shuffle result reorder.
            even = lane % 2 == 0
            low = lane % 4 < 2
            for j in T.unroll(2, explicit=True):
                a0 = words[j * 2]
                a1 = words[j * 2 + 1]
                words[j * 2] = T.if_then_else(even, a0, a1)
                words[j * 2 + 1] = T.shfl_xor(T.if_then_else(even, a1, a0), 1)
            for j in T.unroll(2, explicit=True):
                left = words[j]
                right = words[j + 2]
                words[j] = T.if_then_else(low, left, right)
                words[j + 2] = T.shfl_xor(T.if_then_else(low, right, left), 2)
            for j in T.unroll(2, explicit=True):
                sel = T.if_then_else(even, 0x5410 + j * 0x2222, 0x1054 + j * 0x2222)
                a = T.call_extern("uint32", "__byte_perm", words[0], words[1], sel)
                b = T.call_extern("uint32", "__byte_perm", words[2], words[3], sel)
                perm[2 * j] = T.if_then_else(low, a, b)
                perm[2 * j + 1] = T.if_then_else(low, b, a)
            for k in T.vectorized(16):
                Out[m, g, (column_tile + 4 * (lane % 4 // 2)) * 512 + w % 2 * 256 + lane // 4 * 32 + lane % 2 * 16 + k] = out8[k]
        elif ten_tile_fast:
            # Each lane already owns two adjacent E4M3 bytes. Write the
            # pairs directly, avoiding a lane shuffle and a byte permutation.
            # Visit the low pair of each 16-channel fragment, then the high pair.
            for i in T.unroll(8, explicit=True):
                j = (3 - i % 4) * 2 + i // 4
                block = (column_tile + 4 * (j // 4)) * 512 + w % 2 * 256
                col = lane // 4 * 32 + j % 4 * 8 + lane % 4 * 2
                for k in T.vectorized(2):
                    Out[m, g, block + col + k] = packed[j * 2 + k]
        else:
            # BF16 PV produces adjacent byte pairs, with the upper pair eight
            # columns away. Exchange each word with the neighboring lane. Even
            # lanes keep the low pairs and odd lanes keep the high pairs.
            selector = T.if_then_else(lane % 2 == 0, 0x5410, 0x3276)
            for i in T.unroll(4, explicit=True):
                j = 3 - i
                other = T.shfl_xor(words[j], 1)
                perm[j] = T.call_extern("uint32", "__byte_perm", words[j], other, selector)
            # Each lane now owns four consecutive bytes per 16-channel strip.
            for i in T.unroll(4, explicit=True):
                j = 3 - i
                block = (column_tile + 4 * (j // 2)) * 512 + w % 2 * 256
                col = lane // 4 * 32 + (lane % 2 * 8 + j % 2 * 16) + lane % 4 // 2 * 4
                for k in T.vectorized(4):
                    Out[m, g, block + col + k] = out8[j * 4 + k]


@lru_cache(maxsize=64)
@tilelang.jit(pass_configs=CFG, compile_flags=FLAGS)
def sparse_mla(M, N, L, scale, rows, width, q_stride, cs_stride, fallback, mode=0):
    tiles = (L + 63) // 64
    # Mode 0 uses online softmax. Mode 1 keeps the first tile's scale.
    # Mode 2 applies the online algorithm to the compact list of flagged rows.
    # Fallback holds row numbers in [0, M) and the atomic count at position M.
    # The FP8 fallback instead uses the original three floating-point scalars.
    single_peak = mode == 1
    replay = mode == 2
    grid = min(78, M) if fallback or replay else M
    padded = tiles * 64
    # Pad the index allocation to 512 bytes modulo 1 KiB to reduce bank conflicts.
    # A 1024-entry ring handles longer lists, leaving two words for the warp votes.
    cached = padded <= 1408
    packed_mask = cached and L % 64 == 0
    # Overlap the next P load with the last three PV operations for cached
    # lists longer than four tiles. Short and streamed lists use the compact schedule.
    preload_p = packed_mask and tiles > 4 and M >= 256
    short_list = packed_mask and 192 <= L <= 256
    capacity = max(384 if short_list else 640, (padded + 127) // 256 * 256 + 128) if cached else 1152
    vote_slot = 0 if cached else 1024
    # For complete K64 tiles, align the beginning of the KV ring to
    # 2 KiB. Do not grow the buffers used by the streamed fallback.
    state_size = 640 + (-(capacity + 640)) % 512 if packed_mask else 384
    span, stream = 5, 4
    early_exchange = preload_p
    # On the ten-tile fast path, refill the second KV slot one step later.
    ten_tile_fast = single_peak and tiles == 10
    if ten_tile_fast:
        # Reserve 3.5 KiB for indices and 4.5 KiB for state so that the KV ring
        # begins on an 8 KiB boundary. The full CTA fits in 128 KiB.
        capacity, state_size = 896, 1152
    wide_store = not cached or (single_peak and tiles == 16)

    @T.macro
    def qk_step(half, step):
        # At the end of the ascending pass Q is already in registers. Finish
        # the peer MMAs first, preserving each accumulator's reduction order.
        final_span = 6 if ten_tile_fast else span
        first = 32 - 2 * final_span
        tail = step - first
        return T.if_then_else(early_exchange and half == 1 and step >= first, first + 2 * (tail % final_span) + tail // final_span, step)

    # Each 16-row KV slab has eight 16x64 tiles followed by one padding tile.
    # Six padding tiles and two extra tiles hold the first D64 of each Q half.
    # The other D192 per warp stays in registers across the score tiles.
    stride = 9 * 1024
    size = 2 * stride
    ls = scale * 1.4426950408889634

    # A KV row occupies 1 KiB. For large caches and long gathers, let
    # half a warp fetch each row and read two indices per thread.
    wide_gather = N >= 524288 and tiles >= 8 and M >= 256
    lanes = 16 if wide_gather else 8

    # Use cache policy 4 for Q and the three initial KV transfers. Repeated
    # refills in the hot loop keep the default cp.async policy.
    @T.macro
    def initial_copy(dst, di, src):
        if ten_tile_fast:
            T.call_extern("void", "mla_copy_kp4", T.access_ptr(dst[di], "w", extent=8), T.access_ptr(src, "r", extent=8))
        else:
            copy8(dst, di, src)

    @T.macro
    def issue(buf, slot, KV, idx0, idx1, x, initial):
        for z in T.unroll(2 if wide_gather else 1, explicit=True):
            row = x // lanes + z * 16
            idx = idx0 if z == 0 else idx1
            row_idx = T.min(T.max(idx, 0), N - 1)
            src = T.cast(row_idx, "int64") if N >= 4194304 else row_idx
            dst = slot * size + row // 16 * stride + row % 16 * 64 + (x % 8 ^ row % 8) * 8
            # Both schedules write the same swizzled 16 x 64 fragments.
            for j in T.unroll(4 if wide_gather else 8, explicit=True):
                col = (j * 3 + 2) % 4 + x % 16 // 8 * 4 if wide_gather else (j * 5 + 2) % 8
                if packed_mask:
                    if initial:
                        initial_copy(buf, dst + col * 1024, KV[src, col * 64 + x % 8 * 8])
                    else:
                        copy8(buf, dst + col * 1024, KV[src, col * 64 + x % 8 * 8])
                else:
                    T.ptx_cp_async(
                        T.access_ptr(buf[dst + col * 1024], "w", extent=8),
                        T.access_ptr(KV[src, col * 64 + x % 8 * 8], "r", extent=8),
                        8,
                        row_idx == idx,
                    )
        T.ptx_commit_group()

    @T.macro
    def q_block(side, block):
        # Four 64-channel groups covering D64:192 in each half fill KV slot 0.
        # Keep D192:256 and D448:512 together at the end of slot 1.
        return T.if_then_else(block == 3, 6 + side, side * 2 + block - 1)

    @T.macro
    def load_q(Q, m, x, buf):
        # The [32, 64, 16] storage is passed as [64, 512] to avoid a host view.
        # Each 1024-element slab therefore occupies two physical rows.
        row = x // 2 % 64
        for step in T.unroll(16, explicit=True):
            # Issue the rotary channels first on the ten-tile path.
            j = 15 - step if ten_tile_fast else step
            col = j * 4 + x // 128 * 2 + x % 2
            if j % 8 < stream // 2:
                sq = (col // 32 * (stream // 2) + col % 32 // 4) * 2048
                sq = sq + row % 32 * 64 + ((col % 4 + row // 32 * 4) ^ (row % 8)) * 8
                initial_copy(buf, (sq + T.min(sq // 1024 + 1, 6) * 8192), Q[m, col // 2 * 2 + row // 32, row % 32 * 16 + col % 2 * 8])
            else:
                block_q = q_block(col // 32, col // 8 % 4)
                off = block_q * 4096 + row * 64 + (col % 8 ^ row % 8) * 8
                initial_copy(buf, off + off // 8192 * 1024, Q[m, col // 2 * 2 + row // 32, row % 32 * 16 + col % 2 * 8])
        T.ptx_commit_group()

    @T.macro
    def query(buf, qa, w, side, d, bank):
        # Two 16x32 halves share a 16x64 tile, selected by bit 2 of w.
        tile = side * stream + d // 2 * 2 + w // 2 % 2
        off = tile * 1024 + T.min(tile + 1, 6) * 8192 + w // 4 * 32 + d % 2 * 16
        ldm(buf, off, qa, bank * 8, False, False)

    @T.macro
    def key(buf, k, side, slot, z, d, bank):
        base = slot * size + (side ^ z) * stride + side * 4096
        ldm(buf, base + d // 4 * 1024 + d % 4 * 16, k, bank * 8, False, True)

    # Eight banks hold up to eight K fragments. Retaining the four
    # streamed Q fragments at the turn leaves room for fewer K fragments.
    @T.macro
    def k_frontier(half, step):
        # Count K loads issued before step, including the initial prefetch.
        # The unrolled loop folds these bounds to constants.
        # Warm up the descending pass with 6, 7, 8, 8, 8, 7 fragments.
        # Return to six before making room for the streamed Q fragments.
        down = (
            T.if_then_else(step < 19, 6, T.if_then_else(step < 24, 5, 4))
            + T.if_then_else(step == 1 or step == 5, 1, 0)
            + T.if_then_else(step >= 2 and step < 5, 2, 0)
        )
        # As the four Q fragments are consumed, widen the load window.
        up = (
            T.if_then_else(step < 3, 3, T.if_then_else(step == 3, 4, 5))
            + T.if_then_else(step >= 6 and step < 22, 1, 0)
            + T.if_then_else((step >= 9 and step < 14) or step == 17 or step == 19 or step == 20, 1, 0)
            + T.if_then_else(step >= 24 and step < 27, 1, 0)
            + T.if_then_else(step == 24, 1, 0)
        )
        return T.min(32, step + T.if_then_else(half == 0, down, up))

    @T.macro
    def stage_key(buf, k, side, slot, half, index):
        op = qk_step(half, index)
        channel = (31 - op) // 2 if half == 0 else op // 2
        key(buf, k, side, slot, 1 - op % 2, channel, index % 8)

    @T.macro
    def add_pair(s, peak_value, den, p, p_base, r, j):
        i = j * 4 + r * 2
        px = T.exp2(s[i] if ten_tile_fast else s[i] * ls - peak_value)
        py = T.exp2(s[i + 1] if ten_tile_fast else s[i + 1] * ls - peak_value)
        if ten_tile_fast and j == 0:
            den[r] = px + py
        else:
            den[r] += px + py
        dst = p_base ^ (r * 512 + j // 2 * 32 + j % 2 * 8)
        p[dst] = px
        p[dst + 1] = py

    @T.macro
    def publish_replay(Fallback, ids, m, x, writer):
        # Every warp has voted. The next launch on this stream consumes the queue.
        if x == writer and (ids[vote_slot] | ids[vote_slot + 1]) != 0:
            dest = T.atomic_add(Fallback[M], 1, return_prev=True)
            Fallback[dest] = m

    @T.prim_func
    def attention(
        Q: T.StridedTensor((M, 64, 512), (q_stride, 512, 1), "bfloat16"),
        KV: T.Tensor((N, 512), "bfloat16"),
        Idx: T.Tensor((M, L), "int32"),
        Sink: T.Tensor((64,), "float32"),
        CS: T.StridedTensor((rows, width), (cs_stride, 1), "float32"),
        Positions: T.Tensor((M,), "int32"),
        Out: T.Tensor((M, 8, 4096), "float8_e4m3fn"),
        Fallback: T.Tensor((M + 1 if mode else 3 if fallback else 64,), "int32" if mode else "float32"),
        Sf: T.Tensor((M, 8, 1), "float32"),
    ):
        with T.Kernel(grid, threads=256) as bx:
            if ten_tile_fast:
                # The inputs and the swizzled destinations are aligned to 16 bytes.
                # Supplying that fact avoids per-copy alignment branches in HGGC.
                T.import_source("""
                    __device__ __forceinline__ void mla_copy_kp4(void* dst, const void* src) {
                        dst = __builtin_assume_aligned(dst, 16);
                        src = __builtin_assume_aligned(src, 16);
                        __ppukernel_pipeline_memcpy_async_void(dst, src, 16, 16, 4);
                    }
                """)
            count = T.call_extern("int32", "__ppu_read_firstlane", Fallback[M]) if replay else M
            if (not replay or bx < count) and (
                not fallback or T.call_extern("int32", "__ppu_read_firstlane", T.reinterpret(Fallback[2], "int32")) != 0
            ):
                for step in T.serial((count + grid - 1 - bx) // grid):
                    row_id = bx + step * grid
                    m = T.call_extern("int32", "__ppu_read_firstlane", Fallback[row_id]) if replay else row_id
                    x = T.get_thread_binding()
                    w = x // 32
                    bar = 12
                    lane = x % 32
                    side = w % 2
                    h0 = w // 2 * 16 + lane // 4
                    # 112 KiB for KV and Q, 8 KiB for exchange/P, plus indices and state.
                    buf = T.alloc_shared((3 * size + 2048,), "bfloat16")
                    ids = T.alloc_shared((capacity,), "int32")
                    votes = T.view(ids, (capacity * 4,), dtype="uint8")
                    p = T.alloc_shared((4096,), "bfloat16")
                    # Maxima/denominators [0:128], rescale/amax [128:192], peak/inverse
                    # [192:256], cos/sin [256:320], sink [320:384]. The ten-tile
                    # path keeps first-tile maxima in [128:256] until normalization.
                    st = T.alloc_shared((state_size,), "float32")
                    # Each ballot records one key per lane starting at word 384.
                    masks = T.view(st, (state_size,), dtype="uint32")
                    exchange = T.view(p, (2048,), dtype="float32")
                    qa = T.alloc_local((32 if ten_tile_fast else 16,), "bfloat16")
                    q = T.alloc_local((128,), "bfloat16")
                    k = T.alloc_local(((8 if ten_tile_fast else span) * 8,), "bfloat16")
                    s = T.alloc_local((16,), "float32")
                    peak = T.alloc_local((2,), "float32")
                    den = T.alloc_local((2,), "float32")
                    o = T.alloc_local((128,), "float32")
                    v = T.alloc_local((32 if ten_tile_fast else 16,), "bfloat16")
                    a = T.alloc_local((32,), "bfloat16")
                    partial = T.alloc_local((8,), "float32")
                    packed_score = T.view(partial, (2,), dtype="uint32x4")
                    invalid = T.alloc_local((1,), "int32")

                    # Enqueue indices before Q so that the first KV gather can overlap the Q load.
                    if short_list:
                        early_pos = T.call_extern("int32", "__ppu_read_firstlane", Positions[m])
                        # One lane per index. Keep it live through the first gather
                        # to form the mask without reading shared memory again.
                        index_x = Idx[m, T.min(x, L - 1)]
                    elif not cached:
                        if L % 4 == 0:
                            T.ptx_cp_async(T.access_ptr(ids[x * 4], "w", extent=4), T.access_ptr(Idx[m, x * 4], "r", extent=4), 4)
                        else:
                            for j in T.unroll(4, explicit=True):
                                ids[j * 256 + x] = Idx[m, j * 256 + x]
                    else:
                        if L % 64 == 0:
                            for group in T.unroll((L + 1023) // 1024, explicit=True):
                                col = group * 1024 + x * 4
                                if col < L:
                                    T.ptx_cp_async(T.access_ptr(ids[col], "w", extent=4), T.access_ptr(Idx[m, col], "r", extent=4), 4)
                        else:
                            for j in T.unroll((padded + 255) // 256, explicit=True):
                                col = j * 256 + x
                                if col < padded:
                                    ids[col] = T.if_then_else(col < L, Idx[m, T.min(col, L - 1)], -1)
                    if not short_list:
                        T.ptx_commit_group()
                    raw = early_pos if short_list else T.call_extern("int32", "__ppu_read_firstlane", Positions[m])
                    at = T.if_then_else((raw >= 0) & (raw < rows), raw, 0)
                    load_q(Q, m, x, buf)
                    if x < 16:
                        T.ptx_cp_async(T.access_ptr(st[256 + 4 * x], "w", extent=4), T.access_ptr(CS[at, 4 * x], "r", extent=4), 4)
                        T.ptx_cp_async(T.access_ptr(st[320 + 4 * x], "w", extent=4), T.access_ptr(Sink[4 * x], "r", extent=4), 4)
                    T.ptx_commit_group()
                    if short_list:
                        if x < L:
                            ids[x] = index_x
                    else:
                        T.ptx_wait_group(2)
                    T.sync_threads(bar, 256)

                    # Slot 2 is free while Q still occupies slots 0 and 1.
                    row0 = x // lanes
                    row1 = row0 + 16 if wide_gather else row0
                    issue(buf, 2, KV, ids[row0], ids[row1], x, True)
                    if ten_tile_fast and packed_mask:
                        # Issue all three reads before publishing one ballot per 32 keys.
                        # In the final read only four warps have indices left. Map
                        # the rest to the last valid address and discard their votes.
                        ballots = T.alloc_local((3,), "uint32")
                        for j in T.unroll(3, explicit=True):
                            test = ids[T.min(j * 256 + x, L - 1)]
                            # An unsigned comparison also catches negative indices.
                            ballots[j] = T.cast(T.ballot(T.cast(test, "uint32") >= T.uint32(N)), "uint32")
                        if lane == 0:
                            for j in T.unroll(3, explicit=True):
                                if j < 2 or w < 4:
                                    masks[384 + 8 * j + w] = ballots[j]
                    else:
                        bad = T.alloc_local((1,), "int32")
                        bad[0] = 0
                        for j in T.unroll((min(padded, capacity) + 255) // 256, explicit=True):
                            if short_list or (packed_mask and j * 256 + x < padded):
                                if short_list:
                                    masked = (x < L) & ((index_x < 0) | (index_x >= N))
                                else:
                                    test = ids[j * 256 + x]
                                    masked = (test < 0) | (test >= N)
                                bits = T.cast(T.ballot(masked), "uint32")
                                if lane == 0:
                                    masks[384 + 8 * j + w] = bits
                                bad[0] |= T.cast(bits, "int32")
                        any_bad = bad[0] != 0
                        if lane == 0:
                            st[w] = T.cast(any_bad, "float32")
                    # Wait for Q and the rotation table, leaving the first KV gather in flight.
                    # All eight warps rotate D448:512 before reading the rotated fragments.
                    T.ptx_wait_group(1)
                    T.sync_threads(bar, 256)
                    if ten_tile_fast and packed_mask:
                        invalid[0] = T.any_sync(masks[384 + T.min(lane, 19)] != T.uint32(0))
                    else:
                        invalid[0] = T.any_sync(st[lane % 8] != 0.0) if packed_mask else 1
                    for r in T.unroll(2, explicit=True):
                        peak[r] = T.max(st[320 + h0 + 8 * r] * 1.4426950408889634, -1e37)
                    for j in T.unroll(2, explicit=True):
                        row = x // 8 + j * 32
                        col = x % 8
                        off = 3 * stride + 4096 + row * 64 + (col ^ (row % 8)) * 8
                        rot = T.alloc_local((8,), "bfloat16")
                        for i in T.vectorized(8):
                            rot[i] = buf[off + i]
                        for i in T.unroll(4, explicit=True):
                            c = col * 4 + i
                            e = T.cast(rot[2 * i], "float32")
                            odd = T.cast(rot[2 * i + 1], "float32")
                            rot[2 * i] = e * st[256 + c] - odd * st[288 + c]
                            rot[2 * i + 1] = odd * st[256 + c] + e * st[288 + c]
                        for i in T.vectorized(8):
                            buf[off + i] = rot[i]
                    for j in T.unroll(16 - stream, explicit=True):
                        d = j + stream
                        if d == 7:
                            pf1 = T.min(T.max(ids[32 + x // 8], 0), N - 1)
                            T.prefetch_l1(KV[T.cast(pf1, "int64") if N >= 4194304 else pf1, x % 8 * 64])
                        # All readers have finished slot 0 at the RoPE barrier. Start
                        # the second gather while loading the last four Q fragments.
                        if d == 12:
                            T.sync_threads(bar, 256)
                            issue(buf, 0, KV, ids[32 + row0], ids[32 + row1], x, True)
                        block_q = q_block(side, d // 4)
                        off = block_q * 4096 + w // 2 * 1024 + d % 4 * 16
                        ldm(buf, off + off // 8192 * 1024, q, d * 8, False, False)
                    T.sync_threads(bar, 256)
                    if tiles > 1:
                        issue(buf, 1, KV, ids[64 + row0], ids[64 + row1], x, True)
                    T.clear(o)
                    T.clear(den)
                    largest = T.alloc_local((2,), "float32")
                    T.clear(largest)
                    T.ptx_wait_group(2 if tiles > 1 else 1)
                    T.sync_threads(bar, 256)
                    # Swizzled P address for the first pair. Bit 9 selects the other head,
                    # and bits 5 and 3 select the two K32 halves and their 8-column groups.
                    p_base = h0 * 64 + ((side * 2) ^ (lane // 4)) * 8 + (lane % 4) * 2
                    # At entry K32[2t] is ready. The next two K32 transfers can still be in flight.
                    for t in T.serial(tiles):
                        if not cached and t % 8 == 0 and t > 0 and t + 8 < tiles:
                            # At least one full tile remains ready while the consumed
                            # half of the circular index buffer is replenished.
                            for j in T.unroll(2, explicit=True):
                                loc = t * 64 + 512 + j * 256 + x
                                ids[loc % 1024] = T.if_then_else(loc < L, Idx[m, T.min(loc, L - 1)], -1)
                        # For three tiles the two slot sequences reduce to [2, 1, 0] and [0, 2, 1].
                        slot0 = 2 - t if tiles == 3 else (2 * t + 2) % 3
                        slot1 = (3 - t) % 3 if tiles == 3 else (2 * t) % 3
                        T.clear(s)
                        for half in T.unroll(2, explicit=True):
                            slot = T.if_then_else(half == 0, slot0, slot1)
                            T.clear(partial)
                            # Use the same permutation for each K fetch and its consuming MMA.
                            if ten_tile_fast:
                                for j in T.unroll(6, explicit=True):
                                    if j < k_frontier(half, 0):
                                        stage_key(buf, k, side, slot, half, j)
                            else:
                                for j in T.unroll(span, explicit=True):
                                    d0 = j // 2
                                    key(buf, k, side, slot, 1 - j % 2, 15 - d0 if half == 0 else d0, j)
                            for j in T.unroll(32, explicit=True):
                                op = qk_step(half, j)
                                bank = j % 8 if ten_tile_fast else j % span
                                d = op // 2
                                # Read Q in reverse order at the turn. The ten-tile path
                                # retains all four streamed fragments, other paths retain two.
                                qi = 15 - d if half == 0 else d
                                q_bank = qi if ten_tile_fast else (d % 2 ^ half)
                                if op % 2 == 1:
                                    if qi < stream:
                                        mma(qa, q_bank * 8, k, bank * 8, s, half * 8)
                                    else:
                                        mma(q, qi * 8, k, bank * 8, s, half * 8)
                                else:
                                    if qi < stream:
                                        mma(qa, q_bank * 8, k, bank * 8, partial, 0)
                                    else:
                                        mma(q, qi * 8, k, bank * 8, partial, 0)
                                if op % 2 == 1 and d + 2 < 16:
                                    nxt = 15 - d - 2 if half == 0 else d + 2
                                    if nxt < stream and (not ten_tile_fast or half == 0):
                                        query(buf, qa, w, side, nxt, nxt if ten_tile_fast else d % 2 ^ half)
                                if ten_tile_fast:
                                    head = k_frontier(half, j)
                                    stop = k_frontier(half, j + 1)
                                    # One replacement plus up to two extra loads when widening.
                                    for ahead in T.unroll(3, explicit=True):
                                        if head + ahead < stop:
                                            stage_key(buf, k, side, slot, half, head + ahead)
                                elif j + span < 32:
                                    ind = qk_step(half, j + span)
                                    fetch = ind // 2
                                    key(buf, k, side, slot, 1 - ind % 2, 15 - fetch if half == 0 else fetch, bank)
                                # On longer lists, exchange as soon as the peer accumulator is ready. The
                                # remaining local MMAs are independent of the loads.
                                if op == (30 if early_exchange else 31):
                                    for ex in T.unroll(2, explicit=True):
                                        dst = (w ^ 1) * 256 + ex * 128
                                        T.ppu_shared_store_bulk_b32x4(T.access_ptr(exchange[dst], "w", extent=128), packed_score[ex])
                                    T.sync_threads(1 + w // 2, 64)
                                    for ex in T.unroll(2, explicit=True):
                                        src = w * 256 + ex * 128
                                        packed_score[ex] = T.ppu_shared_load_bulk_b32x4(T.access_ptr(exchange[src], "r", extent=128))
                            for i in T.unroll(8, explicit=True):
                                s[half * 8 + i] += partial[i]
                            if half == 0:
                                if ten_tile_fast:
                                    # The last iteration has no newer transfer to leave pending.
                                    # Drain all groups there, then use the same wait as the other
                                    # iterations so the compiler can schedule it after the branch.
                                    if t == tiles - 1:
                                        T.ptx_wait_group(0)
                                    T.ptx_wait_group(1)
                                elif t < tiles - 1:
                                    T.ptx_wait_group(1)
                                else:
                                    T.ptx_wait_group(0)
                                T.sync_threads(bar, 256)
                        # This pair must finish reading its exchange buffer before P overwrites it.
                        T.sync_threads(bar, 256)
                        if invalid[0] != 0:
                            # Clamped addresses are safe to read but may contain NaNs.
                            # Each warp pair clears two stripes before PV consumes V.
                            for j in T.unroll(8, explicit=True):
                                loc = t * 64 + j // 4 * 32 + side * 16 + j % 4 // 2 * 8 + lane % 4 * 2 + j % 2
                                if packed_mask:
                                    bits = masks[384 + t * 2 + j // 4]
                                    masked_key = (bits & (T.uint32(1) << (loc % 32))) != 0
                                else:
                                    ix = ids[loc] if cached else ids[loc % 1024]
                                    masked_key = (ix < 0) | (ix >= N)
                                si = j // 2 * 4 + j % 2
                                # A nonfinite clamped KV row makes its dot product nonfinite.
                                # Zero V in that case so a zero probability cannot propagate NaNs.
                                if packed_mask and (
                                    masked_key & ((T.reinterpret(s[si], "uint32") & T.uint32(0x7F800000)) == T.uint32(0x7F800000))
                                ):
                                    slot = T.if_then_else(j < 4, slot0, slot1)
                                    row = j % 4 // 2 * 8 + lane % 4 * 2 + j % 2
                                    base = slot * size + side * stride + row * 64
                                    for d in T.unroll(2, explicit=True):
                                        for i in T.vectorized(8):
                                            buf[base + (w // 2 + 4 * d) * 1024 + lane // 4 * 8 + i] = T.bfloat16(0)
                                for r in T.unroll(2, explicit=True):
                                    i = si + r * 2
                                    s[i] = T.if_then_else(masked_key, -T.infinity("float32"), s[i])
                        slow = T.alloc_local((1,), "int32")
                        slow[0] = 1
                        if t > 0:
                            # Speculate on an unchanged scale. Publish one vote per warp before PV.
                            trial = T.alloc_local((2,), "float32")
                            change = T.alloc_local((1,), "float32")
                            for pair_id in T.unroll(8, explicit=True):
                                # The ten-tile schedule handles both pairs for one head before
                                # switching to the other head. Both sums retain their key order.
                                j = pair_id // 4 * 2 + pair_id % 2 if ten_tile_fast else pair_id // 2
                                r = pair_id // 2 % 2 if ten_tile_fast else pair_id % 2
                                i = j * 4 + r * 2
                                prob = T.alloc_local((2,), "float32")
                                if ten_tile_fast:
                                    for u in T.vectorized(2):
                                        prob[u] = T.exp2(s[i + u] * ls + (-peak[r]))
                                else:
                                    # Use the same shifted logits for the rescale vote and the probabilities.
                                    if preload_p:
                                        shifted = T.alloc_local((2,), "float32")
                                        for u in T.vectorized(2):
                                            shifted[u] = s[i + u] * ls + (-peak[r])
                                        dx = shifted[0]
                                        dy = shifted[1]
                                    else:
                                        dx = s[i] * ls - peak[r]
                                        dy = s[i + 1] * ls - peak[r]
                                    if not single_peak:
                                        mx = T.max(dx, dy)
                                        if r == 0 and j == 0:
                                            change[0] = mx
                                        else:
                                            change[0] = T.max(change[0], mx)
                                    prob[0] = T.exp2(dx)
                                    prob[1] = T.exp2(dy)
                                px = prob[0]
                                py = prob[1]
                                if j == 0:
                                    trial[r] = px + py
                                else:
                                    trial[r] += px + py
                                dst = p_base ^ (r * 512 + j // 2 * 32 + j % 2 * 8)
                                p[dst] = px
                                p[dst + 1] = py
                            if single_peak:
                                # Keep the two independent bounds separate until the final vote.
                                for r in T.unroll(2, explicit=True):
                                    den[r] += trial[r]
                                    largest[r] = T.max(largest[r], trial[r])
                                T.sync_threads(bar, 256)
                            else:
                                vote = T.any_sync(change[0] > 6.0) if preload_p else T.ballot(change[0] > 6.0) != 0
                                # Tile 0 has consumed ids[0:2]. Reuse those words for eight byte votes.
                                if lane == 0:
                                    votes[4 * vote_slot + w] = T.cast(vote, "uint8")
                                T.sync_threads(bar, 256)
                                slow[0] = T.call_extern("int32", "__ppu_read_firstlane", ids[vote_slot] | ids[vote_slot + 1])
                                if slow[0] == 0:
                                    for r in T.unroll(2, explicit=True):
                                        den[r] += trial[r]
                        update_peak = t == 0 if single_peak else slow[0] != 0
                        if update_peak:
                            partial_peak = T.alloc_local((2,), "float32")
                            for r in T.unroll(2, explicit=True):
                                lo = T.max(T.max(s[r * 2], s[r * 2 + 1]), T.max(s[r * 2 + 4], s[r * 2 + 5]))
                                hi = T.max(T.max(s[r * 2 + 8], s[r * 2 + 9]), T.max(s[r * 2 + 12], s[r * 2 + 13]))
                                mx = T.max(lo, hi)
                                mx2 = T.max(mx, T.shfl_xor(mx, 1))
                                mx4 = T.max(mx2, T.shfl_xor(mx2, 2))
                                if ten_tile_fast:
                                    partial_peak[r] = mx4 * ls
                                elif lane % 4 == 0:
                                    st[side * 64 + h0 + r * 8] = mx4 * ls
                            if ten_tile_fast and lane % 4 == 0:
                                for r in T.unroll(2, explicit=True):
                                    st[128 + side * 64 + h0 + r * 8] = partial_peak[r]
                            T.sync_threads(w // 2 + 5, 64)
                            for r in T.unroll(2, explicit=True):
                                h = h0 + r * 8
                                high = T.max(st[128 + h], st[192 + h]) if ten_tile_fast else T.max(st[h], st[h + 64])
                                updated = (
                                    T.max(peak[r], high)
                                    if single_peak
                                    else T.if_then_else((t == 0) | (high - peak[r] > 6.0), T.max(peak[r], high), peak[r])
                                )
                                alpha = T.exp2(peak[r] - updated)
                                peak[r] = updated
                                den[r] = 0.0 if single_peak else den[r] * alpha
                                if not ten_tile_fast and (side == 0) & (lane % 4 == 0):
                                    st[128 + h] = alpha
                                    st[192 + h] = updated
                                if not ten_tile_fast:
                                    for j in T.unroll(4, explicit=True):
                                        add_pair(s, updated, den, p, p_base, r, j)
                            if ten_tile_fast:
                                # Shift both heads before the exponentials. Start each independent
                                # sum at its first pair and retain the original key order.
                                for i in T.unroll(8, explicit=True):
                                    for u in T.vectorized(2):
                                        s[i * 2 + u] = s[i * 2 + u] * ls - peak[i % 2]
                                for order in T.unroll(2, explicit=True):
                                    r = 1 - order
                                    for j in T.unroll(4, explicit=True):
                                        add_pair(s, peak[r], den, p, p_base, r, j)
                            T.sync_threads(bar, 256)
                            if not single_peak and t > 0 and T.any_sync((st[128 + lane] != 1.0) | (st[160 + lane] != 1.0)) != 0:
                                for i in T.unroll(128, explicit=True):
                                    o[i] *= st[128 + i // 32 * 16 + i // 2 % 2 * 8 + lane // 4]
                        # Each warp takes matching 32-channel strips from D0:256 and D256:512.
                        for z in T.unroll(2, explicit=True):
                            slot = T.if_then_else(z == 0, slot0, slot1)
                            for b in T.unroll(2, explicit=True):
                                base = slot * size + b * stride + w % 2 * 32
                                # Read the next gather index ahead of the refill barrier. The last
                                # two iterations may have no refill, so bound this speculative read.
                                start = T.min(t * 64 + 96 + 32 * z, padded - 32)
                                refill_ids = T.alloc_local((2,), "int32")
                                if ten_tile_fast:
                                    if z == 0:
                                        refill_ids[0] = ids[start + row0]
                                        refill_ids[1] = ids[start + row1]
                                    else:
                                        # Written in d=0 before the refill in d=3.
                                        T.clear(refill_ids)
                                # Walk independent PV columns in reverse so the final strip is
                                # loaded before the refill. The accumulation order over keys is unchanged.
                                first_d = 3 if ten_tile_fast else 0
                                ldm(buf, base + (w // 2 + 4 * (first_d // 2)) * 1024 + first_d % 2 * 16, v, 0, True, False)
                                for h in T.unroll(4, explicit=True):
                                    # The preceding PV step preloaded the first 16-head fragment.
                                    delayed_p = ten_tile_fast and z == 1 and b == 1 and h == 1
                                    if (not preload_p or (z == 0 and b == 0) or h > 0) and not delayed_p:
                                        ldm(p, h * 1024 + (2 * z + b) * 16, a, h * 8, False, False)
                                if not ten_tile_fast:
                                    refill_ids[0] = ids[start + row0] if cached else ids[(start + row0) % 1024]
                                    refill_ids[1] = ids[start + row1] if cached else ids[(start + row1) % 1024]
                                for d in T.unroll(4, explicit=True):
                                    # Drain the previous transfer while the current slot's PV operands
                                    # are being fetched. The CTA barrier below still protects the refill.
                                    if z == 1 and b == 0 and d == 0:
                                        T.ptx_wait_group(1)
                                    # The ten-tile schedule interleaves the final V loads with
                                    # independent MMAs below, using one bank per fragment.
                                    delayed_v = ten_tile_fast and ((b == 0 and d > 0) or (z == 1 and d == 2))
                                    if d < 3 and not delayed_v:
                                        next_d = 2 - d if ten_tile_fast else d + 1
                                        v_bank = d + 1 if ten_tile_fast else 1 - d % 2
                                        ldm(buf, base + (w // 2 + 4 * (next_d // 2)) * 1024 + next_d % 2 * 16, v, v_bank * 8, True, False)
                                    # All V reads for this slot are issued. Refill while the last
                                    # four or eight MMAs consume their register operands. The second
                                    # barrier also protects P before the next QK exchange.
                                    refill_at = 3 if ten_tile_fast and z == 1 else 2
                                    if b == 1 and d == refill_at and t < tiles - 1:
                                        T.sync_threads(bar, 256)
                                        if z == 0 or t < tiles - 2:
                                            # Schedule each refill after the barrier. The last eight or
                                            # four PV operations can overlap its asynchronous transfer.
                                            if ten_tile_fast:
                                                T.call_extern("void", "__ppu_sched_bound")
                                            issue(buf, slot, KV, refill_ids[0], refill_ids[1], x, False)
                                    # Let the first slot issue its last two MMA groups together.
                                    if d == 0 or (d == 2 and (not ten_tile_fast or z == 1)) or (z == 1 and b == 0 and d == 1):
                                        T.call_extern("void", "__ppu_sched_bound")
                                    for h in T.unroll(4, explicit=True):
                                        # Keep independent PV operations on either side of the
                                        # half-tile transition in separate scheduling groups.
                                        if ten_tile_fast and (
                                            (z == 0 and b == 1 and d == 2 and h >= 2) or (z == 1 and b == 0 and d % 2 == 0 and h == 3)
                                        ):
                                            T.call_extern("void", "__ppu_sched_bound")
                                        # Shorten the lifetime of the second refill's indices.
                                        if ten_tile_fast and z == 1 and b == 1 and d == 0 and h == 3:
                                            refill_ids[0] = ids[start + row0]
                                            refill_ids[1] = ids[start + row1]
                                        dest_d = 3 - d if ten_tile_fast else d
                                        mma(a, h * 8, v, (d if ten_tile_fast else d % 2) * 8, o, h * 32 + dest_d * 8)
                                        if ten_tile_fast:
                                            # Stage V for columns 16:32 one MMA group earlier in
                                            # slot zero. Both slots load columns 0:16 last.
                                            if b == 0 and d == z and h == 1:
                                                ldm(buf, base + (w // 2) * 1024 + 16, v, 16, True, False)
                                            if b == 0 and d == 1 + z and h == 1 - z:
                                                ldm(buf, base + (w // 2) * 1024, v, 24, True, False)
                                            if z == 1 and b == 1 and d == 0 and h == 0:
                                                ldm(p, 1024 + (2 * z + b) * 16, a, 8, False, False)
                                            if z == 1 and b == 1 and d == 2 and h == 0:
                                                ldm(buf, base + (w // 2) * 1024, v, 24, True, False)
                                        # Reload the first P fragment one MMA later across the slot boundary.
                                        if (
                                            preload_p
                                            and 2 * z + b < 3
                                            and d == 3
                                            and h == (1 if ten_tile_fast and z == 0 and b == 1 else 0)
                                        ):
                                            ldm(p, (2 * z + b + 1) * 16, a, 0, False, False)

                    if single_peak:
                        # A shifted logit above six implies a probability above 64.
                        # Recompute borderline rows too, preserving the online policy.
                        # Treat non-finite sums as unsafe even if max ignored a NaN.
                        nonfinite = T.max(T.reinterpret(den[0], "uint32"), T.reinterpret(den[1], "uint32")) >= T.uint32(0x7F800000)
                        retry = (T.max(largest[0], largest[1]) >= 64.0) | nonfinite
                        if not ten_tile_fast:
                            vote = T.any_sync(retry)
                            if lane == 0:
                                votes[4 * vote_slot + w] = T.cast(vote, "uint8")
                    for r in T.unroll(2, explicit=True):
                        den[r] += T.shfl_xor(den[r], 1)
                        den[r] += T.shfl_xor(den[r], 2)
                        if not ten_tile_fast and lane % 4 == 0:
                            st[side * 64 + h0 + r * 8] = den[r]
                    # Let both heads finish their shuffles before the single store branch.
                    if ten_tile_fast:
                        # The four-lane leaders already publish the denominators. Each
                        # group writes its ballot to eight private bytes in the retired
                        # index buffer. The queue reader uses the first copy only.
                        retry_mask = T.ballot(retry)
                        if lane % 4 == 0:
                            votes[4 * vote_slot + w + lane // 4 * 8] = T.cast(retry_mask != 0, "uint8")
                            for r in T.unroll(2, explicit=True):
                                st[side * 64 + h0 + r * 8] = den[r]
                    T.sync_threads(bar, 256)
                    if single_peak and not ten_tile_fast:
                        publish_replay(Fallback, ids, m, x, 0)
                    finish_fp8(o, st, Out, Sf, m, x, w, w // 2, lane, bar, 1.0, False, wide_store, ten_tile_fast)
                    if ten_tile_fast:
                        # Keep the queue check off the critical path to normalization.
                        publish_replay(Fallback, ids, m, x, 128)
                    if fallback or replay:
                        T.sync_threads(12, 256)

    return attention


FP8 = "float8_e4m3fn"


@tilelang.jit(pass_configs=CFG, compile_flags=FLAGS)
def _kv_scale(n):
    """Estimate one cache scale from 128 channels of at most 256 rows."""
    samples = min(n, 256)

    @T.prim_func
    def sample(KV: T.Tensor((n, 512), "bfloat16"), Meta: T.Tensor((3,), "float32")):
        with T.Kernel(1, threads=1024):
            x = T.get_thread_binding()
            sums = T.alloc_shared((32,), "float32")
            maxima = T.alloc_shared((32,), "float32")
            acc = T.alloc_local((2,), "float32")
            T.clear(acc)
            # Four lanes per sample cover the same 128 channels in parallel.
            sid = x // 4
            row = sid if n <= 256 else T.if_then_else(sid < 64, sid * min(n, 40960) // 64, T.cast(sid - 64, "int64") * n // 192)
            if sid < samples:
                for j in T.unroll(4, explicit=True):
                    v = T.alloc_local((8,), "bfloat16")
                    for i in T.vectorized(8):
                        v[i] = KV[row, (j * 4 + x % 4) * 32 + i]
                    for i in T.unroll(8, explicit=True):
                        val = T.cast(v[i], "float32")
                        acc[0] += val * val
                        acc[1] = T.max(acc[1], T.abs(val))
            for j in T.unroll(5, explicit=True):
                acc[0] += T.shfl_xor(acc[0], 16 >> j)
                acc[1] = T.max(acc[1], T.shfl_xor(acc[1], 16 >> j))
            if x % 32 == 0:
                sums[x // 32] = acc[0]
                maxima[x // 32] = acc[1]
            T.sync_threads()
            # One warp combines the 32 warp partials without serializing the sums.
            if x < 32:
                acc[0] = sums[x]
                acc[1] = maxima[x]
                for i in T.unroll(5, explicit=True):
                    acc[0] += T.shfl_xor(acc[0], 1 << i)
                    acc[1] = T.max(acc[1], T.shfl_xor(acc[1], 1 << i))
            if x == 0:
                rms = T.sqrt(acc[0] / (samples * 128.0))
                bad = (T.reinterpret(acc[0], "uint32") >= T.uint32(0x7F800000)) | (rms <= 1e-12)
                sf = T.if_then_else(bad, 1.0, T.max(1e-12, T.max(rms * 0.25, acc[1] * (1.0 / 384.0))))
                Meta[0] = sf
                Meta[1] = 1.0 / sf
                Meta[2] = T.if_then_else(bad, 1.0, 0.0)

    return sample


@tilelang.jit(pass_configs=CFG, compile_flags=FLAGS)
def _quantize_kv(n):
    @T.prim_func
    def quantize(
        KV: T.Tensor((n, 512), "bfloat16"),
        Meta: T.Tensor((3,), "float32"),
        Packed: T.Tensor((n, 512), FP8),
    ):
        with T.Kernel((n + 7) // 8, threads=256) as bx:
            x = T.get_thread_binding()
            row = bx * 8 + x // 32
            col = x % 32 * 16
            if row < n:
                data = T.alloc_local((16,), "bfloat16")
                quant = T.alloc_local((16,), FP8)
                bad = T.alloc_local((1,), "int32")
                bad[0] = 0
                for b in T.unroll(2, explicit=True):
                    for j in T.vectorized(8):
                        data[8 * b + j] = KV[row, col + 8 * b + j]
                for j in T.unroll(16, explicit=True):
                    if (T.reinterpret(data[j], "uint16") & T.uint16(0x7F80)) == T.uint16(0x7F80):
                        bad[0] = 1
                for i in T.unroll(8, explicit=True):
                    for j in T.vectorized(2):
                        quant[2 * i + j] = T.cast(T.cast(data[2 * i + j], "float32") * Meta[1], FP8)
                for j in T.vectorized(16):
                    Packed[row, col + j] = quant[j]
                invalid = T.any_sync(bad[0] != 0)
                if invalid != 0 and x % 32 == 0:
                    T.atomic_max(Meta[2], 1.0)

    return quantize


@T.macro
def _load_e4(src, si, dst, di, is_b):
    halves = T.view(src, (src.shape[0] // 2,), dtype="uint16")
    T.tix_ldmatrix_swzl(
        T.bool(False), 4, T.access_ptr(halves[si // 2], "r", extent=8), T.access_ptr(dst[di], "w", extent=16), 1, T.bool(is_b)
    )


@T.macro
def _mma_e4(a, ai, b, bi, c, ci):
    T.ptx_mma("float32", "m16n16k32", "row", "col", "e4m3", "e4m3", "fp32", a.data, ai, b.data, bi, c.data, ci, T.bool(False))


@tilelang.jit(pass_configs=CFG, compile_flags=FLAGS)
def _attention_e4(M, N, L, scale, rows, width, q_stride, cs_stride):
    tiles = L // 64
    initial = min(tiles, 3)
    # Pairing amortizes rescaling when at least six tiles remain after the
    # initial three. The extra score tile costs 16 registers per lane. Keep
    # two fewer Q fragments live and reuse gain storage for votes to fit
    # a block in 128 KiB of shared memory with 640 cached indices.
    paired = tiles >= 9 and M >= 2048
    wrap = tiles > 10
    # Small batches with long lists use a single-tile loop, with one
    # more exponent bit of headroom and a retry above 256.
    compact = tiles >= 9 and not paired
    log_gain = math.log2(448.0) - (0.0 if tiles == 2 else (3.5 if compact else 2.5))
    limit = 256.0 if compact else 440.0
    trigger = math.log2(limit) - log_gain
    # Stage Q in pairs of 32-channel fragments. A single-tile loop over
    # long lists has room to retain one more fragment from the shared tail.
    q_prefix = 16 if tiles == 2 else (8 if tiles >= 9 else 10)
    q_resident = q_prefix + 1 if compact else q_prefix
    state_size = 384 if tiles >= 9 else 512
    gain_off = 192 if tiles >= 9 else 384

    @T.macro
    def gather(buf, slot, KV, ids, t, x):
        row = x // 4
        # The last two logical tiles reuse the first two shared slots.
        # Use a single wrap check on the compact loop's critical path.
        tile = T.if_then_else(t < 10, t, t - 10) if compact else t % 10
        src = ids[(tile if wrap else t) * 64 + row]
        for j in T.unroll(8, explicit=True):
            i = (j * 5 + 2) % 8
            offset = slot * 32768 + i * 4096 + row * 64 + ((row // 2 % 4) ^ (x % 4)) * 16
            T.ptx_cp_async(
                T.access_ptr(buf[offset], "w", extent=16),
                T.access_ptr(KV[T.min(T.max(src, 0), N - 1), i * 64 + x % 4 * 16], "r", extent=16),
                16,
            )
        T.ptx_commit_group()

    @T.macro
    def scores(buf, slot, q, s, si, w, ids, t, lane, invalid):
        keys = T.alloc_local((64,), FP8)
        tail = T.alloc_local((32,), FP8)
        base = slot * 32768 + w % 2 * 2048
        for d in T.unroll(2, explicit=True):
            for z in T.unroll(2, explicit=True):
                _load_e4(buf, base + z * 1024 + d * 32, keys, (2 * d + z) * 16, True)
        T.call_extern("void", "__ppu_sched_bound")
        for d in T.unroll(16, explicit=True):
            for z in T.unroll(2, explicit=True):
                bank = (2 * (d % 2) + z) * 16
                if d < q_resident:
                    _mma_e4(q, d * 16, keys, bank, s, si + z * 8)
                else:
                    _mma_e4(tail, d % 2 * 16, keys, bank, s, si + z * 8)
                if d < 14:
                    _load_e4(buf, base + (d // 2 + 1) * 4096 + z * 1024 + d % 2 * 32, keys, bank, True)
            if d + 2 >= q_resident and d < 14:
                of = 98304 + (d + 2 - q_prefix) // 2 * 4096 + w // 2 * 1024 + d % 2 * 32
                _load_e4(buf, of, tail, d % 2 * 16, False)
        if invalid != 0:
            for j in T.unroll(8, explicit=True):
                ix = ids[(t % 10 if wrap else t) * 64 + w % 2 * 32 + j // 2 * 8 + lane % 4 * 2 + j % 2]
                if (ix < 0) | (ix >= N):
                    s[si + j // 2 * 4 + j % 2] = -T.infinity("float32")
                    s[si + j // 2 * 4 + j % 2 + 2] = -T.infinity("float32")

    @T.macro
    def probability(s, si, p, pi, gain, peak, den, w, lane):
        pack = T.alloc_local((16,), FP8)
        for j in T.unroll(4, explicit=True):
            for r in T.unroll(2, explicit=True):
                for a in T.vectorized(2):
                    pack[j // 2 * 8 + r * 4 + j % 2 * 2 + a] = T.cast(
                        T.exp2(s[si + j * 4 + r * 2 + a] * gain[r] + (log_gain - peak[r])), FP8
                    )
                ix = si + j * 4 + r * 2
                den[r] += T.exp2(s[ix] * gain[r] + (log_gain - peak[r])) + T.exp2(s[ix + 1] * gain[r] + (log_gain - peak[r]))
        for i in T.vectorized(16):
            p[pi + w * 512 + lane * 16 + i] = pack[i]

    @T.macro
    def value(buf, slot, p, pi, o, w, column_tile, lane, KV, ids, t, x):
        # Transpose pairs of FP8 channels together. Rearrange the even and
        # odd bytes locally to form the two K32 operands for each PV step.
        v32 = T.alloc_local((16,), "uint32")
        raw = T.alloc_local((64,), FP8)
        u32 = T.view(raw, (16,), dtype="uint32")
        weights = T.alloc_local((16,), FP8)
        for b in T.unroll(2, explicit=True):
            off = slot * 32768 + b * 2048
            for i in T.unroll(4, explicit=True):
                ptr = off + (column_tile + 4 * (i // 2)) * 4096 + i % 2 * 1024 + w % 2 * 32
                v16 = T.view(buf, (buf.shape[0] // 2,), dtype="uint16")
                T.tix_ldmatrix_swzl(
                    T.bool(True), 4, T.access_ptr(v16[ptr // 2], "r", extent=8), T.access_ptr(raw[i * 16], "w", extent=16), 1, T.bool(False)
                )
            for i in T.unroll(16, explicit=True):
                src = i // 8 * 8 + i % 2 * 4 + i // 4 % 2 * 2
                sel = 0x6420 if i % 4 < 2 else 0x7531
                v32[i] = T.call_extern("uint32", "__byte_perm", u32[src], u32[src + 1], sel)
            for h in T.unroll(4, explicit=True):
                if b == 1 and h == 0 and t + 3 < tiles:
                    T.sync_threads(12, 256)
                    gather(buf, slot, KV, ids, t + 3, x)
                if h == 0:
                    T.call_extern("void", "__ppu_sched_bound")
                for i in T.vectorized(16):
                    weights[i] = p[pi + h * 1024 + b * 512 + lane * 16 + i]
                for d in T.unroll(4, explicit=True):
                    _mma_e4(weights, 0, v32, d * 4, o, h * 32 + d * 8)

    @T.prim_func
    def attention_fp8(
        Q: T.StridedTensor((M, 32, 64, 16), (q_stride, 1024, 16, 1), "bfloat16"),
        KV: T.Tensor((N, 512), FP8),
        Idx: T.Tensor((M, L), "int32"),
        Sink: T.Tensor((64,), "float32"),
        CS: T.StridedTensor((rows, width), (cs_stride, 1), "float32"),
        Positions: T.Tensor((M,), "int32"),
        Meta: T.Tensor((3,), "float32"),
        Out: T.Tensor((M, 8, 4096), FP8),
        Sf: T.Tensor((M, 8, 1), "float32"),
    ):
        with T.Kernel(M, threads=256) as m:
            x = T.get_thread_binding()
            lane, w = x % 32, x // 32
            # For two tiles, spread the two RoPE strips across warp pairs.
            column_tile = (w // 2 ^ (w % 2 * 2)) if tiles == 2 else w // 2
            h0 = w // 2 * 16 + lane // 4
            buf = T.alloc_shared((131072 - q_prefix * 2048,), FP8)
            # Cache at most ten tiles and keep the KV buffer 512-byte aligned.
            ids = T.alloc_shared((640,), "int32")
            deferred = T.alloc_local((1,), "int32")
            deferred[0] = 0
            st = T.alloc_shared((state_size,), "float32")
            vote_bytes = T.view(st, (state_size * 4,), dtype="uint8")
            vote_words = T.view(st, (state_size,), dtype="int32")
            p = T.alloc_shared((initial * 4096,), FP8)
            q = T.alloc_local((q_resident * 16,), FP8)
            o = T.alloc_local((128,), "float32")
            gain = T.alloc_local((2,), "float32")
            den = T.alloc_local((2,), "float32")
            peak = T.alloc_local((2,), "float32")
            bad = T.alloc_local((1,), "int32")
            if T.call_extern("int32", "__ppu_read_firstlane", T.reinterpret(Meta[2], "int32")) == 0:
                if tiles == 2:
                    raw = T.call_extern("int32", "__ppu_read_firstlane", Positions[m])
                    # The first KV slot stays free while Q occupies the other two.
                    q_stage = T.view(buf, (49152,), dtype="bfloat16")
                    for j in T.unroll(16, explicit=True):
                        copy8(q_stage, 16384 + j * 2048 + x * 8, Q[m, j * 2 + x // 128, x // 2 % 64, x % 2 * 8])
                    T.ptx_commit_group()
                if x < 16:
                    position = raw if tiles == 2 else T.call_extern("int32", "__ppu_read_firstlane", Positions[m])
                    pos = T.if_then_else((position >= 0) & (position < rows), position, 0)
                    T.ptx_cp_async(T.access_ptr(st[256 + x * 4], "w", extent=4), T.access_ptr(CS[pos, x * 4], "r", extent=4), 4)
                    T.ptx_cp_async(T.access_ptr(st[320 + x * 4], "w", extent=4), T.access_ptr(Sink[x * 4], "r", extent=4), 4)
                T.ptx_commit_group()
                if tiles == 2:
                    if x < 32:
                        T.ptx_cp_async(T.access_ptr(ids[x * 4], "w", extent=4), T.access_ptr(Idx[m, x * 4], "r", extent=4), 4)
                    T.ptx_commit_group()
                    T.ptx_wait_group(0)
                    T.sync_threads(12, 256)
                    bad[0] = 0
                    if x < L:
                        ix = ids[x]
                        bad[0] = T.if_then_else((ix < 0) | (ix >= N), 1, 0)
                    any_bad = T.any_sync(bad[0] != 0)
                    if lane == 0:
                        st[w] = T.cast(any_bad, "float32")
                else:
                    bad[0] = 0
                    for j in T.unroll((L + 255) // 256, explicit=True):
                        if j * 256 + x < L:
                            # Interleave the two halves of the list, processing the
                            # last two tiles of the first half at the end.
                            logical = j * 4 + x // 64
                            mid = tiles // 2
                            physical = (
                                logical
                                if tiles < 6
                                else T.if_then_else(
                                    logical >= tiles - 2,
                                    mid + logical - tiles,
                                    T.if_then_else(logical < 2 * mid - 4, logical // 2 + logical % 2 * mid, logical + 2),
                                )
                            )
                            ix = Idx[m, physical * 64 + x % 64]
                            if wrap and j * 256 + x >= 640:
                                deferred[0] = ix
                            else:
                                ids[j * 256 + x] = ix
                            bad[0] |= T.if_then_else((ix < 0) | (ix >= N), 1, 0)
                    any_bad = T.any_sync(bad[0] != 0)
                    if lane == 0:
                        st[w] = T.cast(any_bad, "float32")
                    T.ptx_wait_group(0)
                    T.sync_threads(12, 256)
                    row_invalid = T.any_sync(st[lane % 8] != 0.0)
                gather(buf, 0, KV, ids, 0, x)
                if tiles > 2:
                    gather(buf, 1, KV, ids, 1, x)

                # Each group of four lanes rotates and quantizes one query head.
                head = w * 8 + lane // 2 % 8
                col4 = lane // 16 * 2 + lane % 2
                query = T.alloc_local((128,), "bfloat16")
                mx = T.alloc_local((1,), "float32")
                pair_amax = T.alloc_local((8 if tiles == 2 else 2,), "bfloat16")
                T.clear(pair_amax)
                for j in T.unroll(16, explicit=True):
                    if tiles == 2:
                        for i in T.vectorized(8):
                            query[j * 8 + i] = q_stage[16384 + (j * 2 + col4 // 2) * 1024 + head * 16 + col4 % 2 * 8 + i]
                    else:
                        for i in T.vectorized(8):
                            query[j * 8 + i] = Q[m, j * 2 + col4 // 2, head, col4 % 2 * 8 + i]
                    if j >= 14:
                        for i in T.unroll(4, explicit=True):
                            c = (j - 14) * 16 + col4 * 4 + i
                            u = T.cast(query[j * 8 + i * 2], "float32")
                            v = T.cast(query[j * 8 + i * 2 + 1], "float32")
                            query[j * 8 + i * 2] = u * st[256 + c] - v * st[288 + c]
                            query[j * 8 + i * 2 + 1] = v * st[256 + c] + u * st[288 + c]
                    for b in T.unroll(4, explicit=True):
                        for i in T.vectorized(2):
                            index = b * 2 + i if tiles == 2 else i
                            pair_amax[index] = T.max(pair_amax[index], T.abs(query[j * 8 + b * 2 + i]))
                if tiles == 2:
                    for b in T.unroll(3, explicit=True):
                        for i in T.vectorized(2):
                            pair_amax[i] = T.max(pair_amax[i], pair_amax[2 * b + 2 + i])
                mx[0] = T.max(T.cast(pair_amax[0], "float32"), T.cast(pair_amax[1], "float32"))
                mx[0] = T.max(mx[0], T.shfl_xor(mx[0], 1))
                mx[0] = T.max(mx[0], T.shfl_xor(mx[0], 16))
                if tiles == 2:
                    T.sync_threads(12, 256)
                    gather(buf, 1, KV, ids, 1, x)
                invalid = T.any_sync(st[lane % 8] != 0.0) if tiles == 2 else row_invalid
                qsf = T.if_then_else(mx[0] > 0.0, mx[0] / 448.0, 1.0)
                if col4 == 0:
                    st[gain_off + head] = qsf * (Meta[0] * (scale * 1.4426950408889634))
                qpack = T.alloc_local((8,), FP8)
                dest = T.view(buf, ((131072 - q_prefix * 2048) // 8,), dtype="uint64")
                packed_word = T.view(qpack, (1,), dtype="uint64")
                for j in T.unroll(16, explicit=True):
                    col = j % 2 * 32 + col4 * 8
                    base = (
                        T.if_then_else(j < q_prefix, 65536 + j // 2 * 4096, 98304 + (j - q_prefix) // 2 * 4096)
                        + head * 64
                        + (col ^ (head // 2 % 4 * 16))
                    )
                    for b in T.unroll(4, explicit=True):
                        for i in T.vectorized(2):
                            qpack[b * 2 + i] = T.cast(T.cast(query[j * 8 + b * 2 + i], "float32") * (1.0 / qsf), FP8)
                    dest[base // 8] = packed_word[0]
                T.sync_threads(12, 256)
                for d in T.unroll(q_resident, explicit=True):
                    offq = 65536 + d // 2 * 4096 if d < q_prefix else 98304 + (d - q_prefix) // 2 * 4096
                    _load_e4(buf, offq + w // 2 * 1024 + d % 2 * 32, q, d * 16, False)
                for r in T.unroll(2, explicit=True):
                    gain[r] = st[gain_off + h0 + 8 * r]
                    peak[r] = T.max(st[320 + h0 + 8 * r] * 1.4426950408889634, -1e37)
                T.clear(den)
                if initial == 3:
                    T.sync_threads(12, 256)
                    gather(buf, 2, KV, ids, 2, x)

                first = T.alloc_local((initial * 16,), "float32")
                T.clear(first)
                for t in T.unroll(initial, explicit=True):
                    if tiles == 2:
                        if t == 0:
                            T.ptx_wait_group(0)
                            T.sync_threads(12, 256)
                    else:
                        T.ptx_wait_group(initial - 1 - t)
                        T.sync_threads(12, 256)
                    scores(buf, t, q, first, t * 16, w, ids, t, lane, invalid)
                for r in T.unroll(2, explicit=True):
                    best = T.alloc_local((1,), "float32")
                    best[0] = -T.infinity("float32")
                    for j in T.unroll(initial * 4, explicit=True):
                        i = j * 4 + r * 2
                        best[0] = T.max(best[0], T.max(first[i], first[i + 1]))
                    best[0] = T.max(best[0], T.shfl_xor(best[0], 1))
                    best[0] = T.max(best[0], T.shfl_xor(best[0], 2))
                    if lane % 4 == 0:
                        st[w % 2 * 64 + h0 + r * 8] = best[0] * gain[r]
                T.sync_threads(1 + w // 2, 64)
                for r in T.unroll(2, explicit=True):
                    h = h0 + 8 * r
                    peak[r] = T.max(peak[r], T.max(st[h], st[64 + h]))
                # A single warp samples the first 16 heads. A peak above the
                # probability gain predicts frequent scale changes in later tiles.
                if paired and w == 0:
                    large = T.any_sync(T.max(peak[0], peak[1]) > log_gain)
                    if lane == 0:
                        st[255] = T.cast(large, "float32")
                for t in T.unroll(initial, explicit=True):
                    probability(first, t * 16, p, t * 4096, gain, peak, den, w, lane)
                T.sync_threads(12, 256)
                # The initial scores no longer need these indices. Replace
                # slots 0 and 1 with the remaining 64 or 128 indices before
                # the first refill barrier. Only the third group of 256 wraps.
                if wrap and x >= 128 and x + 512 < L:
                    ids[x - 128] = deferred[0]
                T.clear(o)
                for t in T.unroll(initial, explicit=True):
                    value(buf, t, p, t * 4096, o, w, column_tile, lane, KV, ids, t, x)

                use_pairs = T.call_extern("int32", "__ppu_read_firstlane", T.cast(st[255], "int32")) if paired else 0
                if tiles > 3:
                    if not paired or use_pairs == 0:
                        for t in T.serial(3, tiles):
                            if t + 2 < tiles:
                                T.ptx_wait_group(2)
                            elif t + 1 < tiles:
                                T.ptx_wait_group(1)
                            else:
                                T.ptx_wait_group(0)
                            T.sync_threads(12, 256)
                            s = T.alloc_local((16,), "float32")
                            T.clear(s)
                            scores(buf, t % 3, q, s, 0, w, ids, t, lane, invalid)
                            trial = T.alloc_local((2,), "float32")
                            T.clear(trial)
                            # Reuse the exponentials to detect impending E4M3 saturation.
                            # Any vote triggers a block-wide retry, with new peaks only
                            # for the affected warp pairs.
                            exps = T.alloc_local((16,), "float32")
                            packed = T.alloc_local((16,), FP8)
                            for j in T.unroll(4, explicit=True):
                                for r in T.unroll(2, explicit=True):
                                    i = j * 4 + r * 2
                                    for a in T.unroll(2, explicit=True):
                                        exps[i + a] = T.exp2(s[i + a] * gain[r] + (log_gain - peak[r]))
                                    trial[r] += exps[i] + exps[i + 1]
                                    for a in T.vectorized(2):
                                        packed[j // 2 * 8 + r * 4 + j % 2 * 2 + a] = T.cast(exps[i + a], FP8)
                            for i in T.vectorized(16):
                                p[w * 512 + lane * 16 + i] = packed[i]
                            for j in T.unroll(8, explicit=True):
                                exps[j] = T.max(exps[2 * j], exps[2 * j + 1])
                            for j in T.unroll(4, explicit=True):
                                exps[j] = T.max(exps[2 * j], exps[2 * j + 1])
                            for j in T.unroll(2, explicit=True):
                                exps[j] = T.max(exps[2 * j], exps[2 * j + 1])
                            for j in T.unroll(1, explicit=True):
                                exps[j] = T.max(exps[2 * j], exps[2 * j + 1])
                            vote = T.any_sync(exps[0] > limit)
                            if lane == 0:
                                vote_bytes[4 * gain_off + w] = T.cast(vote, "uint8")
                            T.sync_threads(12, 256)
                            if T.call_extern("int32", "__ppu_read_firstlane", vote_words[gain_off] | vote_words[gain_off + 1]) != 0:
                                pair = w // 2 * 2
                                rescale = (
                                    T.call_extern(
                                        "int32",
                                        "__ppu_read_firstlane",
                                        T.cast(vote_bytes[4 * gain_off + pair] | vote_bytes[4 * gain_off + 1 + pair], "int32"),
                                    )
                                    != 0
                                )
                                for r in T.unroll(2, explicit=True):
                                    best = T.alloc_local((1,), "float32")
                                    best[0] = -T.infinity("float32")
                                    for j in T.unroll(4, explicit=True):
                                        i = j * 4 + r * 2
                                        best[0] = T.max(best[0], T.max(s[i], s[i + 1]))
                                    best[0] = T.max(best[0], T.shfl_xor(best[0], 1))
                                    best[0] = T.max(best[0], T.shfl_xor(best[0], 2))
                                    if lane % 4 == 0:
                                        st[w % 2 * 64 + h0 + r * 8] = best[0] * gain[r]
                                T.sync_threads(1 + w // 2, 64)
                                for r in T.unroll(2, explicit=True):
                                    h = h0 + 8 * r
                                    high = T.max(st[h], st[64 + h])
                                    updated = T.if_then_else(rescale & (high - peak[r] > 2.0), high, peak[r])
                                    alpha = T.exp2(peak[r] - updated)
                                    den[r] *= alpha
                                    peak[r] = updated
                                    if w % 2 == 0 and lane % 4 == 0:
                                        st[128 + h] = alpha
                                probability(s, 0, p, 0, gain, peak, den, w, lane)
                                T.sync_threads(12, 256)
                                for i in T.unroll(128, explicit=True):
                                    o[i] *= st[128 + i // 32 * 16 + i // 2 % 2 * 8 + lane // 4]
                            else:
                                for r in T.unroll(2, explicit=True):
                                    den[r] += trial[r]
                            value(buf, t % 3, p, 0, o, w, column_tile, lane, KV, ids, t, x)
                    else:
                        # Share a peak across two successive tiles, so that a late
                        # maximum incurs one rescale. A missing partner has no weight.
                        # On long lists consume tile 3 separately to align the
                        # following pairs with the index wrap at tile 10.
                        for pair_step in T.serial((tiles - 1 if wrap else tiles - 2) // 2):
                            t = T.if_then_else(pair_step == 0, 3, 2 + 2 * pair_step) if wrap else 3 + 2 * pair_step
                            has_partner = (not wrap or pair_step > 0) and t + 1 < tiles
                            if t + 2 < tiles:
                                T.ptx_wait_group(1 if wrap else 2)
                            else:
                                T.ptx_wait_group(0)
                            T.sync_threads(12, 256)
                            s = T.alloc_local((32,), "float32")
                            T.clear(s)
                            scores(buf, t % 3, q, s, 0, w, ids, t, lane, invalid)
                            if has_partner:
                                if not wrap and t + 2 < tiles:
                                    T.ptx_wait_group(1)
                                    T.sync_threads(12, 256)
                                scores(buf, (t + 1) % 3, q, s, 16, w, ids, t + 1, lane, invalid)
                            else:
                                for j in T.unroll(16, explicit=True):
                                    s[j + 16] = -T.infinity("float32")
                            local_high = T.alloc_local((2,), "float32")
                            for r in T.unroll(2, explicit=True):
                                lo = T.max(T.max(s[r * 2], s[r * 2 + 1]), T.max(s[r * 2 + 4], s[r * 2 + 5]))
                                hi = T.max(T.max(s[r * 2 + 8], s[r * 2 + 9]), T.max(s[r * 2 + 12], s[r * 2 + 13]))
                                mx0 = T.max(lo, hi)
                                lo1 = T.max(T.max(s[16 + r * 2], s[17 + r * 2]), T.max(s[20 + r * 2], s[21 + r * 2]))
                                hi1 = T.max(T.max(s[24 + r * 2], s[25 + r * 2]), T.max(s[28 + r * 2], s[29 + r * 2]))
                                mx = T.max(mx0, T.max(lo1, hi1))
                                mx2 = T.max(mx, T.shfl_xor(mx, 1))
                                local_high[r] = T.max(mx2, T.shfl_xor(mx2, 2)) * gain[r]
                                if lane % 4 == 0:
                                    st[w % 2 * 64 + h0 + 8 * r] = local_high[r]
                            T.sync_threads(1 + w // 2, 64)
                            high = T.alloc_local((2,), "float32")
                            for r in T.unroll(2, explicit=True):
                                high[r] = T.max(st[h0 + 8 * r], st[64 + h0 + 8 * r])
                            vote = T.any_sync(T.max(high[0] - peak[0], high[1] - peak[1]) > trigger)
                            if lane == 0:
                                vote_bytes[4 * gain_off + w] = T.cast(vote, "uint8")
                            if T.call_extern("int32", "__ppu_read_firstlane", vote) != 0:
                                for r in T.unroll(2, explicit=True):
                                    h = h0 + 8 * r
                                    updated = T.if_then_else(high[r] - peak[r] > 2.0, high[r], peak[r])
                                    alpha = T.exp2(peak[r] - updated)
                                    den[r] *= alpha
                                    peak[r] = updated
                                    if w % 2 == 0 and lane % 4 == 0:
                                        st[128 + h] = alpha
                            probability(s, 0, p, 0, gain, peak, den, w, lane)
                            if has_partner:
                                probability(s, 16, p, 4096, gain, peak, den, w, lane)
                            T.sync_threads(12, 256)
                            if T.call_extern("int32", "__ppu_read_firstlane", vote_words[gain_off] | vote_words[gain_off + 1]) != 0:
                                for h in T.unroll(4, explicit=True):
                                    if (
                                        T.call_extern("int32", "__ppu_read_firstlane", T.cast(vote_bytes[4 * gain_off + 2 * h], "int32"))
                                        != 0
                                    ):
                                        for i in T.unroll(32, explicit=True):
                                            o[32 * h + i] *= st[128 + h * 16 + i // 2 % 2 * 8 + lane // 4]
                            value(buf, t % 3, p, 0, o, w, column_tile, lane, KV, ids, t, x)
                            if has_partner:
                                value(buf, (t + 1) % 3, p, 4096, o, w, column_tile, lane, KV, ids, t + 1, x)

                for r in T.unroll(2, explicit=True):
                    den[r] += T.shfl_xor(den[r], 1)
                    den[r] += T.shfl_xor(den[r], 2)
                    if lane % 4 == 0:
                        st[w % 2 * 64 + h0 + 8 * r] = den[r]
                        if w % 2 == 0:
                            st[192 + h0 + 8 * r] = peak[r] - log_gain
                T.sync_threads(12, 256)
                finish_fp8(o, st, Out, Sf, m, x, w, column_tile, lane, 12, Meta[0], True, False, False)

    return attention_fp8


def _aligned(tensor, *, row_stride=False):
    if row_stride:
        contiguous_row = tensor.stride(-1) == 1 and (tensor.ndim == 2 or tensor.stride(1) == 512)
        if contiguous_row and tensor.stride(0) * tensor.element_size() % 16 == 0 and tensor.data_ptr() % 16 == 0:
            return tensor
    tensor = tensor.contiguous()
    return tensor.clone() if tensor.data_ptr() % 16 else tensor


@lru_cache(maxsize=16)
def _conditional_runtime(device):
    # Use the SDK matching this PPU. cuda.bindings supplies the node layout,
    # but its default loader can select a different runtime than the PPU SDK.
    if torch.version.cuda != "13.0" or torch.cuda.get_device_name(device) != "ZW-M890P":
        return None
    try:
        from cuda.bindings import runtime as rt

        lib = ctypes.CDLL("libcudart.so.13")
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        version = ctypes.c_int()
        if lib.cudaRuntimeGetVersion(ctypes.byref(version)) or version.value != 13000:
            return None
        if not hasattr(rt.cudaGraphNodeParams(), "conditional") or not hasattr(rt, "cudaGraphConditionalHandle"):
            return None
        for name in (
            "cudaStreamBeginCaptureToGraph",
            "cudaGraphAddNode",
            "cudaGraphConditionalHandleCreate",
            "cudaGraphInstantiateWithFlags",
        ):
            getattr(lib, name)
    except (ImportError, OSError, AttributeError):
        return None
    return lib, rt


_capture_state = threading.local()


def _capture_stream(device):
    # A stream in capture mode cannot be shared by concurrent callers.
    if not hasattr(_capture_state, "streams"):
        _capture_state.streams = {}
    streams = _capture_state.streams
    if device not in streams:
        streams[device] = torch.cuda.Stream(device=device)
    return streams[device]


class _BoundGraph:
    """Own one executable and keep its kernel modules alive until eviction."""

    def __init__(self, lib, executable, key, kernels):
        self.executable = executable
        self.key = key
        self.kernels = kernels
        # The runtime reclaims resources at process exit. Avoid calling it
        # during interpreter shutdown, after CUDA may have been unloaded.
        self.release = weakref.finalize(self, lib.cudaGraphExecDestroy, executable)
        self.release.atexit = False


def _launch_conditional(runtime, choose, regular, speculative, bindings, kernels):
    """Reuse the last binding on this thread and device if every address matches."""
    lib, rt = runtime
    pointer = ctypes.c_void_p
    graph = pointer()
    executable = pointer()
    handle = ctypes.c_uint64()
    device = torch.cuda.current_device()
    caller = torch.cuda.current_stream().cuda_stream
    stream = _capture_stream(device)
    capture_stream = pointer(stream.cuda_stream)

    def call(fn, *args):
        err = fn(*args)
        if err:
            raise RuntimeError(f"{fn.__name__} failed with {err} ({lib.cudaGetErrorString(err)!r})")

    def capture(target, f):
        result = pointer()
        call(
            lib.cudaStreamBeginCaptureToGraph,
            capture_stream,
            target,
            None,
            None,
            ctypes.c_size_t(0),
            int(rt.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal),
        )
        try:
            f()
        finally:
            call(lib.cudaStreamEndCapture, capture_stream, ctypes.byref(result))

    # Capture contains raw device pointers. Never retain tensors or skip the
    # selector on replay. It resets the queue and examines the current data.
    if not hasattr(_capture_state, "graphs"):
        _capture_state.graphs = {}
    graphs = _capture_state.graphs
    key = (caller, bindings, tuple(map(id, kernels)))
    entry = graphs.get(device)
    if entry is not None and entry.key == key:
        call(lib.cudaGraphLaunch, entry.executable, pointer(caller))
        return

    call(lib.cudaGraphCreate, ctypes.byref(graph), 0)
    try:
        call(lib.cudaGraphConditionalHandleCreate, ctypes.byref(handle), graph, 0, 1)
        with torch.cuda.stream(stream):
            # TVM scalar arguments use int64. Preserve the opaque handle bit pattern.
            capture(graph, lambda: choose(ctypes.c_int64(handle.value).value))
            dependency = pointer()
            count = ctypes.c_size_t(1)
            call(lib.cudaGraphGetNodes, graph, ctypes.byref(dependency), ctypes.byref(count))
            if count.value != 1 or not dependency.value:
                raise RuntimeError("Expected one sparse MLA selector node")
            params = rt.cudaGraphNodeParams()
            params.type = rt.cudaGraphNodeType.cudaGraphNodeTypeConditional
            params.conditional.handle = rt.cudaGraphConditionalHandle(handle.value)
            params.conditional.type = rt.cudaGraphConditionalNodeType.cudaGraphCondTypeIf
            params.conditional.size = 2
            branch = pointer()
            call(
                lib.cudaGraphAddNode,
                ctypes.byref(branch),
                graph,
                ctypes.byref(dependency),
                None,
                ctypes.c_size_t(1),
                pointer(params.getPtr()),
            )
            on_true, on_false = params.conditional.phGraph_out
            capture(pointer(int(on_true)), regular)
            capture(pointer(int(on_false)), speculative)
        call(lib.cudaGraphInstantiateWithFlags, ctypes.byref(executable), graph, ctypes.c_uint64(0))
        call(lib.cudaGraphLaunch, executable, pointer(caller))
        captured = _BoundGraph(lib, executable, key, kernels)
        executable = pointer()
        graphs[device] = captured
    finally:
        try:
            if executable.value:
                call(lib.cudaGraphExecDestroy, executable)
        finally:
            call(lib.cudaGraphDestroy, graph)


@lru_cache(maxsize=32)
@tilelang.jit(pass_configs=CFG, compile_flags=FLAGS)
def _select_online(m, n, stride, scale):
    """Predict frequent rescaling. Correctness does not rely on this sample."""

    @T.prim_func
    def choose(
        Q: T.StridedTensor((m, 64, 512), (stride, 512, 1), "bfloat16"),
        KV: T.Tensor((n, 512), "bfloat16"),
        Queue: T.Tensor((m + 1,), "int32"),
        Handle: T.int64,
    ):
        with T.Kernel(1, threads=32):
            x = T.get_thread_binding()
            sums = T.alloc_local((2,), "float32")
            T.clear(sums)
            for h in T.unroll(2, explicit=True):
                qv = T.cast(Q[h * (m // 2), 0, x], "float32")
                kv = T.cast(KV[h * (n // 2), x], "float32")
                sums[0] += qv * qv
                sums[1] += kv * kv
            for j in T.unroll(5, explicit=True):
                for r in T.unroll(2, explicit=True):
                    sums[r] += T.shfl_xor(sums[r], 1 << j)
            # Estimate logit variance from 64 values per operand. Prefer the
            # online path above a predicted standard deviation of 0.25.
            online = sums[0] * sums[1] * (512 * scale * scale) > 256.0
            if x == 0:
                Queue[m] = 0
                T.call_extern("void", "hggcGraphSetConditional", T.cast(Handle, "uint64"), T.cast(online, "uint32"))

    return choose


def _dispatch_bf16(runtime, q, kv, idx, sink, cs, positions, y, sf, scale):
    """Use a device decision so selecting a kernel never synchronizes the host."""
    m, topk = idx.shape
    n = kv.size(0)
    stride = q.stride(0)
    spec = (m, n, topk, float(scale), cs.size(0), cs.size(1), stride, cs.stride(0), False)
    kernel = sparse_mla(*spec)
    queue = idx.new_empty((m + 1,))
    selector = _select_online(m, n, stride, float(scale))
    first = sparse_mla(*spec, 1)
    correct = sparse_mla(*spec, 2)

    def choose(handle):
        selector(q, kv, queue, handle)

    def regular():
        kernel(q, kv, idx, sink, cs, positions, y, sink, sf)

    def speculative():
        first(q, kv, idx, sink, cs, positions, y, queue, sf)
        correct(q, kv, idx, sink, cs, positions, y, queue, sf)

    addresses = tuple(t.data_ptr() for t in (q, kv, idx, sink, cs, positions, y, sf, queue))
    _launch_conditional(runtime, choose, regular, speculative, (spec, addresses), (selector, kernel, first, correct))


def prefill_fused_fp8(q, kv, idx, sink, cos_sin, positions, scale=512**-0.5, *, chunk=0, out=None, enable_fp8=False):
    """Compute sparse prefill for 64 heads of width 512 with grouped E4M3 output.

    Q has shape [M, 64, 512] and pre-permuted storage [M, 32, 64, 16].
    Each row of int32 idx selects TopK rows of the shared BF16 KV matrix.
    Negative or out-of-range indices are masked. Repeated indices contribute
    separately. Invalid int32 positions use row zero of the FP32 RoPE table.
    The FP32 sink is one additional logit per head with a zero value vector.

    Return FP8 bytes [M, 8, 4096] and FP32 scales [M, 8, 1]. The optional
    output pair must be contiguous and disjoint from all inputs. Each
    group packs eight heads in [16, 8, 32] order. Multiply by the group
    scale to recover float values.

    With enable_fp8, aligned lists of 128 to 768 entries in steps of 64
    use E4M3 matrix products when M * TopK >= 2 * N and N < 2**22.
    A device flag redirects nonfinite or degenerate KV data to BF16.
    As in the reference, finite outliers missed by the scale sample can
    saturate at 448 times the sampled scale. Leave enable_fp8 off when
    the KV range is not well represented by the sample.
    Both paths use FP32 accumulators. The option trades accuracy for speed.

    On supported PPUs, a conditional graph can select a fixed first-tile
    scale for large BF16 batches. Any row that could require a scale
    change is recomputed by the online kernel before returning its result.
    Inside an existing stream capture the online kernel is used directly.
    """
    if not q.is_cuda:
        raise ValueError("Expected PPU tensors")
    if q.ndim != 3 or kv.ndim != 2 or idx.ndim != 2:
        raise ValueError("Expected q[M,64,512], kv[N,512] and idx[M,L]")
    m, heads, dim = q.shape
    n, kv_width = kv.shape
    count, topk = idx.shape
    if m >= 2**31 or n >= 2**31 or topk >= 2**31:
        raise ValueError("M, N and TopK must fit in int32")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive finite scale")
    if not isinstance(chunk, int) or chunk < 0:
        raise ValueError("chunk must be a nonnegative integer")
    if cos_sin.ndim != 2 or cos_sin.size(1) < 64 or (m and not cos_sin.size(0)):
        raise ValueError("Expected cos_sin[rows, >=64] with at least one row for nonempty queries")
    device = q.device
    if not (heads == 64 and dim == 512 and kv_width == 512 and count == m and sink.shape == (64,) and positions.shape == (m,)):
        raise ValueError("Invalid dimensions for sparse prefill")
    if (
        q.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or sink.dtype != torch.float32
        or cos_sin.dtype != torch.float32
        or idx.dtype != torch.int32
        or positions.dtype != torch.int32
    ):
        raise ValueError("Expected BF16 queries and KV, FP32 sink and rotation table, int32 indices and positions")
    if not (kv.device == idx.device == sink.device == cos_sin.device == positions.device == device):
        raise ValueError("Expected inputs on one PPU")
    if out is None:
        y = q.new_empty((m, 8, 4096), dtype=torch.float8_e4m3fn)
        sf = sink.new_empty((m, 8, 1))
    else:
        y, sf = out
        for tensor, shape, dtype in ((y, (m, 8, 4096), torch.float8_e4m3fn), (sf, (m, 8, 1), torch.float32)):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != q.device or not tensor.is_contiguous():
                raise ValueError(f"Expected a contiguous output of shape {shape} and dtype {dtype} on {q.device}")
        if y.data_ptr() % 16:
            raise ValueError("FP8 output must be 16-byte aligned")
    if not m:
        return y, sf
    if not n or not topk:
        return y.zero_(), sf.fill_(1e-12 / 448.0)

    q = q if q.is_contiguous() and q.data_ptr() % 16 == 0 else _aligned(q, row_stride=True)
    cs = (
        cos_sin
        if cos_sin.is_contiguous() and cos_sin.data_ptr() % 16 == 0 and cos_sin.size(1) % 4 == 0
        else _aligned(cos_sin[:, :64], row_stride=True)
    )
    positions = positions.contiguous()
    # Match the reference dispatch on the caller's pointer. An unaligned
    # list stays on BF16 even when we copy it for safe vector loads.
    aligned_indices = idx.data_ptr() % 16 == 0
    if not (
        kv.is_contiguous()
        and kv.data_ptr() % 16 == 0
        and idx.is_contiguous()
        and aligned_indices
        and sink.is_contiguous()
        and sink.data_ptr() % 16 == 0
    ):
        kv, idx, sink = _aligned(kv), _aligned(idx), _aligned(sink)
    # Bound the row offsets used by the generated kernel. Write each chunk
    # directly to the caller's output, including the final partial chunk.
    stride = q.stride(0)
    if not chunk and m <= 32768 and stride < 65536 and topk < 65536:
        chunk = m
    else:
        chunk = min(chunk or 32768, 32768, max(1, (2**31 - 1) // max(stride, topk)))
    use_fp8 = enable_fp8 and aligned_indices and topk % 64 == 0 and 128 <= topk <= 768 and m * topk >= 2 * n and n < 4194304
    if use_fp8:
        q_fp8 = q.view(m, 32, 64, 16)
        # Scale, inverse scale and a device-side flag shared by both kernels.
        meta = sink.new_empty((3,))
        packed = kv.new_empty(kv.shape, dtype=torch.float8_e4m3fn)
        _kv_scale(n)(kv, meta)
        _quantize_kv(n)(kv, meta, packed)
    else:
        # Unused by the statically specialized BF16-only kernel.
        meta = sink
    # Use conditional graphs only for full lists on large single launches.
    # Nested captures and small batches always use the online kernel.
    if m >= 8192 and not use_fp8 and chunk >= m and 512 <= topk <= 1408 and topk % 64 == 0:
        with torch.cuda.device(device):
            runtime = None if torch.cuda.is_current_stream_capturing() else _conditional_runtime(device)
            if runtime is not None:
                _dispatch_bf16(runtime, q, kv, idx, sink, cs, positions, y, sf, scale)
                return y, sf
    for a in range(0, m, chunk):
        size = min(m - a, chunk)
        if use_fp8:
            func = _attention_e4(size, n, topk, float(scale), cs.size(0), cs.size(1), stride, cs.stride(0))
            if size == m:
                func(q_fp8, packed, idx, sink, cs, positions, meta, y, sf)
            else:
                r = slice(a, a + size)
                func(q_fp8[r], packed, idx[r], sink, cs, positions[r], meta, y[r], sf[r])
        kernel = sparse_mla(size, n, topk, float(scale), cs.size(0), cs.size(1), stride, cs.stride(0), use_fp8)
        if size == m:
            kernel(q, kv, idx, sink, cs, positions, y, meta, sf)
        else:
            r = slice(a, a + size)
            kernel(q[r], kv, idx[r], sink, cs, positions[r], y[r], meta, sf[r])
    return y, sf


def main():
    """Time sparse prefill including output allocation and optional KV conversion."""
    import argparse
    from statistics import median

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=4096)
    parser.add_argument("--kv-rows", type=int, default=131072)
    parser.add_argument("--topk", type=int, default=640)
    parser.add_argument("--enable-fp8", action="store_true")
    parser.add_argument("--causal", action="store_true", help="Include up to 128 most recent positions, masking missing history")
    args = parser.parse_args()
    m, n, topk = args.queries, args.kv_rows, args.topk
    if min(m, n, topk) < 1 or m > n:
        parser.error("Choose 1 <= queries <= kv-rows and topk >= 1")

    torch.manual_seed(20261222)
    q = torch.empty(m, 64, 512, device="cuda", dtype=torch.bfloat16).normal_(std=0.25)
    kv = q.new_empty(n, 512).normal_(std=0.25)
    sink = torch.randn(64, device=q.device) * 0.5
    pos = torch.arange(n - m, n, device=q.device, dtype=torch.int32)
    angles = torch.arange(n, device=q.device, dtype=torch.float32)[:, None] * 10000.0 ** (-torch.arange(32, device=q.device) / 32)
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    indices = torch.randint(n, (m, topk), dtype=torch.int32, device=q.device)
    if args.causal:
        recent = min(topk, 128)
        history = pos[:, None] - recent + 1
        earlier = torch.rand(m, topk - recent, device=q.device) * history.clamp_min(0)
        indices[:, :-recent] = earlier.int().masked_fill_(history <= 0, -1)
        indices[:, -recent:] = pos[:, None] - torch.arange(recent - 1, -1, -1, dtype=torch.int32, device=q.device)

    def run():
        return prefill_fused_fp8(q, kv, indices, sink, table, pos, enable_fp8=args.enable_fp8)

    for _ in range(5):
        run()
    timings = []
    for _ in range(8):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            run()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) / 5)
    print(f"Sparse MLA on {torch.cuda.get_device_name()}  M={m} N={n} TopK={topk}  median {median(timings):.4f} ms")


if __name__ == "__main__":
    main()
