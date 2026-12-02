// exact-gpu-jpeg2000 kernels. Integer (reversible) path: Tier-2 packet headers, Tier-1 EBCOT/MQ
// decoding, the inverse 5/3 DWT, the inverse RCT, the DC level shift and the copy into the image.
//
// Every routine is a port of OpenJPEG 2.5.4's own code (t2.c, bio.c, tgt.c, t1.c, mqc.c, dwt.c, mct.c, tcd.c,
// j2k.c), keeping its integer operations and its edge rules; the comments name the function each part follows.
// The Tier-1 passes themselves are generated from t1.c (see _t1_port.cuh and tools/gen_t1_cuda.py).
// OpenJPEG is BSD-2-clause: its LICENSE is in licenses/OpenJPEG-LICENSE.txt and the notice of every file these
// routines are ported from (with its own copyright holders) in licenses/OpenJPEG-file-notices.txt.
//
// Errors: anything OpenJPEG would warn about, reject, or handle by a lenient fallback sets a bit in err[]; the
// host then declines the file to OpenJPEG. A decode that sets no bit is the exact OpenJPEG result.

typedef unsigned int OPJ_UINT32;
typedef int OPJ_INT32;
typedef unsigned char OPJ_BYTE;
typedef unsigned short OPJ_UINT16;
typedef short OPJ_INT16;
typedef int OPJ_BOOL;
typedef unsigned int opj_flag_t;
typedef unsigned long long OPJ_UINT64;
typedef long long OPJ_INT64;
#define OPJ_TRUE 1
#define OPJ_FALSE 0
#define INLINE __forceinline__

#define J2K_CCP_CBLKSTY_LAZY 0x01
#define J2K_CCP_CBLKSTY_RESET 0x02
#define J2K_CCP_CBLKSTY_TERMALL 0x04
#define J2K_CCP_CBLKSTY_VSC 0x08
#define J2K_CCP_CBLKSTY_PTERM 0x10
#define J2K_CCP_CBLKSTY_SEGSYM 0x20

#define MQC_NUMCTXS 19
#include "_t2_core.h"


typedef struct opj_mqc {
    OPJ_UINT32 c;
    OPJ_UINT32 a;
    OPJ_UINT32 ct;
    OPJ_UINT32 end_of_byte_stream_counter;
    const OPJ_BYTE *bp;
    const OPJ_BYTE *start;
    const OPJ_BYTE *end;
    OPJ_BYTE *ctxs;                  // this thread's 19 contexts, in shared memory
    OPJ_BYTE *curctx;
    const OPJ_BYTE *lut_ctxno_zc_orient;
} opj_mqc_t;

// Lane-interleaved pointer: the 32 threads of a warp each decode their own code-block, and their scratch arrays
// are interleaved so that element i of lane L lives at base + i * 32 + L. Threads of a warp run the same loop
// positions, so a warp's 32 accesses to element i fall in one 128-byte line. Indexing and pointer arithmetic
// scale by 32; the ported OpenJPEG expressions are used unchanged.
template <typename T, int NL> struct LP {
    T *p;
    __device__ __forceinline__ LP() {}
    __device__ __forceinline__ LP(T *q) : p(q) {}
    __device__ __forceinline__ T &operator[](long long i) const { return p[i * NL]; }
    __device__ __forceinline__ T &operator*() const { return *p; }
    __device__ __forceinline__ LP operator+(long long i) const { return LP(p + i * NL); }
    __device__ __forceinline__ LP operator-(long long i) const { return LP(p - i * NL); }
    __device__ __forceinline__ LP &operator+=(long long i) { p += i * NL; return *this; }
    __device__ __forceinline__ LP &operator-=(long long i) { p -= i * NL; return *this; }
    __device__ __forceinline__ LP &operator++() { p += NL; return *this; }
    __device__ __forceinline__ LP operator++(int) { LP t = *this; p += NL; return t; }
    __device__ __forceinline__ LP &operator--() { p -= NL; return *this; }
    __device__ __forceinline__ long long operator-(const LP &o) const { return (p - o.p) / NL; }
};
// @@T1_UNIT_BEGIN -- this unit is compiled five times (see _decoder._module): in global memory with 32 code-blocks
// per warp, interleaved (t1_decode), in global memory with one and with eight code-blocks per warp (t1_decode_wpb,
// t1_decode_wpb8), and in shared memory with 32-bit and 16-bit storage (t1_decode_smem, t1_decode_smem16, the latter for code-blocks whose
// magnitudes stay below 2^14). The arithmetic is the same int arithmetic; only where the scratch arrays live, their
// layout and element type differ.
typedef LP<T1_DATA_T, T1_LANES> DATAP;

// The next code-block of a slot. With one code-block per warp (t1_decode_wpb) a queue: code-blocks are sorted
// longest first, each warp starts on its own and then takes the next one not yet taken (t1_queue[0], a counter
// the host allocates and zeroes for this launch alone: decodes that overlap, from several host threads or streams,
// each have their own), so the longest ones start first and no warp waits behind a fixed stride. Otherwise the
// next stride.
// Which warp decodes a code-block changes nothing in its decode. (T1_NO_QUEUE: the fixed stride, for comparison.)
static __device__ __forceinline__ int ej_next_k(int k, int nslots, int *t1_queue)
{
#if defined(T1_WPB) && T1_CPW == 1 && !defined(T1_NO_QUEUE)
    int n = 0;
    if ((threadIdx.x & 31) == 0) n = atomicAdd(t1_queue, 1);
    return nslots + __shfl_sync(0xffffffffu, n, 0);
#else
    (void)t1_queue;
    return k + nslots;
#endif
}
typedef LP<opj_flag_t, T1_LANES> FLAGP;

typedef struct opj_t1 {
    opj_mqc_t mqc;
    DATAP data;
    FLAGP flags;
    OPJ_UINT32 w;
    OPJ_UINT32 h;
    void *cinfo;
} opj_t1_t;

#include "_t1_port.cuh"

// ---------------------------------------------------------------------------------------------------------
// MQ decoder initialisation (mqc.c). The gathered code-block buffer has 0xFF 0xFF after every segment, which is
// exactly what opj_mqc_init_dec_common writes there (and restores afterwards), so no write is needed here.
__device__ static void ej_mqc_resetstates(opj_mqc_t *mqc)
{
    for (int i = 0; i < MQC_NUMCTXS; i++) mqc->ctxs[i] = 0;
}
__device__ static void ej_mqc_setstate(opj_mqc_t *mqc, OPJ_UINT32 ctxno, OPJ_UINT32 msb, OPJ_INT32 prob)
{
    mqc->ctxs[ctxno] = (OPJ_BYTE)(msb + (OPJ_UINT32)(prob << 1));
}
__device__ static void ej_mqc_init_dec(opj_mqc_t *mqc, const OPJ_BYTE *bp, OPJ_UINT32 len)
{
    mqc->start = bp;
    mqc->end = bp + len;
    mqc->bp = bp;
    opj_mqc_setcurctx(mqc, 0);
    mqc->end_of_byte_stream_counter = 0;
    if (len == 0) {
        mqc->c = 0xff << 16;
    } else {
        mqc->c = (OPJ_UINT32)(*mqc->bp << 16);
    }
    opj_mqc_bytein_macro(mqc, mqc->c, mqc->ct);
    mqc->c <<= 7;
    mqc->ct -= 7;
    mqc->a = 0x8000;
}
__device__ static void ej_mqc_raw_init_dec(opj_mqc_t *mqc, const OPJ_BYTE *bp, OPJ_UINT32 len)
{
    mqc->start = bp;
    mqc->end = bp + len;
    mqc->bp = bp;
    mqc->c = 0;
    mqc->ct = 0;
}

// ---------------------------------------------------------------------------------------------------------
// Tier-1: one thread per code-block (t1.c opj_t1_decode_cblk + opj_t1_clbl_decode_processor, whole-tile case).
//
// Inputs per code-block: rectangle size (w, h), band number, numbps (as T2 decoded it, uint32 semantics),
// segment lengths / pass counts, and the gathered data (segments laid end to end, each followed by FF FF).
// Output: the coefficients /2 (reversible, C truncation) after ROI scaling, written into the tile component
// buffer at OpenJPEG's subband position (ox, oy), row stride `stride`.
#define T1_DATA_CAP 4096
#define T1_BLOCK 64                   // threads per block of t1_decode (the host launches exactly this)
#define T1_BLOCK_MAX 64
#define T1_FLAGS_CAP 3080

#ifndef T1_MINBLOCKS
#define T1_MINBLOCKS 20                // 48 registers: more resident warps (measured faster than 8, 12 and 16)
#endif
extern "C" __global__ void __launch_bounds__(T1_BLOCK_U, T1_MINBLOCKS_U) t1_decode(
    int ncb, const int *__restrict__ cb_order, const int *__restrict__ cb_w, const int *__restrict__ cb_h,
    const int *__restrict__ cb_band,
    const unsigned *__restrict__ cb_numbps, const int *__restrict__ cb_nsegs,
    const int *__restrict__ cb_seg0, const unsigned *__restrict__ seg_len, const int *__restrict__ seg_passes,
    const long long *__restrict__ cb_data_off, const OPJ_BYTE *__restrict__ gathered,
    const int *__restrict__ cb_style, const int *__restrict__ cb_roishift, const int *__restrict__ cb_reversible,
    const float *__restrict__ cb_halfstep,
    const long long *__restrict__ cb_out, const int *__restrict__ cb_stride, int *__restrict__ out,
    T1_DATA_T *__restrict__ scratch_data, unsigned *__restrict__ scratch_flags, unsigned *__restrict__ err,
    int smem_data_words, int *__restrict__ t1_queue)
{
#ifdef T1_WPB
    // T1_CPW code-blocks per warp (default one): the first lane of each group of 32 / T1_CPW lanes decodes (little
    // divergence between code-blocks in a warp, many warps resident to hide memory latency); its scratch is
    // contiguous, and the group's lanes share the clearing and the output
#ifndef T1_CPW
#define T1_CPW 1
#endif
    const int T1_G = 32 / T1_CPW;
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) / T1_G;
    const int nslots = (gridDim.x * blockDim.x) / T1_G;
    const unsigned gmask = (T1_G == 32) ? 0xffffffffu
                                        : (((1u << T1_G) - 1u) << (((threadIdx.x & 31) / T1_G) * T1_G));
#else
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int nslots = gridDim.x * blockDim.x;
#endif
    // the lookup tables and MQ states, copied to shared memory once per block (same contents as g_*)
    __shared__ OPJ_BYTE s_ctxs[T1_BLOCK_MAX * 20];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) s_lut_ctxno_zc[i] = g_lut_ctxno_zc[i];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) { s_lut_ctxno_sc[i] = g_lut_ctxno_sc[i]; s_lut_spb[i] = g_lut_spb[i]; }
    for (int i = threadIdx.x; i < 94; i += blockDim.x) s_mqc_states[i] = g_mqc_states[i];
    __syncthreads();
#ifdef T1_WPB
    // the group's lanes clear the scratch arrays and write the output; its first lane alone runs the MQ decode
    const OPJ_UINT32 lane = threadIdx.x % T1_G, NLW = T1_G;
#define T1_WSYNC() __syncwarp(gmask)
#else
    const OPJ_UINT32 lane = 0, NLW = 1;
#define T1_WSYNC() ((void)0)
#endif
    opj_t1_t t1s;
    opj_t1_t *t1 = &t1s;
    opj_mqc_t *mqc = &(t1->mqc);
    mqc->ctxs = s_ctxs + threadIdx.x * 20;
#ifdef T1_SMEM
    {
        extern __shared__ unsigned t1_smem[];
        t1->data = DATAP(reinterpret_cast<T1_DATA_T *>(t1_smem));
        t1->flags = FLAGP(t1_smem + smem_data_words);
        (void)scratch_data; (void)scratch_flags;
    }
#else
    {
        const long long warp = slot / T1_LANES, lane = slot % T1_LANES;
        t1->data = DATAP(scratch_data + warp * (long long)T1_DATA_CAP * T1_LANES + lane);
        t1->flags = FLAGP(scratch_flags + warp * (long long)T1_FLAGS_CAP * T1_LANES + lane);
    }
#endif
    t1->cinfo = 0;
    // code-blocks in cb_order: sorted on the host so that the 32 lanes of a warp get blocks with the same
    // number of passes, bit-planes and size, and run the same pass code at the same positions (no divergence,
    // coalesced scratch accesses). The order changes nothing in any block's own decode.
    for (int k = slot; k < ncb; k = ej_next_k(k, nslots, t1_queue)) {
        const int cb = cb_order[k];
        const OPJ_UINT32 w = (OPJ_UINT32)cb_w[cb], h = (OPJ_UINT32)cb_h[cb];
        if (w == 0 || h == 0) continue;
        const OPJ_UINT32 orient = (OPJ_UINT32)cb_band[cb];
        const OPJ_UINT32 cblksty = (OPJ_UINT32)cb_style[cb];
        const OPJ_UINT32 roishift = (OPJ_UINT32)cb_roishift[cb];
        // opj_t1_allocate_buffers (the same final contents; with T1_WPB the warp's lanes share the stores)
        for (OPJ_UINT32 i = lane; i < w * h; i += NLW) t1->data[i] = 0;
        {
            OPJ_UINT32 flags_stride = w + 2U;
            OPJ_UINT32 flags_height = (h + 3U) / 4U;
            OPJ_UINT32 flagssize = (flags_height + 2U) * flags_stride;
            const OPJ_UINT32 top = 0, bot = (flags_height + 1) * flags_stride, part = flags_height * flags_stride;
            OPJ_UINT32 v = 0;
            if (h % 4 == 1) v |= T1_PI_1 | T1_PI_2 | T1_PI_3;
            else if (h % 4 == 2) v |= T1_PI_2 | T1_PI_3;
            else if (h % 4 == 3) v |= T1_PI_3;
            // zeros, then the guard rows above and below and the partial last stripe (rows written once each)
            for (OPJ_UINT32 i = lane; i < flagssize; i += NLW) {
                opj_flag_t f = 0;
                if (i < top + flags_stride || (i >= bot && i < bot + flags_stride))
                    f = (T1_PI_0 | T1_PI_1 | T1_PI_2 | T1_PI_3);
                else if ((h % 4) && i >= part && i < part + flags_stride)
                    f = v;
                t1->flags[i] = f;
            }
            t1->w = w;
            t1->h = h;
        }
        // opj_t1_decode_cblk
        mqc->lut_ctxno_zc_orient = s_lut_ctxno_zc + (orient << 9);
        const OPJ_UINT32 numbps = cb_numbps[cb];
        OPJ_INT32 bpno_plus_one = (OPJ_INT32)(roishift + numbps);
        const int nsegs = cb_nsegs[cb];
        if (bpno_plus_one >= 31) {
            atomicOr(&err[0], E_BPNO);   // OpenJPEG returns before decoding and never copies this block
            T1_WSYNC();
            continue;
        }
        OPJ_UINT32 passtype = 2;
        T1_WSYNC();                                   // the cleared arrays, visible to lane 0
        if (lane == 0) {
        ej_mqc_resetstates(mqc);
        ej_mqc_setstate(mqc, T1_CTXNO_UNI, 0, 46);
        ej_mqc_setstate(mqc, T1_CTXNO_AGG, 0, 3);
        ej_mqc_setstate(mqc, T1_CTXNO_ZC, 0, 4);
        if (nsegs > 0) {
            const OPJ_BYTE *cblkdata = gathered + cb_data_off[cb];
            unsigned long long idx = 0;
            const int s0 = cb_seg0[cb];
            for (int segno = 0; segno < nsegs; ++segno) {
                const OPJ_UINT32 len = seg_len[s0 + segno];
                const int real_num_passes = seg_passes[s0 + segno];
                OPJ_BYTE type = ((bpno_plus_one <= ((OPJ_INT32)(numbps)) - 4) && (passtype < 2) &&
                                 (cblksty & J2K_CCP_CBLKSTY_LAZY)) ? T1_TYPE_RAW : T1_TYPE_MQ;
                if (type == T1_TYPE_RAW) ej_mqc_raw_init_dec(mqc, cblkdata + idx, len);
                else ej_mqc_init_dec(mqc, cblkdata + idx, len);
                idx += (unsigned long long)len + 2;       // + the FF FF after each segment
                for (int passno = 0; (passno < real_num_passes) && (bpno_plus_one >= 1); ++passno) {
                    switch (passtype) {
                    case 0:
                        if (type == T1_TYPE_RAW) opj_t1_dec_sigpass_raw(t1, bpno_plus_one, (OPJ_INT32)cblksty);
                        else opj_t1_dec_sigpass_mqc(t1, bpno_plus_one, (OPJ_INT32)cblksty);
                        break;
                    case 1:
                        if (type == T1_TYPE_RAW) opj_t1_dec_refpass_raw(t1, bpno_plus_one);
                        else opj_t1_dec_refpass_mqc(t1, bpno_plus_one);
                        break;
                    case 2:
                        opj_t1_dec_clnpass(t1, bpno_plus_one, (OPJ_INT32)cblksty);
                        break;
                    }
                    if ((cblksty & J2K_CCP_CBLKSTY_RESET) && type == T1_TYPE_MQ) {
                        ej_mqc_resetstates(mqc);
                        ej_mqc_setstate(mqc, T1_CTXNO_UNI, 0, 46);
                        ej_mqc_setstate(mqc, T1_CTXNO_AGG, 0, 3);
                        ej_mqc_setstate(mqc, T1_CTXNO_ZC, 0, 4);
                    }
                    if (++passtype == 3) {
                        passtype = 0;
                        bpno_plus_one--;
                    }
                }
            }
            // PTERM check (OpenJPEG only warns; we decline) on the last segment's decoder
            if (cblksty & J2K_CCP_CBLKSTY_PTERM) {
                if (mqc->bp + 2 < mqc->end || mqc->end_of_byte_stream_counter > 2) atomicOr(&err[0], E_PTERM);
            }
        }
        }                                             // lane 0
        T1_WSYNC();                                   // the decoded coefficients, visible to every lane
        // opj_t1_clbl_decode_processor: ROI scaling, then /2 into the tile buffer (each element on its own)
        DATAP datap = t1->data;
        if (roishift) {
            if (roishift >= 31) {
                for (OPJ_UINT32 i = lane; i < w * h; i += NLW) datap[i] = 0;
            } else {
                OPJ_INT32 thresh = 1 << roishift;
                for (OPJ_UINT32 i = lane; i < w * h; i += NLW) {
                    OPJ_INT32 val = datap[i];
                    OPJ_INT32 mag = abs(val);
                    if (mag >= thresh) {
                        mag >>= roishift;
                        datap[i] = val < 0 ? -mag : mag;
                    }
                }
            }
            T1_WSYNC();
        }
        int *tiledp = out + cb_out[cb];
        const int stride = cb_stride[cb];
        if (cb_reversible[cb]) {
            for (OPJ_UINT32 j = 0; j < h; ++j)
                for (OPJ_UINT32 i = lane; i < w; i += NLW) tiledp[(long long)j * stride + i] = datap[j * w + i] / 2;
        } else {
            // irreversible: OPJ_FLOAT32 tmp = ((OPJ_FLOAT32)(*datap)) * stepsize, stepsize = 0.5f * band->stepsize
            // (computed on the host); the float's bits are stored in the int32 tile buffer, as OpenJPEG does
            const float st = cb_halfstep[cb];
            for (OPJ_UINT32 j = 0; j < h; ++j)
                for (OPJ_UINT32 i = lane; i < w; i += NLW)
                    tiledp[(long long)j * stride + i] = __float_as_int(__fmul_rn(__int2float_rn(datap[j * w + i]), st));
        }
        T1_WSYNC();                                   // the scratch is cleared for the next block only after this
    }
}
#undef T1_WSYNC

// ---------------------------------------------------------------------------------------------------------
// @@T1_UNIT_END

// Tier-2 on the GPU (fallback when the native helper is missing): one thread per tile; see _t2_core.h.
#include "_t2_core.h"
extern "C" __global__ void t2_decode(
    int ntiles, const long long *__restrict__ tile_data_off, const long long *__restrict__ tile_data_len,
    const OPJ_BYTE *__restrict__ tiledata,
    const int *__restrict__ tile_pk0, const int *__restrict__ tile_npk, const int *__restrict__ pk,   // pk: c,r,k,l
    const int *__restrict__ tile_tc0, const int *__restrict__ tile_sop, const int *__restrict__ tile_eph,
    const int *__restrict__ tc_res0, const int *__restrict__ tc_style,
    const int *__restrict__ res_band0, const int *__restrict__ res_nbands,
    const int *__restrict__ band_prc0, const int *__restrict__ band_empty, const int *__restrict__ band_numbps,
    const int *__restrict__ prc_cw, const int *__restrict__ prc_ch, const int *__restrict__ prc_cb0,
    const long long *__restrict__ prc_node0, int *__restrict__ tgt_incl_value, int *__restrict__ tgt_incl_low,
    int *__restrict__ tgt_imsb_value, int *__restrict__ tgt_imsb_low,
    // per code-block state and results
    int segcap, unsigned *__restrict__ cb_numbps, int *__restrict__ cb_numlenbits, int *__restrict__ cb_numsegs,
    int *__restrict__ cb_numnew, unsigned *__restrict__ seg_len, int *__restrict__ seg_passes,
    int *__restrict__ seg_max, int *__restrict__ seg_new, unsigned *__restrict__ seg_newlen,
    // chunks: per code-block linked list in packet order
    long long chunkcap, unsigned long long *__restrict__ chunk_count, long long *__restrict__ chunk_off,
    unsigned *__restrict__ chunk_len, long long *__restrict__ chunk_next, long long *__restrict__ cb_chunk_head,
    long long *__restrict__ cb_chunk_tail, unsigned *__restrict__ err)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ntiles) return;
    ej_t2_tile(t, tile_data_off, tile_data_len, tiledata, tile_pk0, tile_npk, pk, tile_tc0, tile_sop, tile_eph, tc_res0, tc_style, res_band0, res_nbands, band_prc0, band_empty, band_numbps, prc_cw, prc_ch, prc_cb0, prc_node0, tgt_incl_value, tgt_incl_low, tgt_imsb_value, tgt_imsb_low, segcap, cb_numbps, cb_numlenbits, cb_numsegs, cb_numnew, seg_len, seg_passes, seg_max, seg_new, seg_newlen, chunkcap, chunk_count, chunk_off, chunk_len, chunk_next, cb_chunk_head, cb_chunk_tail, err);
}

// Gather: per code-block, its chunks concatenated, then split into segments with FF FF after each segment.
// One thread per code-block (the byte copies are small); dst offsets from a host-side prefix sum of
// (total length + 2 * nsegs).
extern "C" __global__ void gather_cblk(int ncb, const long long *__restrict__ cb_chunk_head,
                                       const long long *__restrict__ chunk_next, const long long *__restrict__ chunk_off,
                                       const unsigned *__restrict__ chunk_len, const OPJ_BYTE *__restrict__ tiledata,
                                       const int *__restrict__ cb_numsegs, int segcap,
                                       const unsigned *__restrict__ seg_len, const long long *__restrict__ cb_dst,
                                       OPJ_BYTE *__restrict__ dst)
{
    // one warp per code-block: the walk over chunks and segments is the same in every lane (uniform), and the
    // 32 lanes copy each piece together
    const int cb = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (cb >= ncb) return;
    const int nsegs = cb_numsegs[cb];
    if (nsegs <= 0) return;
    OPJ_BYTE *o = dst + cb_dst[cb];
    long long ch = cb_chunk_head[cb];
    unsigned in_chunk = 0;      // bytes already taken from the current chunk
    for (int s = 0; s < nsegs; ++s) {
        unsigned need = seg_len[(long long)cb * segcap + s];
        while (need > 0 && ch >= 0) {
            const unsigned avail = chunk_len[ch] - in_chunk;
            const unsigned k = avail < need ? avail : need;
            const OPJ_BYTE *sp = tiledata + chunk_off[ch] + in_chunk;
            for (unsigned i = lane; i < k; i += 32) o[i] = sp[i];
            o += k;
            need -= k;
            in_chunk += k;
            if (in_chunk == chunk_len[ch]) { ch = chunk_next[ch]; in_chunk = 0; }
        }
        if (lane == 0) { o[0] = 0xFF; o[1] = 0xFF; }
        o += 2;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Inverse 5/3 DWT (dwt.c opj_dwt_decode_tile / opj_idwt53_h / opj_idwt53_v), one level, one direction.
// The level's region is rh x rw at the top-left of the tile component's buffer (row stride `stride`): first the
// rows (low part in [0, sn), high part in [sn, sn + dn)), then the columns. Each line is done by one thread,
// in a scratch line, with OpenJPEG's equations and its special cases for lengths 1 and 2.
// The 5/3 lifting steps. The sums are int32 as in dwt.c; when one leaves the int32 range, OpenJPEG's own code
// paths disagree (its SIMD and plain C code use different formulas at the ends of a line, equal only without
// overflow), so the file is declined (E_OVERFLOW). Never seen outside crafted files: it needs magnitudes near 2^30.
__device__ __forceinline__ int ej53_lo(int s, int a, int b, unsigned *err)
{
    const long long t = (long long)a + b + 2;
    if (t != (long long)(int)t) atomicOr(err, E_OVERFLOW);
    return (int)((unsigned)s - (unsigned)((int)t >> 2));
}
__device__ __forceinline__ int ej53_hi(int d, int a, int b, unsigned *err)
{
    const long long t = (long long)a + b;
    if (t != (long long)(int)t) atomicOr(err, E_OVERFLOW);
    return (int)((unsigned)d + (unsigned)((int)t >> 1));
}

__device__ static void ej_idwt53_line(const int *in_low, const int *in_high, int lstep, int sn, int dn, int cas,
                                      int *out, int ostep, unsigned *__restrict__ err)
{
    // The lifting steps of opj_idwt53_h / opj_idwt53_v (and their cas0 / cas1 / len 1 / len 2 cases), written
    // as the two passes they compute: first every low (s) sample, then every high (d) sample from the new s.
    // Symmetric extension at both ends; integer shifts as in dwt.c; checked against OpenJPEG's stage dumps.
    const int len = sn + dn;
    if (cas == 0) {
        if (len <= 1) {
            if (len == 1) out[0] = in_low[0];      // unmodified value
            return;
        }
        for (int i = 0; i < sn; ++i) {
            const int dl = in_high[(i > 0 ? i - 1 : 0) * lstep];
            const int dr = in_high[(i < dn ? i : dn - 1) * lstep];
            out[(2 * i) * ostep] = ej53_lo(in_low[i * lstep], dl, dr, err);
        }
        for (int i = 0; i < dn; ++i) {
            const int sl = out[(2 * i) * ostep];
            const int sr = out[(2 * (i + 1 < sn ? i + 1 : sn - 1)) * ostep];
            out[(2 * i + 1) * ostep] = ej53_hi(in_high[i * lstep], sl, sr, err);
        }
    } else {
        if (len == 1) {
            out[0] = in_low[0] / 2;                // tiledp[0] /= 2 (C truncation); sn = 0 so this is the sample
            return;
        }
        for (int i = 0; i < sn; ++i) {
            const int d0 = in_high[i * lstep];
            const int d1 = in_high[(i + 1 < dn ? i + 1 : dn - 1) * lstep];
            out[(2 * i + 1) * ostep] = ej53_lo(in_low[i * lstep], d0, d1, err);
        }
        for (int i = 0; i < dn; ++i) {
            const int sl = out[(2 * (i > 0 ? i - 1 : 0) + 1) * ostep];
            const int sr = out[(2 * (i < sn ? i : sn - 1) + 1) * ostep];
            out[(2 * i) * ostep] = ej53_hi(in_high[i * lstep], sl, sr, err);
        }
    }
}

extern "C" __global__ void idwt53_rows(int *__restrict__ buf, long long stride, int rw, int rh, int sn, int cas,
                                       int *__restrict__ tmp, unsigned *__restrict__ err)
{
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= rh) return;
    int *row = buf + (long long)y * stride;
    int *t = tmp + (long long)y * rw;
    ej_idwt53_line(row, row + sn, 1, sn, rw - sn, cas, t, 1, err);
    for (int i = 0; i < rw; ++i) row[i] = t[i];
}

// ---------------------------------------------------------------------------------------------------------
// Batched versions: one launch per DWT level and direction for every tile component that has that level, and one
// launch for the whole finish step. Same arithmetic as the per-tile kernels above.

// rows: one block per (tile component, row); job arrays give the tile component of each block and the row
// rows: lo is where the low part of the row is read from (the row itself, or the second buffer when the previous
// level's columns left their result there)
static __device__ __forceinline__ void ej_rows53(int *row, const int *lo, int rw, int sn, int cas, unsigned *err)
{
    extern __shared__ int X[];
    const int dn = rw - sn;
    for (int i = threadIdx.x; i < sn; i += blockDim.x) X[cas + 2 * i] = lo[i];
    for (int i = threadIdx.x; i < dn; i += blockDim.x) X[1 - cas + 2 * i] = row[sn + i];
    __syncthreads();
    if (cas == 0) {
        if (rw > 1) {
            for (int i = threadIdx.x; i < sn; i += blockDim.x) {
                const int dl = X[2 * (i > 0 ? i - 1 : 0) + 1];
                const int dr = X[2 * (i < dn ? i : dn - 1) + 1];
                X[2 * i] = ej53_lo(X[2 * i], dl, dr, err);
            }
            __syncthreads();
            for (int i = threadIdx.x; i < dn; i += blockDim.x) {
                const int sl = X[2 * i];
                const int sr = X[2 * (i + 1 < sn ? i + 1 : sn - 1)];
                X[2 * i + 1] = ej53_hi(X[2 * i + 1], sl, sr, err);
            }
        }
    } else {
        if (rw == 1) {
            if (threadIdx.x == 0) X[0] = X[0] / 2;
        } else {
            for (int i = threadIdx.x; i < sn; i += blockDim.x) {
                const int d0 = X[2 * i];
                const int d1 = X[2 * (i + 1 < dn ? i + 1 : dn - 1)];
                X[2 * i + 1] = ej53_lo(X[2 * i + 1], d0, d1, err);
            }
            __syncthreads();
            for (int i = threadIdx.x; i < dn; i += blockDim.x) {
                const int sl = X[2 * (i > 0 ? i - 1 : 0) + 1];
                const int sr = X[2 * (i < sn ? i : sn - 1) + 1];
                X[2 * i] = ej53_hi(X[2 * i], sl, sr, err);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rw; i += blockDim.x) row[i] = X[i];
}


extern "C" __global__ void idwt53_rows_batch(int *__restrict__ buf, const int *__restrict__ job_tc,
                                             const int *__restrict__ job_y, const long long *__restrict__ tc_off,
                                             const int *__restrict__ tc_stride, const int *__restrict__ tc_rw,
                                             const int *__restrict__ tc_sn, const int *__restrict__ tc_cas,
                                             unsigned *__restrict__ err)
{
    const int tc = job_tc[blockIdx.x];
    int *row = buf + tc_off[tc] + (long long)job_y[blockIdx.x] * tc_stride[tc];
    ej_rows53(row, row, tc_rw[tc], tc_sn[tc], tc_cas[tc], err);
}

// the same when the previous level's columns left their result in ll (the second buffer, same layout): the low part
// of the rows inside that level (y < vsn) is read from ll; the row is written to buf
extern "C" __global__ void idwt53_rows_ll(int *__restrict__ buf, const int *__restrict__ ll,
                                          const int *__restrict__ job_tc, const int *__restrict__ job_y,
                                          const long long *__restrict__ tc_off, const int *__restrict__ tc_stride,
                                          const int *__restrict__ tc_rw, const int *__restrict__ tc_sn,
                                          const int *__restrict__ tc_cas, const int *__restrict__ tc_vsn,
                                          unsigned *__restrict__ err)
{
    const int tc = job_tc[blockIdx.x];
    const int y = job_y[blockIdx.x];
    const long long ro = tc_off[tc] + (long long)y * tc_stride[tc];
    int *row = buf + ro;
    ej_rows53(row, y < tc_vsn[tc] ? ll + ro : row, tc_rw[tc], tc_sn[tc], tc_cas[tc], err);
}

// columns: one thread per (tile component, column)
extern "C" __global__ void idwt53_cols_batch(int *__restrict__ buf, int *__restrict__ tmp, int njobs,
                                             const int *__restrict__ job_tc, const int *__restrict__ job_x,
                                             const long long *__restrict__ tc_off, const int *__restrict__ tc_stride,
                                             const int *__restrict__ tc_rw, const int *__restrict__ tc_rh,
                                             const int *__restrict__ tc_sn, const int *__restrict__ tc_cas,
                                             unsigned *__restrict__ err)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= njobs) return;
    const int tc = job_tc[j], x = job_x[j];
    const long long stride = tc_stride[tc];
    const int rw = tc_rw[tc], rh = tc_rh[tc], sn = tc_sn[tc];
    int *col = buf + tc_off[tc] + x;
    int *t = tmp + tc_off[tc] + x;          // same layout as buf (rows of `stride`)
    ej_idwt53_line(col, col + (long long)sn * stride, (int)stride, sn, rh - sn, tc_cas[tc], t, (int)stride, err);
    for (int i = 0; i < rh; ++i) col[(long long)i * stride] = t[(long long)i * stride];
    (void)rw;
}

// columns, one thread per (tile component, column), result left in tmp (same layout; no copy back). The lifting of
// ej_idwt53_line in one pass down the column: each low sample s'_i as soon as its operands are read, each high
// sample d'_i as soon as s'_i and its neighbour exist; the same operations on the same operands (integer, exact).
extern "C" __global__ void idwt53_cols_tmp(const int *__restrict__ buf, int *__restrict__ tmp, int njobs,
                                           const int *__restrict__ job_tc, const int *__restrict__ job_x,
                                           const long long *__restrict__ tc_off, const int *__restrict__ tc_stride,
                                           const int *__restrict__ tc_rh, const int *__restrict__ tc_sn,
                                           const int *__restrict__ tc_cas, unsigned *__restrict__ err)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= njobs) return;
    const int tc = job_tc[j], x = job_x[j];
    const long long st = tc_stride[tc];
    const int len = tc_rh[tc], sn = tc_sn[tc], dn = len - sn, cas = tc_cas[tc];
    const int *L = buf + tc_off[tc] + x;
    const int *H = L + (long long)sn * st;
    int *o = tmp + tc_off[tc] + x;
    if (cas == 0) {
        if (len <= 1) {
            if (len == 1) o[0] = L[0];
            return;
        }
        int sp = 0;                                          // s'_(i-1)
        for (int i = 0; i < sn; ++i) {
            const int dl = H[(long long)(i > 0 ? i - 1 : 0) * st];
            const int dr = H[(long long)(i < dn ? i : dn - 1) * st];
            const int sc = ej53_lo(L[(long long)i * st], dl, dr, err);
            o[(long long)(2 * i) * st] = sc;
            if (i > 0) o[(long long)(2 * i - 1) * st] = ej53_hi(H[(long long)(i - 1) * st], sp, sc, err);
            sp = sc;
        }
        if (dn == sn) o[(long long)(2 * sn - 1) * st] = ej53_hi(H[(long long)(sn - 1) * st], sp, sp, err);
    } else {
        if (len == 1) {
            o[0] = L[0] / 2;
            return;
        }
        int sp = 0;                                          // s'_(i-1)
        for (int i = 0; i < dn; ++i) {
            int sc = sp;
            if (i < sn) {
                const int d0 = H[(long long)i * st];
                const int d1 = H[(long long)(i + 1 < dn ? i + 1 : dn - 1) * st];
                sc = ej53_lo(L[(long long)i * st], d0, d1, err);
                o[(long long)(2 * i + 1) * st] = sc;
            }
            const int sl = i > 0 ? sp : sc;                  // s'_(max(i-1,0))
            const int sr = sc;                               // s'_(min(i,sn-1))
            o[(long long)(2 * i) * st] = ej53_hi(H[(long long)i * st], sl, sr, err);
            sp = sc;
        }
    }
}

// The finish kernels run over a compact index space: the tile components they have work for, one range each
// (r0: first compact index of each range, rtc: its tile component). The components 1 and 2 of an MCT tile have no
// range (the component-0 thread writes all three), nor do the tile components of the other kernel's kind.
// one output sample at the component's own width (1, 2 or 4 bytes): the value is already clamped to the
// component's range [vmin, vmax], which fits that width (uint8/int8 up to 8 bits, uint16/int16 up to 16)
__device__ __forceinline__ static void ej_store(void *p, int nb, long long idx, int v)
{
    if (nb == 1) static_cast<unsigned char *>(p)[idx] = (unsigned char)v;
    else if (nb == 2) static_cast<unsigned short *>(p)[idx] = (unsigned short)v;
    else static_cast<int *>(p)[idx] = v;
}

__device__ static int ej_range(long long i, int nr, const long long *__restrict__ r0)
{
    int lo = 0, hi = nr - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (r0[mid] <= i) lo = mid; else hi = mid - 1;
    }
    return lo;
}

// finish for the reversible tile components: one thread per sample of their ranges
extern "C" __global__ void finish_all(const int *__restrict__ buf, long long total, int nr,
                                      const long long *__restrict__ r0, const int *__restrict__ rtc,
                                      const long long *__restrict__ tc_off, const int *__restrict__ tc_w,
                                      const int *__restrict__ tc_x0, const int *__restrict__ tc_y0,
                                      const int *__restrict__ tc_comp, const int *__restrict__ tc_mct,
                                      const int *__restrict__ tc_float, const int *__restrict__ tc_cidx,
                                      const int *__restrict__ dc_shift, const int *__restrict__ vmin,
                                      const int *__restrict__ vmax, void *const *__restrict__ dst,
                                      const int *__restrict__ comp_x0, const int *__restrict__ comp_y0,
                                      const int *__restrict__ comp_w, const int *__restrict__ comp_nb)
{
    const long long ic = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (ic >= total) return;
    const int r = ej_range(ic, nr, r0);
    const int tc = rtc[r];
    if (tc_float[tc]) return;                        // irreversible tile components: finish_all97
    const int c = tc_comp[tc];
    const long long k = ic - r0[r];
    const long long i = tc_off[tc] + k;
    const int w = tc_w[tc];
    const int y = (int)(k / w), x = (int)(k % w);
    if (tc_mct[tc]) {
        if (tc_cidx[tc] > 2) {
            // components past the first three: plain path below
        } else if (tc_cidx[tc] != 0) {
            return;                                   // done by the component-0 thread of this tile
        } else {
            const int c0 = buf[i], c1 = buf[tc_off[tc + 1] + k], c2 = buf[tc_off[tc + 2] + k];
            const int g = (int)((unsigned)c0 - (unsigned)((c1 + c2) >> 2));
            const int vals[3] = { (int)((unsigned)c2 + (unsigned)g), g, (int)((unsigned)c1 + (unsigned)g) };
        for (int cc = 0; cc < 3; ++cc) {
                const int tcc = tc + cc;
                const int cg = tc_comp[tcc];              // global component index (a batch holds several images)
                int o = (int)((unsigned)vals[cc] + (unsigned)dc_shift[cg]);
                o = o < vmin[cg] ? vmin[cg] : (o > vmax[cg] ? vmax[cg] : o);
                ej_store(dst[cg], comp_nb[cg], (long long)(tc_y0[tcc] + y - comp_y0[cg]) * comp_w[cg] + (tc_x0[tcc] + x - comp_x0[cg]), o);
            }
            return;
        }
    }
    int o = (int)((unsigned)buf[i] + (unsigned)dc_shift[c]);
    o = o < vmin[c] ? vmin[c] : (o > vmax[c] ? vmax[c] : o);
    ej_store(dst[c], comp_nb[c], (long long)(tc_y0[tc] + y - comp_y0[c]) * comp_w[c] + (tc_x0[tc] + x - comp_x0[c]), o);
}

// ---------------------------------------------------------------------------------------------------------
// Inverse 9/7 (dwt.c opj_dwt_decode_tile_97 / opj_v8dwt_decode), float. Every operation is a separate IEEE
// single-precision add or multiply rounded to nearest (__fadd_rn / __fmul_rn are never fused), in OpenJPEG's
// order:  scale lows by K and highs by two_invK, then four lifting steps
//     w = w + ((l + r) * c)           and at the end of a line   w = w + (l * (c + c)).
// Checked against OpenJPEG's own stage dumps (a development probe, not in this tree) and by the corpus gates.
#define EJ_K        1.230174105f
#define EJ_TWO_INVK 1.625732422f
#define EJ_ALPHA    (-1.586134342f)
#define EJ_BETA     (-0.052980118f)
#define EJ_GAMMA    0.882911075f
#define EJ_DELTA    0.443506852f

// one lifting step on the interleaved line X (element i at X[i * xs]): updates positions start + 2i for i < nb from
// the other band (first sample at other_start, nother samples); m = min(nb, nother - start), as in opj_v8dwt_decode
__device__ static void ej_lift97(float *X, int xs, int start, int nb, int nother, int other_start, float c)
{
    const int m = min(nb, nother - start);
    const int imax = min(nb, m);
    if (imax >= 1) {
        X[start * xs] = __fadd_rn(X[start * xs], __fmul_rn(__fadd_rn(X[other_start * xs], X[(start + 1) * xs]), c));
        for (int i = 1; i < imax; ++i) {
            const int j = start + 2 * i;
            X[j * xs] = __fadd_rn(X[j * xs], __fmul_rn(__fadd_rn(X[(j - 1) * xs], X[(j + 1) * xs]), c));
        }
    }
    if (m >= 0 && m < nb) {
        const float c2 = __fadd_rn(c, c);
        const int j = start + 2 * m;
        X[j * xs] = __fadd_rn(X[j * xs], __fmul_rn(X[(j - 1) * xs], c2));
    }
}

__device__ static void ej_idwt97_line(float *X, int xs, int sn, int dn, int cas)
{
    int a, b;
    if (cas == 0) {
        if (!((dn > 0) || (sn > 1))) return;
        a = 0; b = 1;
    } else {
        if (!((sn > 0) || (dn > 1))) return;
        a = 1; b = 0;
    }
    for (int i = 0; i < sn; ++i) X[(a + 2 * i) * xs] = __fmul_rn(X[(a + 2 * i) * xs], EJ_K);
    for (int i = 0; i < dn; ++i) X[(b + 2 * i) * xs] = __fmul_rn(X[(b + 2 * i) * xs], EJ_TWO_INVK);
    ej_lift97(X, xs, a, sn, dn, b, -EJ_DELTA);
    ej_lift97(X, xs, b, dn, sn, a, -EJ_GAMMA);
    ej_lift97(X, xs, a, sn, dn, b, -EJ_BETA);
    ej_lift97(X, xs, b, dn, sn, a, -EJ_ALPHA);
}

// the same lifting step, every position of it in parallel by the threads of a block (shared-memory line)
__device__ static void ej_lift97_par(float *X, int start, int nb, int nother, int other_start, float c)
{
    const int m = min(nb, nother - start);
    const int imax = min(nb, m);
    for (int i = threadIdx.x; i < imax; i += blockDim.x) {
        const int j = start + 2 * i;
        const float l = (i == 0) ? X[other_start] : X[j - 1];
        X[j] = __fadd_rn(X[j], __fmul_rn(__fadd_rn(l, X[j + 1]), c));
    }
    if (threadIdx.x == 0 && m >= 0 && m < nb) {
        const float c2 = __fadd_rn(c, c);
        const int j = start + 2 * m;
        X[j] = __fadd_rn(X[j], __fmul_rn(X[j - 1], c2));
    }
    __syncthreads();
}

// rows: one block per (tile component, row), the line interleaved in shared memory. lo: where the low part of the
// row is read from (the row itself, or the second buffer when the previous level's columns left their result there)
static __device__ __forceinline__ void ej_rows97(float *row, const float *lo, int rw, int sn, int cas)
{
    extern __shared__ float XF[];
    const int dn = rw - sn;
    for (int i = threadIdx.x; i < sn; i += blockDim.x) XF[cas + 2 * i] = lo[i];
    for (int i = threadIdx.x; i < dn; i += blockDim.x) XF[1 - cas + 2 * i] = row[sn + i];
    __syncthreads();
    int a, b;
    bool run = true;
    if (cas == 0) { run = (dn > 0) || (sn > 1); a = 0; b = 1; }
    else { run = (sn > 0) || (dn > 1); a = 1; b = 0; }
    if (run) {
        for (int i = threadIdx.x; i < sn; i += blockDim.x) XF[a + 2 * i] = __fmul_rn(XF[a + 2 * i], EJ_K);
        for (int i = threadIdx.x; i < dn; i += blockDim.x) XF[b + 2 * i] = __fmul_rn(XF[b + 2 * i], EJ_TWO_INVK);
        __syncthreads();
        ej_lift97_par(XF, a, sn, dn, b, -EJ_DELTA);
        ej_lift97_par(XF, b, dn, sn, a, -EJ_GAMMA);
        ej_lift97_par(XF, a, sn, dn, b, -EJ_BETA);
        ej_lift97_par(XF, b, dn, sn, a, -EJ_ALPHA);
    }
    for (int i = threadIdx.x; i < rw; i += blockDim.x) row[i] = XF[i];
}

extern "C" __global__ void idwt97_rows_batch(int *__restrict__ buf, const int *__restrict__ job_tc,
                                             const int *__restrict__ job_y, const long long *__restrict__ tc_off,
                                             const int *__restrict__ tc_stride, const int *__restrict__ tc_rw,
                                             const int *__restrict__ tc_sn, const int *__restrict__ tc_cas)
{
    const int tc = job_tc[blockIdx.x];
    float *row = reinterpret_cast<float *>(buf + tc_off[tc] + (long long)job_y[blockIdx.x] * tc_stride[tc]);
    ej_rows97(row, row, tc_rw[tc], tc_sn[tc], tc_cas[tc]);
}

// the same when the previous level's columns left their result in ll (the second buffer, same layout) without a copy
// back: the low part of the rows inside that level (y < vsn) is read from ll; the row is written to buf
extern "C" __global__ void idwt97_rows_ll(int *__restrict__ buf, const int *__restrict__ ll,
                                          const int *__restrict__ job_tc, const int *__restrict__ job_y,
                                          const long long *__restrict__ tc_off, const int *__restrict__ tc_stride,
                                          const int *__restrict__ tc_rw, const int *__restrict__ tc_sn,
                                          const int *__restrict__ tc_cas, const int *__restrict__ tc_vsn)
{
    const int tc = job_tc[blockIdx.x];
    const int y = job_y[blockIdx.x];
    const long long ro = tc_off[tc] + (long long)y * tc_stride[tc];
    float *row = reinterpret_cast<float *>(buf + ro);
    const float *lo = y < tc_vsn[tc] ? reinterpret_cast<const float *>(ll + ro) : row;
    ej_rows97(row, lo, tc_rw[tc], tc_sn[tc], tc_cas[tc]);
}

// rows too long for shared memory, and columns: one thread per line, interleaved into tmp (same layout as buf)
extern "C" __global__ void idwt97_lines_batch(int *__restrict__ buf, int *__restrict__ tmp, int njobs, int vertical,
                                              const int *__restrict__ job_tc, const int *__restrict__ job_k,
                                              const long long *__restrict__ tc_off, const int *__restrict__ tc_stride,
                                              const int *__restrict__ tc_len, const int *__restrict__ tc_sn,
                                              const int *__restrict__ tc_cas)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= njobs) return;
    const int tc = job_tc[j], k = job_k[j];
    const long long stride = tc_stride[tc];
    const int n = tc_len[tc], sn = tc_sn[tc], dn = n - sn, cas = tc_cas[tc];
    // vertical: line = column k, element step `stride`; horizontal: line = row k, element step 1
    const long long base = tc_off[tc] + (vertical ? k : (long long)k * stride);
    const long long st = vertical ? stride : 1;
    float *L = reinterpret_cast<float *>(buf + base);
    float *T = reinterpret_cast<float *>(tmp + base);
    for (int i = 0; i < sn; ++i) T[(cas + 2 * i) * st] = L[i * st];
    for (int i = 0; i < dn; ++i) T[(1 - cas + 2 * i) * st] = L[(sn + i) * st];
    ej_idwt97_line(T, (int)st, sn, dn, cas);
    for (int i = 0; i < n; ++i) L[i * st] = T[i * st];
}

// columns, tiled: one block per (tile component, 32 columns, C97_TY output rows), 32 x 8 threads. The tile and a
// halo of C97_H interleaved rows on each side are lifted in shared memory; each lifting step can only be computed
// one row further in from a halo edge than the step before, so after the four steps the tile's own rows are exact.
// Every sample sees the same operations, operands and order as ej_idwt97_line (opj_v8dwt_decode):
//   scale: low (parity cas) * K, high * two_invK;   step on parity par: at p < n-1   X[p] += (L + X[p+1]) * c,
//   L = X[1] at p = 0 else X[p-1];   at p = n-1 (n >= 2)   X[p] += X[p-1] * (c + c).
// (In opj_v8dwt_decode the first update of a band uses X[other_start], which is X[1] at p = 0 and X[p-1] at
// p = 1, and the end-of-line update of a band falls exactly on its position n-1.) The result goes to tmp at the
// same place; idwt97_cols_back copies it to buf once every block has read its source rows.
#define C97_TY 64
#define C97_H  4
extern "C" __global__ void __launch_bounds__(256) idwt97_cols_tiled(
    const int *__restrict__ buf, int *__restrict__ tmp, int njobs, const int *__restrict__ job_tc,
    const int *__restrict__ job_x, const int *__restrict__ job_y, const long long *__restrict__ tc_off,
    const int *__restrict__ tc_stride, const int *__restrict__ tc_rw, const int *__restrict__ tc_len,
    const int *__restrict__ tc_sn, const int *__restrict__ tc_cas)
{
    __shared__ float S[C97_TY + 2 * C97_H][32];
    const int jb = blockIdx.x;
    const int tc = job_tc[jb];
    const int x = job_x[jb] + threadIdx.x, y0 = job_y[jb];
    const int n = tc_len[tc], sn = tc_sn[tc], dn = n - sn, cas = tc_cas[tc];
    const long long stride = tc_stride[tc];
    const int lo = max(y0 - C97_H, 0), hi = min(y0 + C97_TY + C97_H, n);
    const bool colok = x < tc_rw[tc];
    const float *L = reinterpret_cast<const float *>(buf + tc_off[tc]) + x;
    for (int p = lo + (int)threadIdx.y; p < hi; p += blockDim.y) {
        float v = 0.0f;
        if (colok) {
            const int src = (((p - cas) & 1) == 0) ? ((p - cas) >> 1) : (sn + ((p - (1 - cas)) >> 1));
            v = L[(long long)src * stride];
        }
        S[p - lo][threadIdx.x] = v;
    }
    __syncthreads();
    const bool run = (cas == 0) ? ((dn > 0) || (sn > 1)) : ((sn > 0) || (dn > 1));
    if (run) {
        for (int p = lo + (int)threadIdx.y; p < hi; p += blockDim.y)
            S[p - lo][threadIdx.x] = __fmul_rn(S[p - lo][threadIdx.x], (((p - cas) & 1) == 0) ? EJ_K : EJ_TWO_INVK);
        __syncthreads();
        const float cs[4] = { -EJ_DELTA, -EJ_GAMMA, -EJ_BETA, -EJ_ALPHA };
        for (int s = 0; s < 4; ++s) {
            const int par = (s & 1) ? (1 - cas) : cas;
            const float c = cs[s];
            const int p0 = lo + (((lo & 1) != par) ? 1 : 0);
            for (int p = p0 + 2 * (int)threadIdx.y; p < hi; p += 2 * blockDim.y) {
                if ((p == lo && lo > 0) || (p == hi - 1 && hi < n)) continue;      // neighbour outside the window
                float *X = &S[p - lo][threadIdx.x];
                if (p < n - 1) {
                    const float l = (p == 0) ? S[1][threadIdx.x] : S[p - lo - 1][threadIdx.x];
                    *X = __fadd_rn(*X, __fmul_rn(__fadd_rn(l, S[p - lo + 1][threadIdx.x]), c));
                } else {
                    *X = __fadd_rn(*X, __fmul_rn(S[p - lo - 1][threadIdx.x], __fadd_rn(c, c)));
                }
            }
            __syncthreads();
        }
    }
    if (!colok) return;
    float *T = reinterpret_cast<float *>(tmp + tc_off[tc]) + x;
    const int yend = min(y0 + C97_TY, n);
    for (int p = y0 + (int)threadIdx.y; p < yend; p += blockDim.y) T[(long long)p * stride] = S[p - lo][threadIdx.x];
}

extern "C" __global__ void __launch_bounds__(256) idwt97_cols_back(
    int *__restrict__ buf, const int *__restrict__ tmp, int njobs, const int *__restrict__ job_tc,
    const int *__restrict__ job_x, const int *__restrict__ job_y, const long long *__restrict__ tc_off,
    const int *__restrict__ tc_stride, const int *__restrict__ tc_rw, const int *__restrict__ tc_len)
{
    const int jb = blockIdx.x;
    const int tc = job_tc[jb];
    const int x = job_x[jb] + threadIdx.x, y0 = job_y[jb];
    if (x >= tc_rw[tc]) return;
    const long long stride = tc_stride[tc], off = tc_off[tc] + x;
    const int yend = min(y0 + C97_TY, tc_len[tc]);
    for (int p = y0 + (int)threadIdx.y; p < yend; p += blockDim.y) buf[off + p * stride] = tmp[off + p * stride];
}

// finish for irreversible tile components: ICT (mct.c opj_mct_decode_real) when the tile uses it, then the DC
// level shift with OpenJPEG's float-to-int rule (tcd.c): above (float)INT_MAX -> max, below INT_MIN -> min,
// else clamp(lrintf(v) + shift). lrintf rounds half to even; NaN gives the minimum (MSVC and glibc agree there).
// A sample of exactly 2^31 is declined: lrintf gives INT_MIN with MSVC's 32-bit long but 2^31 with glibc.
__device__ static int ej_dc_float(float v, int shift, int lo, int hi, unsigned *err)
{
    if (isnan(v)) return lo;
    if (v > 2147483648.0f) return hi;
    if (v < -2147483648.0f) return lo;
    if (v == 2147483648.0f) { atomicOr(err, E_OVERFLOW); return hi; }
    long long r = (long long)__float2int_rn(v) + shift;
    return (int)(r < lo ? lo : (r > hi ? hi : r));
}

extern "C" __global__ void finish_all97(const int *__restrict__ buf, long long total, int nr,
                                        const long long *__restrict__ r0, const int *__restrict__ rtc,
                                        const long long *__restrict__ tc_off, const int *__restrict__ tc_w,
                                        const int *__restrict__ tc_x0, const int *__restrict__ tc_y0,
                                        const int *__restrict__ tc_comp, const int *__restrict__ tc_mct,
                                        const int *__restrict__ tc_float, const int *__restrict__ tc_cidx,
                                        const int *__restrict__ dc_shift, const int *__restrict__ vmin,
                                        const int *__restrict__ vmax, void *const *__restrict__ dst,
                                        const int *__restrict__ comp_x0, const int *__restrict__ comp_y0,
                                        const int *__restrict__ comp_w, const int *__restrict__ comp_nb,
                                        unsigned *__restrict__ err)
{
    const long long ic = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (ic >= total) return;
    const int r = ej_range(ic, nr, r0);
    const int tc = rtc[r];
    if (!tc_float[tc]) return;                       // reversible tile components: finish_all
    const int c = tc_comp[tc];
    const long long k = ic - r0[r];
    const long long i = tc_off[tc] + k;
    const int w = tc_w[tc];
    const int y = (int)(k / w), x = (int)(k % w);
    if (tc_mct[tc] && tc_cidx[tc] <= 2) {
        if (tc_cidx[tc] != 0) return;
        const float Y = __int_as_float(buf[i]);
        const float U = __int_as_float(buf[tc_off[tc + 1] + k]);
        const float V = __int_as_float(buf[tc_off[tc + 2] + k]);
        const float r = __fadd_rn(Y, __fmul_rn(V, 1.402f));
        const float g = __fsub_rn(__fsub_rn(Y, __fmul_rn(U, 0.34413f)), __fmul_rn(V, 0.71414f));
        const float b = __fadd_rn(Y, __fmul_rn(U, 1.772f));
        const float vals[3] = { r, g, b };
        for (int cc = 0; cc < 3; ++cc) {
            const int tcc = tc + cc;
            const int cg = tc_comp[tcc];              // global component index (a batch holds several images)
            const int o = ej_dc_float(vals[cc], dc_shift[cg], vmin[cg], vmax[cg], err);
            ej_store(dst[cg], comp_nb[cg], (long long)(tc_y0[tcc] + y - comp_y0[cg]) * comp_w[cg] + (tc_x0[tcc] + x - comp_x0[cg]), o);
        }
        return;
    }
    const int o = ej_dc_float(__int_as_float(buf[i]), dc_shift[c], vmin[c], vmax[c], err);
    ej_store(dst[c], comp_nb[c], (long long)(tc_y0[tc] + y - comp_y0[c]) * comp_w[c] + (tc_x0[tc] + x - comp_x0[c]), o);
}
