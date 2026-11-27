"""Python port of GemmF16.Costs (Step 5 baseline, f8fb938) with candidate variants, for offline fitting (Step 6 s.3).

pick(shape, backend, variant) returns the algorithm the estimator chooses. variant = dict of overrides:
  skinny_t_mode: "legacy" | "maxstream" (B^T SKINNY = max(stream at the full rate, group latency) below 256 groups)
  small_t_m16: factor on SMALL's B^T estimate when m <= 16 (None: unchanged)
  skinny_n_row: per-extra-row penalty of ordinary-B SKINNY (legacy 0.40)
  small_fill_p: exponent on SMALL's fill fraction (legacy 1.0); < 1 raises the partial-fill rate
  small_n_m16: factor on SMALL's ordinary-B estimate when m <= 16 (None: unchanged)
  small_t_k0: k at which SMALL's B^T long-k penalty starts (legacy 4096)
  small16: (rate, full, k_div) used by SMALL instead of the legacy constants when m <= 16 and B^T (None: unchanged);
    small16_both: also for ordinary B
  simd_floor_bw: bytes/us floor on SIMDGROUP below 64 rows, B^T, one product (None: none); simd_floor_both: also B
  small_rate, small_full, small_k_div: SMALL's rate (legacy 2.15e6), full-fill group count (190), B^T long-k divisor (16384)
"""
import math
TILE, SMALL_TILE, SK_T, SK_N, SK_MAX = 64, 16, 16, 64, 16

def cdiv(a, b): return -(-a // b)
def pad(x, to): return cdiv(x, to) * to
def fill(g, full): return min(1.0, g / full)

class S:
    def __init__(s, m, n, k, batch=1, transB=False):
        s.m, s.n, s.k, s.batch, s.tB = m, n, k, batch, transB
        s.bBytes = 2 * (n * k * batch)   # densely packed B (batched: one B per matrix)

def tiled(s):
    g = cdiv(s.m, TILE) * cdiv(s.n, TILE) * s.batch
    return 2.0 * pad(s.m, TILE) * pad(s.n, TILE) * s.k * s.batch / (5.5e6 * fill(g, 100))

def small(s, v):
    g = cdiv(s.m, SMALL_TILE) * cdiv(s.n, SMALL_TILE) * s.batch
    if v.get("small16") and s.m <= 16 and s.batch == 1 and (s.tB or v.get("small16_both")):
        rate, full, kdiv = v["small16"]
        t = 2.0 * pad(s.m, SMALL_TILE) * pad(s.n, SMALL_TILE) * s.k * s.batch / (rate * fill(g, full))
        if s.tB and s.k > 4096: t *= 1 + (s.k - 4096) / kdiv
        return t
    t = 2.0 * pad(s.m, SMALL_TILE) * pad(s.n, SMALL_TILE) * s.k * s.batch / (v.get("small_rate", 2.15e6) * fill(g, v.get("small_full", 190)) ** v.get("small_fill_p", 1.0))
    k0 = v.get("small_t_k0", 4096)
    if s.tB and s.k > k0: t *= 1 + (s.k - k0) / v.get("small_k_div", 16384.0)
    f = v.get("small_t_m16")
    if f and s.tB and s.m <= 16: t *= f
    f = v.get("small_n_m16")
    if f and not s.tB and s.m <= 16: t *= f
    return t

def skinny(s, v):
    g = cdiv(s.n, SK_T if s.tB else SK_N) * s.batch
    if s.tB:
        stream = s.bBytes / 4e5 * (1 + 0.17 * (s.m - 1))
        latency = 1.2 + 1.5 * s.m + 0.00064 * s.m * s.k
        mode = v.get("skinny_t_mode", "legacy")
        if mode == "maxstream" and g < 256 and s.batch == 1:
            return max(stream, latency)
        if g < 32:
            return max(stream, latency)
        return s.bBytes / (4e5 * fill(g, 256)) * (1 + 0.17 * (s.m - 1))
    return s.bBytes / (3e5 * fill(g, 64)) * (1 + v.get("skinny_n_row", 0.40) * (s.m - 1))

def skinny_applies(s):
    if s.m > SK_MAX or s.k < 256: return False
    if s.tB or s.m == 1: return True
    return cdiv(s.n, SK_N) * s.batch >= 32

def simdgroup(s, v=None):
    v = v or {}
    t = _simdgroup(s)
    bw = v.get("simd_floor_bw")
    if bw and s.m < 64 and s.batch == 1 and (s.tB or v.get("simd_floor_both")): t = max(t, s.bBytes / bw)
    return t

def _simdgroup(s):
    if s.m >= 64: return tiled(s) * 0.5
    if s.m >= 8 and s.k % 8 == 0:
        tiles, full = cdiv(s.n, TILE), s.n // TILE
        return tiled(s) * ((0.55 if s.tB else 0.65) * full + 1.5 * (tiles - full)) / tiles
    return tiled(s) * (0.75 if s.tB and s.m <= 16 else 1.5)

def pick(m, n, k, batch, layout, backend, v=None):
    v = v or {}
    s = S(m, n, k, batch, layout == "B^T")
    best, bc = "TILED", float("inf")
    for alg in ("TILED", "SIMDGROUP_MATRIX", "SKINNY", "SMALL"):
        if alg == "SIMDGROUP_MATRIX" and backend != "METAL": continue
        if alg == "SKINNY" and not skinny_applies(s): continue
        c = {"TILED": lambda: tiled(s), "SIMDGROUP_MATRIX": lambda: simdgroup(s, v), "SKINNY": lambda: skinny(s, v), "SMALL": lambda: small(s, v)}[alg]()
        if c < bc: best, bc = alg, c
    return best
