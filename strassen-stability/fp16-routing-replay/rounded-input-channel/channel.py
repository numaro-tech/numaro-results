"""Invert the binary16 input forms of standard Strassen. Equal signed zeros represent one real value."""
import numpy as np

POSITIVE = np.arange(1, 0x7c00, dtype=np.uint16).view(np.float16)
GRID = np.concatenate((-POSITIVE[::-1], np.array([0], dtype=np.float16), POSITIVE))
ZERO = len(POSITIVE)


def rn(x):
    with np.errstate(over="ignore", invalid="raise"):
        return np.asarray(x, dtype=np.float64).astype(np.float16)


def forms(a, b, c, d):
    a, b, c, d = (np.asarray(x, dtype=np.float64) for x in (a, b, c, d))
    return (rn(a+d), rn(c+d), rn(a), rn(d), rn(a+b), rn(c-a), rn(b-d))


def preimage(code, shift):
    """Inclusive grid indices x for which RN(x + shift) == code, for an observed valid code."""
    code, shift = np.broadcast_arrays(code, np.asarray(shift, dtype=np.float64))
    def boundary(right):
        lo = np.zeros(code.shape, dtype=np.int64)
        hi = np.full_like(lo, len(GRID))
        for _ in range(len(GRID).bit_length()):
            mid = (lo + hi) // 2
            at = rn(GRID[np.minimum(mid, len(GRID)-1)].astype(np.float64) + shift)
            advance = at <= code if right else at < code
            active = lo < hi
            lo = np.where(active & advance, mid+1, lo)
            hi = np.where(active & ~advance, mid, hi)
        return lo
    return boundary(False), boundary(True)-1


def hidden_ranges(encoded):
    _, cp, a, d, bp, cm, bm = encoded
    result = []
    for plus, first, minus, second in ((bp, a, bm, d), (cp, d, cm, a)):
        l1, h1 = preimage(plus, first)
        l2, h2 = preimage(minus, -second)
        lo, hi = np.maximum(l1,l2), np.minimum(h1,h2)
        assert np.all(lo <= hi)
        result.append((lo,hi))
    return result


def quadrants(a):
    m = a.shape[-1]//2
    return a[:m,:m], a[:m,m:], a[m:,:m], a[m:,m:]


def bounds(a):
    return bounds_from_forms(forms(*quadrants(a)))


def bounds_from_forms(enc):
    (lb,hb),(lc,hc) = hidden_ranges(enc)
    an, dn = enc[2], enc[3]
    return (np.block([[an,GRID[lb]],[GRID[lc],dn]]),
            np.block([[an,GRID[hb]],[GRID[hc],dn]]))


def side_packet(a):
    blocks = quadrants(a)
    enc = forms(*blocks)
    intervals = hidden_ranges(enc)
    code, size = 0, 1
    for block, (lo,hi) in zip(blocks[1:3], intervals):
        ranks = np.searchsorted(GRID,block) - lo
        for pos, radix in zip(ranks.flat,(hi-lo+1).flat):
            assert 0 <= pos < radix
            code = code * int(radix) + int(pos)
            size *= int(radix)
    bits = (size-1).bit_length()
    return enc, code.to_bytes((bits+7)//8, 'big'), bits


def restore(enc, packet):
    code = int.from_bytes(packet,'big')
    hidden = []
    for lo,hi in reversed(hidden_ranges(enc)):
        idx = np.empty(lo.size, dtype=np.int64)
        for i in reversed(range(lo.size)):
            code,digit = divmod(code,int(hi.flat[i]-lo.flat[i]+1))
            idx[i] = lo.flat[i]+digit
        hidden.append(GRID[idx.reshape(lo.shape)])
    assert code == 0
    return np.block([[enc[2],hidden[1]],[hidden[0],enc[3]]])


def exact_dot_range(al, ah, bl, bh):
    """Exact extrema for one dot product from dyadics on the 2**-24 grid, in units 2**-48."""
    def grid(x):
        return [int(float(v)*2**24) for v in x]
    low = high = 0
    for a,c,b,d in zip(*map(grid,(al,ah,bl,bh)), strict=True):
        corners = (a*b,a*d,c*b,c*d)
        low += min(corners)
        high += max(corners)
    return low,high


def round_dot(integer, fractional_bits=48):
    """Nearest-even binary16 in exact integer arithmetic; return finite grid units or signed infinity."""
    n = abs(integer)
    base = fractional_bits-24
    shift = max(base, n.bit_length()-11)
    quotient,remainder = divmod(n,1<<shift)
    if 2*remainder > 1<<shift or (2*remainder == 1<<shift and quotient%2):
        quotient += 1
    units = quotient << (shift-base)
    if units > 65504 << 24:
        return float('inf') if integer>0 else float('-inf')
    return units if integer>=0 else -units


def decode_entry(left_bounds, right_bounds, i, j):
    """Return the forced output if unique, and the finite minimax estimate for exact absolute error."""
    al, ah = left_bounds
    bl, bh = right_bounds
    low, high = exact_dot_range(al[i], ah[i], bl[:,j], bh[:,j])
    lo, hi = round_dot(low), round_dot(high)
    forced = lo * 2**-24 if lo == hi else None
    midpoint = round_dot(low+high, fractional_bits=49) * 2**-24
    return forced, min(65504., max(-65504., midpoint)), (lo*2**-24, hi*2**-24)
