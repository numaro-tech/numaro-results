"""Small-exponent cross-check for the three-chain theorem. Python 3.11+.

This independent search uses the chain bound even for a <= 19. Lean instead
classifies the entire range first, with no restriction on the chain count.
The example check enumerates actual unitary divisors, including n itself.
"""
from functools import lru_cache
from math import gcd, prod

WALL = 146361946186458562560000


@lru_cache(maxsize=4096)
def odd_primes(t):
    """Return all distinct odd prime factors of a positive integer."""
    while t % 2 == 0:
        t //= 2
    factors = set()
    p = 3
    while p*p <= t:
        if t % p == 0:
            factors.add(p)
            while t % p == 0:
                t //= p
        p += 2
    if t > 1:
        factors.add(t)
    return frozenset(factors)


def twos(t):
    return (t & -t).bit_length() - 1


def examples():
    for n, count in [(6, 1), (60, 1), (90, 1), (87360, 2), (WALL, 4)]:
        powers = []
        rest = n
        for p in (2, *sorted(odd_primes(n))):
            x = 1
            while rest % p == 0:
                x *= p
                rest //= p
            powers.append(x)
        divisors = [1]
        for x in powers:
            divisors += [x*d for d in divisors]
        if rest != 1 or sum(divisors) != 2*n or any(gcd(d, n//d) != 1 for d in divisors):
            raise ArithmeticError(("divisors", n))
        odds = sorted(powers[1:])
        starts = [y for y in odds if all((y+1) % x for x in odds)]
        # Choose one predecessor for each non-start. In a unitary perfect
        # number no full odd component can be a predecessor twice.
        nxt = {next(x for x in odds if (y+1) % x == 0): y
               for y in odds if y not in starts}
        chains = []
        for y in starts:
            line = [y]
            while y in nxt:
                y = nxt[y]
                line.append(y)
            chains.append(line)
        if len(starts) != count or sorted(x for line in chains for x in line) != odds:
            raise ArithmeticError(("cover", n, chains))
        print(n, "minimum", count, "chains", chains)


def smooth(v, primes, lo, hi):
    """Generate v times products of primes and powers of two, in (lo, hi]."""
    while v <= hi:
        if primes:
            yield from smooth(v, primes[1:], lo, hi)
            v *= primes[0]
        else:
            if v > lo:
                yield v
            v *= 2


def check(a):
    M, N = 2**a, 2**a + 1
    nodes = trials = 0
    answers = set()

    def visit(xs, W, A, tips, fixed):
        nonlocal nodes, trials
        nodes += 1
        gap = 2*W*M - A*N
        if gap == 0:
            answers.add(W*M)
            return
        b = a + 1 - twos(A)
        if gap < 0 or b < 1 or len(fixed) > 3:
            return

        # Exact completion is allowed at the next x, so x >= A*N/gap.
        # The remaining rows number at most b and lie on at most 3 chains.
        lo = max(xs[-1] if xs else 1, (A*N-1)//gap)
        hi = 2 + min(b, 6)*2*W*M//gap
        if hi <= lo + 1:
            return
        free = tuple(y for y in xs if gcd(y, A*N) == 1)
        full = len(fixed) == 3
        # If fixed is full, balance permits at most one whole earlier
        # component per row. After three starts we must use at least one.
        if tips == 3:
            bases = free
        elif full:
            bases = (1,) + free
        else:
            bases = (1,)
        for d in bases:
            step = 2*d
            if full:
                rows = smooth(step, tuple(sorted(fixed)), lo+1, hi)
            else:
                first = ((lo+1)//step + 1)*step
                rows = range(first, hi+1, step)
            for z in rows:
                trials += 1
                x = z - 1
                if gcd(W, x) != 1 or twos(z) > b:
                    continue
                W1, A1 = W*x, A*z
                if W1 % gcd(N*A1, W1**2) or len(odd_primes(x)) != 1:
                    continue
                whole = prod(y for y in xs if z % y == 0)
                tips1 = tips + int(whole == 1)
                fixed1 = fixed | odd_primes(z//whole)
                if tips1 > 3 or len(fixed1) > 3:
                    continue
                # Every missing prime needs its own future component.
                if sum(W1 % p != 0 for p in fixed1) > b - twos(z):
                    continue
                visit(xs + (x,), W1, A1, tips1, fixed1)

    visit((), 1, 1, 0, odd_primes(N))
    return answers, nodes, trials


if __name__ == "__main__":
    examples()
    total_nodes = total_trials = 0
    for a in range(1, 20):
        answers, nodes, trials = check(a)
        if answers != {1: {6, 90}, 2: {60}, 6: {87360}}.get(a, set()):
            raise ArithmeticError((a, answers))
        total_nodes += nodes
        total_trials += trials
    print("Three-chain check for a = 1..19 passed.", total_nodes, "prefixes,",
          total_trials, "trial rows.")
