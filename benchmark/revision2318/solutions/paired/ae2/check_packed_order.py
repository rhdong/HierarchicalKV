"""Compare packed candidates with the reference slot order, including collisions."""

import itertools
import random


def pack(x):
    return (((x & 0x01010101) * 0x01020408) & 0xFFFFFFFF) >> 24


def test(flags, lower, full):
    bits = 0
    orig = []
    for i in range(4):
        h, e = flags[i]
        for m in range(4):
            if h & (1 << m):
                orig.append((4 * i + m, False))
        if not full:
            for m in range(4):
                if e & (1 << m) and 4 * i + m >= lower:
                    orig.append((4 * i + m, True))
        a, b = (
            sum((255 if v & (1 << j) else 0) << (j * 8) for j in range(4))
            for v in (h, e)
        )
        bits |= pack(a) << (8 * i)
        if not full:
            bits |= pack(b) << (8 * i + 4)
    got = []
    while bits:
        bit = (bits & -bits).bit_length() - 1
        bits &= bits - 1
        pos = ((bit >> 3) << 2) + (bit & 3)
        empty = bool(bit & 4)
        if not empty or pos >= lower:
            got.append((pos, empty))
    assert orig == got


cases = 0
for i, h, e, lower, f in itertools.product(
    range(4), range(16), range(16), range(16), [False, True]
):
    q = [(0, 0)] * 4
    q[i] = (h, e)
    test(q, lower, f)
    cases += 1
rng = random.Random(42)
for _ in range(25000):
    test(
        [(rng.randrange(16), rng.randrange(16)) for i in range(4)],
        rng.randrange(16),
        bool(rng.randrange(2)),
    )
    cases += 1
print(cases, "mask/order comparisons passed")
