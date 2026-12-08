"""Exact replay of a real rank-seven Strassen orbit witness."""
from fractions import Fraction
from itertools import permutations, product
import json
from math import prod

IDENTITY = (1, 0, 0, 1)
UPPER_SHEAR = (1, 1, 0, 1)
LOWER_SHEAR = (1, 0, 1, 1)

TERMS = (
    ((1, 0, 0, 1), (1, 0, 0, 1), (1, 0, 0, 1)),
    ((0, 0, 1, 1), (1, 0, 0, 0), (0, 1, 0, -1)),
    ((1, 0, 0, 0), (0, 1, 0, -1), (0, 0, 1, 1)),
    ((0, 0, 0, 1), (-1, 0, 1, 0), (1, 1, 0, 0)),
    ((1, 1, 0, 0), (0, 0, 0, 1), (-1, 0, 1, 0)),
    ((-1, 0, 1, 0), (1, 1, 0, 0), (0, 0, 0, 1)),
    ((0, 1, 0, -1), (0, 0, 1, 1), (1, 0, 0, 0)),
)


def inverse(matrix):
    a, b, c, d = matrix
    determinant = a * d - b * c
    return tuple(Fraction(x, determinant) for x in (d, -b, -c, a))


def multiply(left, right):
    return tuple(
        sum(left[2 * i + k] * right[2 * k + j] for k in range(2))
        for i, j in product(range(2), repeat=2)
    )


def transform(frames):
    inverses = tuple(map(inverse, frames))
    return tuple(tuple(
        multiply(multiply(frames[site], matrix), inverses[(site + 1) % 3])
        for site, matrix in enumerate(term)
    ) for term in TERMS)


def verify_tensor(terms):
    for i, j, h in product(range(4), repeat=3):
        expected = int(i % 2 == j // 2 and j % 2 == h // 2 and h % 2 == i // 2)
        assert sum(u[i] * v[j] * w[h] for u, v, w in terms) == expected, (i, j, h)


def entrywise_norm(matrix):
    return sum(map(abs, matrix))


def weights(terms):
    # W is transposed relative to the conventional row-major output.
    return tuple(tuple(
        entrywise_norm(u) * entrywise_norm(v) * abs(w[2 * (i % 2) + i // 2])
        for u, v, w in terms
    ) for i in range(4))


def family(z):
    return ((1, Fraction(1, 2), 0, -z), LOWER_SHEAR, LOWER_SHEAR)


def simpler_family(z):
    return ((1, 1, z, -z), IDENTITY, IDENTITY)


def masks():
    return ((1, *signs) for signs in product((-1, 1), repeat=6))


def signed_weight(row, signs):
    return sum(weight * sign for weight, sign in zip(row, signs, strict=True))


def balanced_swaps(table):
    return [
        [index for index, sign in enumerate(signs, 1) if sign < 0]
        for signs in masks()
        if all(signed_weight(row, signs) == 0 for row in table)
    ]


def standard_child_peak(table, signs):
    return max(8 * sum(row) + 4 * abs(signed_weight(row, signs)) for row in table)


def transpose(matrix):
    a, b, c, d = matrix
    return (a, c, b, d)


def site_symmetries(terms):
    for order in permutations(range(3)):
        forward = order[1] == (order[0] + 1) % 3
        yield tuple(
            tuple(term[site] if forward else transpose(term[site]) for site in order)
            for term in terms
        )


def verify_equality_frames():
    result = []
    for frame in (IDENTITY, UPPER_SHEAR, LOWER_SHEAR):
        terms = transform((frame,) * 3)
        verify_tensor(terms)
        mass = tuple(prod(entrywise_norm(factor) for factor in term) for term in terms)
        table = weights(terms)
        assert mass == (8, 4, 4, 4, 4, 4, 4)
        assert tuple(map(sum, table)) == (12, 4, 4, 12)
        balanced = balanced_swaps(table)
        assert len(balanced) == 2
        for symmetric_terms in site_symmetries(terms):
            verify_tensor(symmetric_terms)
            symmetric_table = weights(symmetric_terms)
            assert tuple(map(sum, symmetric_table)) == (12, 4, 4, 12)
            assert len(balanced_swaps(symmetric_table)) == 2
        result.append({
            "frame": frame,
            "conventional_output_weights": table,
            "balanced_swaps_up_to_complement": balanced,
            "cyclic_and_transposed_site_symmetries_checked": 6,
        })
    return result


def run():
    verify_tensor(TERMS)
    z = Fraction(7, 10)
    frames = family(z)
    terms = transform(frames)
    verify_tensor(terms)
    table = weights(terms)
    profile = tuple(map(sum, table))
    assert profile == (6 + 8 * z, 6 + 8 * z, 6 + 4 / z, 6 + 4 / z)
    assert profile == (Fraction(58, 5), Fraction(58, 5), Fraction(82, 7), Fraction(82, 7))
    assert max(profile) < 12
    assert sum(profile) / 4 == Fraction(408, 35)
    simpler_frames = simpler_family(z)
    simpler_terms = transform(simpler_frames)
    verify_tensor(simpler_terms)
    assert tuple(map(sum, weights(simpler_terms))) == profile
    child_peak = min(standard_child_peak(table, signs) for signs in masks())
    assert child_peak == Fraction(712, 7)
    return {
        "frames": frames,
        "cyclic_terms": terms,
        "conventional_output_weights": table,
        "conventional_output_profile": profile,
        "peak": max(profile),
        "mean": sum(profile) / 4,
        "tensor_entries_checked_per_formula": 64,
        "alternate_frames": simpler_frames,
        "alternate_cyclic_terms": simpler_terms,
        "best_two_level_peak_over_standard_children": child_peak,
        "mass_equality_representatives": verify_equality_frames(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, indent=2))
