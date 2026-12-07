"""Freeze high-precision J_n(x), Y_n(x) for `crates/numerics/tests/fixtures/bessel_reference.jsonl`.

Each value is the ascending power series summed in decimal arithmetic with enough digits to absorb its
cancellation (about x / ln 10 digits, plus 60): J_n by DLMF 10.2.2, Y_n by DLMF 10.8.1 with
psi(m + 1) = -gamma + H_m. The series share nothing with the Rust algorithms they check (Miller recurrence,
Hankel expansion, Neumann series, forward recurrence). x is taken as its exact binary value.

    python scripts/bessel_reference.py 0.5,30 65 > rows.jsonl
"""

from __future__ import annotations

import json
import math
import sys
from decimal import Decimal, getcontext, localcontext

EULER_GAMMA = Decimal('0.57721566490153286060651209008240243104215933593992')


def _arctan_inverse(m: int) -> Decimal:
    """arctan(1/m) by its Taylor series at the context precision."""
    x = Decimal(1) / m
    x2 = x * x
    total, power, k = Decimal(0), x, 1
    tiny = Decimal(10) ** (-getcontext().prec - 5)
    while abs(power) > tiny:
        total += power / k if k % 4 == 1 else -power / k
        power *= x2
        k += 2
    return total


def _pi() -> Decimal:
    """Pi by Machin's formula."""
    with localcontext() as ctx:
        ctx.prec += 10
        value = 16 * _arctan_inverse(5) - 4 * _arctan_inverse(239)
    return +value


def bessel_jy(n: int, x: float) -> tuple[Decimal, Decimal]:
    """(J_n(x), Y_n(x)) for x > 0."""
    getcontext().prec = 60 + math.ceil(x / math.log(10)) + n
    half = Decimal(x) / 2
    q = half * half
    pi = _pi()
    harmonic = [Decimal(0)]
    term = Decimal(1) / math.factorial(n)
    j_sum = psi_sum = Decimal(0)
    tiny = Decimal(10) ** (-getcontext().prec - 10)
    k = 0
    while True:
        while len(harmonic) <= n + k:
            harmonic.append(harmonic[-1] + Decimal(1) / len(harmonic))
        j_sum += term
        psi_sum += (harmonic[k] + harmonic[n + k] - 2 * EULER_GAMMA) * term
        k += 1
        term = term * (-q) / (k * (n + k))
        if k > q and abs(term) < tiny * (abs(j_sum) + 1):
            break
    power = half**n
    j = power * j_sum
    finite = sum((Decimal(math.factorial(n - i - 1)) / math.factorial(i) * q**i for i in range(n)), Decimal(0))
    y = -finite / (power * pi) + 2 / pi * half.ln() * j - power / pi * psi_sum
    return j, y


def main() -> None:
    xs = [float(a) for a in sys.argv[1].split(',')]
    for x in xs:
        for n in range(int(sys.argv[2]) + 1):
            j, y = bessel_jy(n, x)
            row = {'n': n, 'x': x, 'j': format(j, '.21e'), 'y': format(y, '.21e')}
            sys.stdout.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
