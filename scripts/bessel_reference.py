"""Freeze high-precision Bessel references for `crates/numerics/tests/fixtures/`.

Each value is an ascending power series summed in decimal arithmetic with enough digits to absorb its
cancellation (about |z| / ln 10 digits, plus 60). The series share nothing with the Rust algorithms they check
(Miller recurrence, Hankel expansion, Neumann series, forward recurrence). Arguments are taken as their exact
binary values.

- real (bessel_reference.jsonl): J_n(x) by DLMF 10.2.2, Y_n(x) by DLMF 10.8.1 with psi(m + 1) = -gamma + H_m.
- complex (bessel_complex_reference.jsonl): J_n(z) by DLMF 10.2.2 in complex decimal arithmetic.
- kelvin (kelvin_reference.jsonl): ber_n x, bei_n x by DLMF 10.65.1 and their x-derivatives term by term.

    python scripts/bessel_reference.py 0.5,30 65 > rows.jsonl
    python scripts/bessel_reference.py complex 3:-3,0:10 16 > rows.jsonl
    python scripts/bessel_reference.py kelvin 1,2 4 > rows.jsonl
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


def _mul(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def bessel_j_complex(n: int, re: float, im: float) -> tuple[Decimal, Decimal]:
    """J_n(re + i im) as (real, imaginary) by the power series DLMF 10.2.2."""
    getcontext().prec = 60 + math.ceil(math.hypot(re, im) / math.log(10)) + n
    half = (Decimal(re) / 2, Decimal(im) / 2)
    q = _mul(half, half)
    minus_q = (-q[0], -q[1])
    term = (Decimal(1) / math.factorial(n), Decimal(0))
    for _ in range(n):
        term = _mul(term, half)
    total = (Decimal(0), Decimal(0))
    tiny = Decimal(10) ** (-getcontext().prec - 10)
    size = abs(q[0]) + abs(q[1])
    k = 0
    while True:
        total = (total[0] + term[0], total[1] + term[1])
        k += 1
        step = _mul(term, minus_q)
        term = (step[0] / (k * (n + k)), step[1] / (k * (n + k)))
        if k > size and abs(term[0]) + abs(term[1]) < tiny * (abs(total[0]) + abs(total[1]) + 1):
            return total


def kelvin(n: int, x: float) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """(ber_n x, bei_n x, ber_n' x, bei_n' x) for x > 0 by DLMF 10.65.1, differentiated term by term.

    The series is sum_k e^{(3n/4 + k/2) pi i} (x/2)^{2k+n} / (k! (n+k)!).
    """
    getcontext().prec = 60 + math.ceil(x / math.log(10)) + n
    root = Decimal(2).sqrt() / 2
    eighth = [(1, 0), (root, root), (0, 1), (-root, root), (-1, 0), (-root, -root), (0, -1), (root, -root)]
    phase = tuple(Decimal(p) for p in eighth[(3 * n) % 8])
    half = Decimal(x) / 2
    q = half * half
    term = half**n / math.factorial(n)
    tiny = Decimal(10) ** (-getcontext().prec - 10)
    ber = bei = ber_p = bei_p = Decimal(0)
    k = 0
    while True:
        slope = term * (2 * k + n) / Decimal(x)
        ber += phase[0] * term
        bei += phase[1] * term
        ber_p += phase[0] * slope
        bei_p += phase[1] * slope
        phase = (-phase[1], phase[0])  # times i: e^{pi i / 2} per k
        k += 1
        term = term * q / (k * (n + k))
        if k > q and term < tiny * (abs(ber) + abs(bei) + 1):
            return ber, bei, ber_p, bei_p


def _real_rows(xs: list[float], order_max: int) -> None:
    for x in xs:
        for n in range(order_max + 1):
            j, y = bessel_jy(n, x)
            row = {'n': n, 'x': x, 'j': format(j, '.21e'), 'y': format(y, '.21e')}
            sys.stdout.write(json.dumps(row) + '\n')


def _complex_rows(zs: list[tuple[float, float]], order_max: int) -> None:
    for re, im in zs:
        for n in range(order_max + 1):
            j = bessel_j_complex(n, re, im)
            row = {'n': n, 're': re, 'im': im, 'j_re': format(j[0], '.21e'), 'j_im': format(j[1], '.21e')}
            sys.stdout.write(json.dumps(row) + '\n')


def _kelvin_rows(xs: list[float], order_max: int) -> None:
    names = ('ber', 'bei', 'ber_prime', 'bei_prime')
    for x in xs:
        for n in range(order_max + 1):
            row: dict[str, object] = {'n': n, 'x': x}
            row.update({k: format(v, '.21e') for k, v in zip(names, kelvin(n, x), strict=True)})
            sys.stdout.write(json.dumps(row) + '\n')


def main() -> None:
    if sys.argv[1] == 'complex':
        zs = [tuple(float(p) for p in a.split(':')) for a in sys.argv[2].split(',')]
        _complex_rows([(z[0], z[1]) for z in zs], int(sys.argv[3]))
    elif sys.argv[1] == 'kelvin':
        _kelvin_rows([float(a) for a in sys.argv[2].split(',')], int(sys.argv[3]))
    else:
        _real_rows([float(a) for a in sys.argv[1].split(',')], int(sys.argv[2]))


if __name__ == '__main__':
    main()
