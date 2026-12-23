"""Write crates/numerics/tests/fixtures/exp_correctly_rounded.jsonl: inputs x and the correctly rounded binary64 e^x.

The reference is the standard library alone (numpy only draws the test points): ``decimal.Decimal.exp`` is correctly
rounded at the context precision, and ``float(Decimal)`` rounds that decimal correctly to binary64 (nearest, ties to
even, subnormals included). The two roundings agree with the exact value's rounding unless the 80-digit result lies
within 10^-80 relative of a binary64 rounding boundary; every row is therefore recomputed at 120 digits and must give
the same bits, which rules that out.

Run: ``python scripts/exp_reference.py > crates/numerics/tests/fixtures/exp_correctly_rounded.jsonl``
"""

from __future__ import annotations

import decimal
import json
import struct
import sys

import numpy as np


def _hex(value: float) -> str:
    return f'{struct.unpack("<Q", struct.pack("<d", value))[0]:016x}'


def _rounded_exp(x: float, digits: int) -> float:
    context = decimal.Context(prec=digits, Emin=-999_999, Emax=999_999)
    return float(context.exp(decimal.Decimal(x)))


def inputs() -> list[float]:
    """The expm divided-difference arguments a platform exp misrounds, landmarks, then a seeded sweep."""
    xs = [2.1056642732517634, -0.13465216812699266, -35.45465758434305]
    # the hardest-to-round binary64 exp argument known (Lefevre-Muller), the overflow and subnormal edges, tiny |x|
    xs += [7.5417527749959590085206221e-10, 1.0, -1.0, 0.5, 709.78, 709.782712893384, -708.4, -720.0, -744.5]
    xs += [-745.13, 5e-324, -5e-324, 1e-300, -1e-17]
    rng = np.random.default_rng(20261214)
    xs += rng.uniform(-745.2, 709.78, 1500).tolist()
    signs, exponents = rng.choice((-1.0, 1.0), 1500).tolist(), rng.uniform(-60.0, 9.0, 1500).tolist()
    xs += [sign * 2.0**exponent for sign, exponent in zip(signs, exponents, strict=True)]
    xs += rng.uniform(-745.2, -708.0, 300).tolist()
    xs += rng.uniform(-1.0, 1.0, 700).tolist()
    return xs


def main() -> None:
    sys.stdout.reconfigure(newline='\n')  # LF rows on every platform
    for x in inputs():
        value = _rounded_exp(x, 80)
        if _hex(value) != _hex(_rounded_exp(x, 120)):
            message = f'{x!r}: 80 and 120 digits round differently'
            raise SystemExit(message)
        sys.stdout.write(json.dumps({'x': _hex(x), 'e': _hex(value)}, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
