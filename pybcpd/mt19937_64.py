"""MT19937-64 (64-bit Mersenne Twister) random number generator.

Provides bit-exact reproducibility of the standard MT19937-64 algorithm.
"""

from __future__ import annotations

import numpy as np

_NN = 312
_MM = 156
_MATRIX_A = 0xB5026F5AA96619E9
_UM = 0xFFFFFFFF80000000  # Most significant 33 bits
_LM = 0x7FFFFFFF  # Least significant 31 bits
_MASK64 = 0xFFFFFFFFFFFFFFFF


class MT19937_64:
    """64-bit Mersenne Twister random number generator."""

    def __init__(self, seed: int = 5489):
        self._mt = [0] * _NN
        self._mti = _NN + 1
        self.init_genrand64(seed)

    def init_genrand64(self, seed: int) -> None:
        mt = self._mt
        mt[0] = seed & _MASK64
        for i in range(1, _NN):
            mt[i] = (6364136223846793005 * (mt[i - 1] ^ (mt[i - 1] >> 62)) + i) & _MASK64
        self._mti = _NN

    def genrand64_int64(self) -> int:
        mt = self._mt
        mag01 = (0, _MATRIX_A)

        if self._mti >= _NN:
            if self._mti == _NN + 1:
                self.init_genrand64(5489)

            for i in range(_NN - _MM):
                x = (mt[i] & _UM) | (mt[i + 1] & _LM)
                mt[i] = mt[i + _MM] ^ (x >> 1) ^ mag01[x & 1]
            for i in range(_NN - _MM, _NN - 1):
                x = (mt[i] & _UM) | (mt[i + 1] & _LM)
                mt[i] = mt[i + (_MM - _NN)] ^ (x >> 1) ^ mag01[x & 1]
            x = (mt[_NN - 1] & _UM) | (mt[0] & _LM)
            mt[_NN - 1] = mt[_MM - 1] ^ (x >> 1) ^ mag01[x & 1]

            self._mti = 0

        x = mt[self._mti]
        self._mti += 1

        x ^= (x >> 29) & 0x5555555555555555
        x ^= (x << 17) & 0x71D67FFFEDA60000 & _MASK64
        x ^= (x << 37) & 0xFFF7EEE000000000 & _MASK64
        x ^= x >> 43

        return x & _MASK64

    def genrand64_real2(self) -> float:
        """Random number on [0, 1) with 53-bit resolution."""
        return (self.genrand64_int64() >> 11) * (1.0 / 9007199254740992.0)

    # --- numpy.random.Generator compatible interface -----------------------

    def permutation(self, n: int) -> np.ndarray:
        """Fisher-Yates shuffle.  Returns a random permutation of [0..n)."""
        a = np.arange(n, dtype=np.intp)
        for i in range(n - 1, 0, -1):
            j = int((i + 1) * self.genrand64_real2())
            a[i], a[j] = a[j], a[i]
        return a

    def genrand64_real1(self) -> float:
        """Random number on [0, 1] (closed interval, 53-bit resolution)."""
        return (self.genrand64_int64() >> 11) * (1.0 / 9007199254740991.0)

    def random(self) -> float:
        """Single uniform [0, 1) value."""
        return self.genrand64_real2()

    def random_closed(self) -> float:
        """Single uniform [0, 1] value (closed interval)."""
        return self.genrand64_real1()
