# Divisor Sum Sprint: exact sigma(X) for up to 128 integers below 2^62.
#
# Every passing entry is ranked by CPU time, so the work is staged by cost:
# a primorial gcd strips prime factors up to 1000 in one C call, a
# deterministic Miller-Rabin test (seven bases decide every n < 2^64, and
# 2/7/61 decide n < 2^32) settles primes, and only composites pay for a
# deeper primorial strip to 5000, exact square/cube root checks (prime
# powers), and Pollard-Brent rho. Rho accumulates the batch product of
# differences without a modular reduction on every step, tries a
# Pollard p-1 stage (exponentiation in C) once the factor is known to be
# large, and restarts with a new polynomial constant derived from n if a
# walk closes without a factor, as x^2 + 1 from 2 does on some inputs.

import os
from math import gcd, isqrt, prod

# Primes up to 5000 and their primorials, built once at startup. The
# sieve assignments run in C; only the final list comprehension is Python.
_sieve = bytearray(b"\x01") * 5001
_sieve[0:2] = b"\x00\x00"
for _i in range(2, 71):
    if _sieve[_i]:
        _sieve[_i * _i :: _i] = b"\x00" * ((5000 - _i * _i) // _i + 1)
PRIMES = tuple(i for i in range(2, 5001) if _sieve[i])
del _sieve, _i
P1000 = prod(PRIMES[:168])  # product of the primes up to 1000
P5000 = prod(PRIMES)  # product of the primes up to 5000

_PM1 = None  # Pollard p-1 stage exponents, built on first use


def strip(n, primorial, fac, mult):
    """Divide out every prime factor of n that divides primorial.

    The gcd is the squarefree kernel of the small part of n, so trial
    dividing the gcd (not n) by the prime list finds each distinct small
    prime; the loop stops once p*p passes what is left of the gcd, and
    any remainder is itself prime.
    """
    g = gcd(n, primorial)
    if g == 1:
        return n
    for p in PRIMES:
        if p * p > g:
            break
        if g % p == 0:
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            fac[p] = fac.get(p, 0) + e * mult
            g //= p
            if g == 1:
                break
    if g > 1:
        e = 0
        while n % g == 0:
            n //= g
            e += 1
        fac[g] = fac.get(g, 0) + e * mult
    return n


def is_prime(n):
    """Deterministic Miller-Rabin; n has no prime factor up to 1000."""
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    if n < 4294967296:
        bases = (2, 7, 61)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    for a in bases:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pm1_exponents():
    """Stage exponents whose product is lcm(1..5000), split at 1000/3000."""
    global _PM1
    if _PM1 is None:
        e1000 = e3000 = e5000 = 1
        for p in PRIMES:
            q = p
            while q * p <= 5000:
                q *= p
            e5000 *= q
            if p <= 3000:
                q = p
                while q * p <= 3000:
                    q *= p
                e3000 *= q
                if p <= 1000:
                    q = p
                    while q * p <= 1000:
                        q *= p
                    e1000 *= q
        _PM1 = (e1000, e3000 // e1000, e5000 // e3000)
    return _PM1


def rho(n):
    """Return a nontrivial factor of composite n (no factor <= 5000)."""
    attempt = 0
    while True:
        # Deterministic pseudo-random polynomial and start from n, so a
        # walk that closes without a factor is retried with a fresh one.
        h = (n ^ (n >> 33) ^ (attempt * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        h = (h * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 33
        c = 1 + h % (n - 3)
        y = (h >> 17) % n
        attempt += 1
        g = 1
        r = 1
        x = ys = y
        while g == 1:
            if r == 1024:
                # No factor found in ~2000 steps: the smallest factor is
                # large, so a p-1 stage in C is cheaper than more rho
                # steps when p-1 is 5000-smooth. Then rho resumes.
                a = 2
                for e in pm1_exponents():
                    a = pow(a, e, n)
                    g = gcd(a - 1, n)
                    if g > 1:
                        break
                if 1 < g < n:
                    return g
                g = 1
            x = y
            # Advance phase, unrolled 16 steps at a time: the loop
            # overhead of a plain range loop is a visible share of the
            # cost of one polynomial step.
            for _ in range(r >> 4):
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
            for _ in range(r & 15):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                q = 1
                lim = r - k
                if lim > 128:
                    lim = 128
                if lim == 128:
                    # Batch product, unrolled in chunks of 16 with one
                    # modular reduction per chunk instead of per step.
                    for _ in range(8):
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        y = (y * y + c) % n
                        q *= x - y
                        q %= n
                        if q == 0:
                            break
                else:
                    i = 0
                    while i < lim:
                        step = lim - i
                        if step > 16:
                            step = 16
                        for _ in range(step):
                            y = (y * y + c) % n
                            q *= x - y
                        q %= n
                        i += step
                        if q == 0:
                            break
                g = gcd(q, n)
                k += 128
            r <<= 1
            if r > 1 << 19:
                break
        if 1 < g < n:
            return g
        if g == n:
            # The batch product caught both factors (or the walk closed
            # modulo n): replay the batch one step at a time.
            g = 1
            steps = 0
            while g == 1 and steps < 128:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
                steps += 1
            if 1 < g < n:
                return g
        # Otherwise restart with the next polynomial.


def collect(n, fac, mult):
    """Add the prime factorization of n to fac, exponents scaled by mult."""
    n = strip(n, P1000, fac, mult)
    if n == 1:
        return
    if is_prime(n):
        fac[n] = fac.get(n, 0) + mult
        return
    # Composite with no prime factor up to 1000. Exact root checks catch
    # prime squares and cubes (a square root may itself be composite, so
    # it is factored recursively, never assumed prime).
    for _ in range(2):
        r = isqrt(n)
        if r * r == n:
            collect(r, fac, mult * 2)
            return
        r = round(n ** (1 / 3))
        for cand in (r - 1, r, r + 1):
            if cand > 1 and cand * cand * cand == n:
                collect(cand, fac, mult * 3)
                return
        m = strip(n, P5000, fac, mult)
        if m == 1:
            return
        if m == n:
            break
        n = m
        if is_prime(n):
            fac[n] = fac.get(n, 0) + mult
            return
    d = rho(n)
    collect(d, fac, mult)
    collect(n // d, fac, mult)


def sigma(n):
    fac = {}
    collect(n, fac, 1)
    result = 1
    for p, e in fac.items():
        if e == 1:
            result *= p + 1
        else:
            result *= (pow(p, e + 1) - 1) // (p - 1)
    return result


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    name = None
    for candidate in names:
        if candidate.endswith(".in"):
            name = candidate
            break
    if name is None:
        data = open(0, "rb").read()
    else:
        with open("/input/" + name, "rb") as f:
            data = f.read()
    nums = list(map(int, data.split()))
    xs = nums[1 : 1 + nums[0]] if nums else []
    cache = {}
    lines = []
    for x in xs:
        v = cache.get(x)
        if v is None:
            v = sigma(x)
            cache[x] = v
        lines.append(str(v))
    text = "\n".join(lines) + "\n" if lines else ""
    if name is None:
        print(text, end="")
    else:
        with open("/output/" + name[:-3] + ".out", "w") as f:
            f.write(text)


main()
