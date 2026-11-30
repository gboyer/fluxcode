"""Margin a floor guard needs: for noise blocks (with and without outliers) whose re-encode moves,
the decoded block's floor_step / 2^planned (printed by the FX_TRACE build); and whether noisy
integer counts are floored with raw data on the finer grid (the guard's fresh-data reach)."""

import os
import subprocess
import sys

import numpy as np

import fluxcode
from fluxcode import Params, verify

if sys.argv[1:2] == ["one"]:
    x = np.load(sys.argv[2] if len(sys.argv) > 2 else "/dev/null")
    p = Params(noise_floor_sigma=float(os.environ["F"]))
    d = fluxcode.decode_group(fluxcode.encode_blocks(x, [len(x)], p).payload).values
    print("--", file=sys.stderr)
    fluxcode.encode_blocks(d, [len(d)], p)
    sys.exit()

rng = np.random.default_rng(7)
ratios = []
for case in range(8000):
    n = int(rng.integers(128, 1200))
    f = float(rng.choice([0.25, 0.5, 1.0, 2.0]))
    x = rng.normal(size=n) * 10 ** rng.uniform(-3, 3)
    if case % 2:
        x[rng.integers(0, n, int(rng.integers(1, 6)))] = float(rng.choice([50, 200, 1e4])) * x.std()
    p = Params(noise_floor_sigma=f)
    r = fluxcode.encode_blocks(x, [n], p)
    if verify.fixed_point(r.payload, p):
        path = f"/private/tmp/claude-502/-Users-garryboyer-fluxcode/66b9866b-7c9f-4e1e-bfd1-17924650e25c/scratchpad/fp_{case}.npy"
        np.save(path, x)
        out = subprocess.run([sys.executable, __file__, "one", path], env={**os.environ, "FX_TRACE": "1", "F": str(f)},
                             capture_output=True, text=True).stderr
        second = out.split("--", 1)[1]
        rs = [float(l.split()[2]) for l in second.splitlines() if l.startswith("floor:")]
        ratios.append((f, case % 2, rs))
print(f"moved: {len(ratios)} of 8000")
for f, outl, rs in ratios:
    print(f"  f={f} outliers={bool(outl)} decoded floor_step/2^planned={rs}")
# noisy integer counts: floored? raw on the finer grid?
hits = tot = 0
for case in range(3000):
    sigma = float(rng.uniform(2, 200))
    x = np.round(rng.normal(size=1000) * sigma + 1000 * np.sin(np.arange(1000) / 50))
    from fluxcode import _verify_decode as vd
    d = vd.decode(fluxcode.encode_blocks(x, [1000], Params()).payload)
    e = int(d.exponents[0])
    if not (d.flags[0] & 0x44) and e >= 1:
        tot += 1
        hits += bool(np.all(np.ldexp(x, 1 - e) == np.floor(np.ldexp(x, 1 - e))))
print(f"noisy integer counts: floored to e>=1 in {tot}/3000, raw on 2^(e-1) in {hits}")
