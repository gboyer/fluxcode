# signewton.prune speed (bench/prune.py, 2026-12-02, AC power)

arm64, Darwin 25.6.0, Python 3.11.13, numpy 2.4.6; one thread, best of 5, 1 s scans (datetime64[ns] times).

rank: the O(n log n) ranking pass. prune: the rmse pass (rank, the count, 2 refinement passes). max_error: prune with max_error = 1% of the range (the max_error pass, farthest reach). + cap: the same with max_points = n / 100, which binds on the noisy signals (then max_error is relaxed to the tightest bound that fits: a bisection over the max_error pass). refit: prune with refit=True (the rmse pass, then least-squares values at the kept times). Times are added to rank's. Each call is timed on its own, so a difference below ~0.05 ms at 3,600 points is run-to-run noise.

(generated in 67 s)

| n | signal | rank | ns/point | prune | max_error | max_error + cap | refit | points kept (prune / max_error / + cap) |
|---|---|---|---|---|---|---|---|---|
| 3,600 | smooth + noise | 0.33 ms | 93 | +0.11 ms (+34%) | +0.20 ms (+59%) | +0.17 ms (+50%) | +0.14 ms (+40%) | 174 / 3,058 / 35 |
| 3,600 | random walk + noise | 0.41 ms | 114 | +0.05 ms (+11%) | +0.13 ms (+32%) | +0.12 ms (+28%) | +0.05 ms (+12%) | 137 / 3,222 / 36 |
| 3,600 | steps | 0.31 ms | 86 | +0.10 ms (+32%) | +0.15 ms (+47%) | +0.12 ms (+37%) | +0.13 ms (+42%) | 18 / 18 / 18 |
| 3,600 | white noise | 0.42 ms | 118 | +0.12 ms (+27%) | +0.22 ms (+51%) | +0.21 ms (+49%) | +0.07 ms (+15%) | 9 / 3,441 / 26 |
| 3,600 | vibration | 0.41 ms | 114 | +0.13 ms (+33%) | +0.24 ms (+58%) | +0.21 ms (+52%) | +0.15 ms (+38%) | 305 / 2,675 / 36 |
| 86,400 | smooth + noise | 14.08 ms | 163 | +3.17 ms (+23%) | +4.31 ms (+31%) | +4.36 ms (+31%) | +4.49 ms (+32%) | 5,184 / 5,820 / 864 |
| 86,400 | random walk + noise | 15.05 ms | 174 | +3.18 ms (+21%) | +6.06 ms (+40%) | +5.53 ms (+37%) | +3.07 ms (+20%) | 2,450 / 62,093 / 850 |
| 86,400 | steps | 13.54 ms | 157 | +2.98 ms (+22%) | +3.44 ms (+25%) | +3.40 ms (+25%) | +3.50 ms (+26%) | 332 / 332 / 332 |
| 86,400 | white noise | 15.05 ms | 174 | +1.97 ms (+13%) | +4.45 ms (+30%) | +5.69 ms (+38%) | +2.40 ms (+16%) | 8 / 81,392 / 864 |
| 86,400 | vibration | 14.56 ms | 168 | +3.30 ms (+23%) | +6.04 ms (+42%) | +5.45 ms (+37%) | +3.95 ms (+27%) | 9,024 / 63,911 / 825 |
| 1,000,000 | smooth + noise | 317.67 ms | 318 | +35.90 ms (+11%) | +43.18 ms (+14%) | +482.71 ms (+152%) | +47.31 ms (+15%) | 68,970 / 68,972 / 10,000 |
| 1,000,000 | random walk + noise | 332.17 ms | 332 | +41.78 ms (+13%) | +66.21 ms (+20%) | +62.39 ms (+19%) | +62.55 ms (+19%) | 61,744 / 106,631 / 9,917 |
| 1,000,000 | steps | 230.56 ms | 231 | +35.38 ms (+15%) | +39.62 ms (+17%) | +51.14 ms (+22%) | +50.66 ms (+22%) | 20,408 / 20,408 / 10,000 |
| 1,000,000 | white noise | 347.81 ms | 348 | +25.32 ms (+7%) | +56.13 ms (+16%) | +78.14 ms (+22%) | +39.71 ms (+11%) | 25 / 936,087 / 9,906 |
| 1,000,000 | vibration | 352.56 ms | 353 | +24.22 ms (+7%) | +56.65 ms (+16%) | +45.02 ms (+13%) | +32.25 ms (+9%) | 116,536 / 732,482 / 9,861 |
