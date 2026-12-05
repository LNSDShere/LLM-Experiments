import numpy as np, collections
import prototype as P

stream = P.build_stream()
table = np.empty((P.N_ROWS, P.DIM), np.float32)
table[:] = P.hash_rows(np.arange(P.N_ROWS), P.BASE_SEED)
m = np.zeros_like(table); v = np.zeros_like(table); age = np.zeros(P.N_ROWS, np.int32)
rec = []
for t, (i, j) in enumerate(stream):
    r = table[j]; y = P.teacher_row(j)
    L = float(np.mean((r - y) ** 2))
    rec.append((t, j, int(age[j]), L))
    g = (2.0 / P.DIM) * (r - y)
    before = r.copy()
    table[j] -= P.adam_row(m[j], v[j], g, age[j] + 1); age[j] += 1
    if t < 3:
        d0 = float(np.mean((before - y) ** 2)); d1 = float(np.mean((table[j] - y) ** 2))
        print(f"t={t} j={j} dist {d0:.4f} -> {d1:.4f} (moved {d0-d1:+.4f})")

Ls = np.array([x[3] for x in rec])
for b in range(6):
    print("block", b, "mean_loss", round(float(Ls[b*50:(b+1)*50].mean()), 4))
buckets = collections.defaultdict(list)
for (t, j, a, L) in rec[-100:]:
    buckets[min(a, 5)].append(L)
print("--- last 100 transitions by PRIOR visit count (loss measured pre-update) ---")
for k in sorted(buckets):
    print("prior_visits", k, "n", len(buckets[k]), "mean_loss", round(float(np.mean(buckets[k])), 4))
# single-visit rows should measure <= (0.667-0.2)^2 ~ 0.218 if the first update moved lr toward target
ones = [(t, j, L) for (t, j, a, L) in rec if a == 1 and L > 0.25]
print("prior_visits==1 but loss>0.25:", len(ones), ones[:8])
# check one such row's actual current distance vs teacher
if ones:
    t0, j0, L0 = ones[0]
    print("row", j0, "at t", t0, "loss", L0, "dist", float(np.mean((table[j0] - P.teacher_row(j0))**2)), "age", int(age[j0]))
