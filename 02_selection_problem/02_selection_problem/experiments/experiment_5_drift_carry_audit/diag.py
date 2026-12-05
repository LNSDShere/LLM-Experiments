import numpy as np, math
D,B,M,T,STEP,SEED = 16,64,10,50,0.05,20250617
N = 100000
rng = np.random.default_rng(SEED + N)
k = max(1, N // 100)
nb = -(-N // B); pad = nb * B - N
norms = 1.0 / np.arange(1, N + 1)
norms_pad = np.concatenate([norms, np.zeros(pad)])
W = rng.standard_normal((nb * B, D))
W /= np.linalg.norm(W, axis=1, keepdims=True)
W *= norms_pad[:, None]
bmn = norms_pad.reshape(nb, B).max(axis=1)
x = rng.standard_normal(D) / math.sqrt(D)
sc = W @ x
print("||x0||=", np.linalg.norm(x))
print("max score=", sc[:N].max(), " kth-best-exact=", np.partition(sc[:N], N-k)[N-k])
bm = sc.reshape(nb, B).max(axis=1)
print("blk quantiles (0.5,0.9,0.99,1.0):", np.quantile(bm, [0.5,0.9,0.99,1.0]))
print("theta model 0.0998/k =", 0.0998/k)
base = sc.copy(); blk = bm.copy()
slots = np.argpartition(-sc[:N], k-1)[:k].copy(); slot_sc = sc[slots]
Dd = 0.0
for t in range(1, T+1):
    g = rng.standard_normal(D); g /= np.linalg.norm(g)
    mag = STEP * rng.uniform(0.5, 1.0)
    x = x + mag * g
    Dd += mag
    if t % M == 0:
        sc = W @ x
        base = sc.copy(); blk = base.reshape(nb, B).max(axis=1); Dd = 0.0
        slots = np.argpartition(-sc[:N], k-1)[:k]; slot_sc = sc[slots]
        print(f"t={t} AUDIT kth={np.partition(sc[:N], N-k)[N-k]:.3e}")
        continue
    slot_sc = W[slots] @ x
    theta = float(slot_sc.min())
    bounds = blk + Dd * bmn
    surv = bounds > theta
    brute_kth = np.partition(W @ x, N-k)[N-k]
    print(f"t={t} Dd={Dd:.3f} theta={theta:.3e} brute_kth={brute_kth:.3e} "
          f"nsurv={int(surv.sum())}/{nb} bounds_q(50,90,99)={np.quantile(bounds,[0.5,0.9,0.99])} "
          f"blk_q(50,90,99)={np.quantile(blk,[0.5,0.9,0.99])}")
    fidx = np.nonzero(np.repeat(surv, B)[:N])[0]
    fidx = fidx[~np.isin(fidx, slots)]
    fsc = W[fidx] @ x
    base[fidx] = fsc
    np.maximum.at(blk, np.concatenate([slots // B, fidx // B]), np.concatenate([slot_sc, fsc]))
    cid = np.concatenate([slots, fidx]); csc = np.concatenate([slot_sc, fsc])
    top = np.argpartition(-csc, k-1)[:k]
    slots = cid[top]; slot_sc = csc[top]
