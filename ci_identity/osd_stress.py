"""OSD stress: ties (uniform priors), high orders, rank-deficient H, inconsistent syndromes, DEMs."""
import hashlib, json, sys, time
import numpy as np
from scipy.sparse import csr_matrix
from ldpc import BpOsdDecoder
from ldpc.mod2 import rank as gf2_rank

pdir, out = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(31337)
res, tt = {}, {}

def run(key, H, pri, S, method, order, iters=3):
    d = BpOsdDecoder(csr_matrix(H), error_channel=list(pri), bp_method="minimum_sum", schedule="parallel",
                     ms_scaling_factor=0.625, max_iter=iters, osd_method=method, osd_order=order)
    h = hashlib.sha256(); t0 = time.perf_counter()
    for s in S:
        o = d.decode(s)
        for part in (o, d.osdw_decoding, d.osd0_decoding):
            h.update(np.ascontiguousarray(part).tobytes())
    tt[key] = time.perf_counter() - t0
    res[key] = h.hexdigest()

for t in range(60):
    m = int(rng.integers(3, 30)); n = int(rng.integers(m + 2, 130))
    H = (rng.random((m, n)) < rng.uniform(0.05, 0.4)).astype(np.uint8)
    if t % 3 == 0: H[-1] = H[0] ^ H[1]
    if t % 4 == 0: H[:, 3] = H[:, 5]
    k = n - gf2_rank(H)
    pri = np.full(n, 0.05) if t % 2 == 0 else rng.choice([0.01, 0.05, 0.05, 0.2], size=n)
    S = [(H @ (rng.random(n) < 0.12).astype(np.uint8)) % 2 for _ in range(30)] + [rng.integers(0, 2, m).astype(np.uint8) for _ in range(3)]
    S = [s for s in S if s.any()]
    for method, order in [("osd0", 0), ("osd_cs", 0), ("osd_cs", 1), ("osd_cs", min(5, k)), ("osd_cs", k), ("osd_e", min(4, k)), ("osd_e", min(8, k))]:
        if order == 0 and method != "osd0" and method != "osd_cs": continue
        run(f"rand{t}|{method}|{order}", H, pri, S, method, order)

for name, shots, configs in [("bb144_cc", 300, [("osd_cs", 10), ("osd_cs", 40), ("osd_e", 8), ("osd0", 0)]),
                             ("hgp24", 80, [("osd_cs", 20), ("osd_e", 6)]),
                             ("bb144_dem", 40, [("osd_cs", 10), ("osd_e", 5), ("osd0", 0)]),
                             ("sc9", 40, [("osd_cs", 10), ("osd0", 0)])]:
    z = np.load(f"{pdir}/{name}.npz")
    H = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    S = z["syndromes"][:shots]
    for uniform in ([False, True] if name in ("bb144_cc", "hgp24") else [False]):
        pri = np.full(H.shape[1], 0.06) if uniform else z["priors"]
        for method, order in configs:
            run(f"{name}|u{int(uniform)}|{method}|{order}", H, pri, S, method, order, iters=10)
json.dump(res, open(out, "w"), indent=0, sort_keys=True)
json.dump(tt, open(out.replace(".json", "_time.json"), "w"), indent=0, sort_keys=True)
print(len(res), "cases, total", round(sum(tt.values()), 1), "s")
