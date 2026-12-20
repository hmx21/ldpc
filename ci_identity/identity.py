"""Run a fixed grid of BP / BP-OSD decodings and print one digest per case (JSON).

Usage: python identity.py PROBLEM_DIR OUT.json [--quick]
Compare two runs with compare_identity.py.
"""
import hashlib, itertools, json, sys
import numpy as np
from scipy.sparse import csr_matrix
from ldpc import BpDecoder, BpOsdDecoder
from ldpc.mod2 import rank as gf2_rank

pdir, out_path = sys.argv[1], sys.argv[2]
quick = "--quick" in sys.argv

def load(name):
    z = np.load(f"{pdir}/{name}.npz")
    H = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return H, z["priors"], z["syndromes"]

def random_problems():
    rng = np.random.default_rng(12345)
    probs = []
    for t in range(12):
        m, n = int(rng.integers(3, 30)), int(rng.integers(5, 70))
        H = (rng.random((m, n)) < rng.uniform(0.08, 0.35)).astype(np.uint8)
        if t % 3 == 0 and m > 2:
            H[-1] = H[0] ^ H[1]          # dependent row
        if t % 4 == 1:
            H[:, 0] = 0                   # empty column
        if t % 5 == 2:
            H[:, 1] = H[:, 2]             # repeated column
        pri = rng.choice([0.01, 0.05, 0.1, 0.2], size=n) if t % 2 else np.full(n, 0.07)
        S = []
        for _ in range(60):
            e = (rng.random(n) < pri).astype(np.uint8)
            S.append(H @ e % 2)
        S.append((rng.random(m) < 0.5).astype(np.uint8))   # possibly inconsistent syndrome
        probs.append((f"rand{t}", csr_matrix(H), pri, np.array(S, np.uint8)))
    return probs

problems = random_problems()
for name, shots in [("bb144_cc", 200), ("hgp24", 60), ("bb144_dem", 12), ("sc9", 12)]:
    H, pri, S = load(name)
    problems.append((name, H, pri, S[: (shots // 3 if quick else shots)]))

bp_grid = [
    dict(bp_method="minimum_sum", schedule="parallel", ms_scaling_factor=0.625, max_iter=30),
    dict(bp_method="minimum_sum", schedule="parallel", ms_scaling_factor=1.0, max_iter=7),
    dict(bp_method="minimum_sum", schedule="parallel", ms_scaling_factor=0.0, max_iter=20),
    dict(bp_method="minimum_sum", schedule="serial", ms_scaling_factor=0.625, max_iter=30),
    dict(bp_method="minimum_sum", schedule="serial", ms_scaling_factor=0.0, max_iter=12),
    dict(bp_method="minimum_sum", schedule="serial", ms_scaling_factor=0.8, max_iter=15, random_serial_schedule=True, random_schedule_seed=5),
    dict(bp_method="minimum_sum", schedule="serial_relative", ms_scaling_factor=0.7, max_iter=10),
    dict(bp_method="product_sum", schedule="parallel", max_iter=20),
    dict(bp_method="product_sum", schedule="serial", max_iter=10),
]
osd_grid = [dict(osd_method="osd0", osd_order=0), dict(osd_method="osd_cs", osd_order=4), dict(osd_method="osd_e", osd_order=3)]
dtypes = [np.uint8, np.bool_, np.int64, np.float64]

def h(*arrays):
    d = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        d.update(str(a.dtype).encode()); d.update(np.ascontiguousarray(a).tobytes())
    return d

results = {}
for (name, H, pri, S), bp in itertools.product(problems, bp_grid):
    big = H.shape[1] > 5000
    if big and bp["bp_method"] == "product_sum":
        continue
    if name.startswith(("bb144_dem", "sc9")) and bp["schedule"] == "serial_relative":
        continue
    kw = dict(bp, error_channel=list(pri))
    # BP alone, several input dtypes
    for dt in (dtypes if not big else [np.uint8]):
        dec = BpDecoder(H, **kw)
        d = hashlib.sha256()
        for s in S:
            o = dec.decode(s.astype(dt))
            for part in (o, dec.log_prob_ratios, np.array([dec.iter, int(dec.converge)])):
                d.update(str(np.asarray(part).dtype).encode()); d.update(np.ascontiguousarray(part).tobytes())
        results[f"{name}|BP|{json.dumps(bp, sort_keys=True)}|{np.dtype(dt).name}"] = d.hexdigest()
    if "random_serial_schedule" in bp or bp["bp_method"] == "product_sum" or (big and bp["schedule"] != "parallel" and bp["ms_scaling_factor"] != 0.625):
        continue
    k = H.shape[1] - gf2_rank(H.toarray()) if not big else None
    for osd in (osd_grid if not big else osd_grid[:2]):
        # ldpc 2.4.1 writes out of bounds in osd_setup when an OSD-CS order exceeds k (crashes on Linux and Windows)
        if osd["osd_method"] == "osd_cs" and k is not None and osd["osd_order"] > k:
            continue
        for dt in ([np.uint8, np.int64] if not big else [np.uint8]):
            dec = BpOsdDecoder(H, **kw, **osd)
            d = hashlib.sha256()
            for s in S:
                o = dec.decode(s.astype(dt))
                for part in (o, dec.osdw_decoding, dec.osd0_decoding, dec.log_prob_ratios,
                             np.array([dec.iter, int(dec.converge)])):
                    d.update(str(np.asarray(part).dtype).encode()); d.update(np.ascontiguousarray(part).tobytes())
            results[f"{name}|OSD|{json.dumps(bp, sort_keys=True)}|{json.dumps(osd, sort_keys=True)}|{np.dtype(dt).name}"] = d.hexdigest()
    print(name, bp["bp_method"], bp["schedule"], bp.get("ms_scaling_factor"), flush=True, file=sys.stderr)

json.dump(results, open(out_path, "w"), indent=0, sort_keys=True)
print(len(results), "cases")
