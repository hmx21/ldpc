"""Decoders that share BpDecoder: BP+LSD, BeliefFind (and SoftInfoBpDecoder, MBP if importable)."""
import hashlib, json, sys, warnings
import numpy as np
from scipy.sparse import csr_matrix
warnings.simplefilter("ignore")
from ldpc import BpLsdDecoder, BeliefFindDecoder
res = {}
rng = np.random.default_rng(77)
probs = []
for t in range(8):
    m, n = int(rng.integers(4, 30)), int(rng.integers(20, 120))
    H = (rng.random((m, n)) < rng.uniform(0.05, 0.4)).astype(np.uint8)
    S = [(H @ (rng.random(n) < 0.1)) % 2 for _ in range(30)]
    probs.append((f"r{t}", csr_matrix(H), np.full(n, 0.05) if t % 2 else rng.choice([0.02, 0.1], n), [s for s in S if s.any()]))
for name, shots in [("bb144_cc", 150), ("hgp24", 40), ("bb144_dem", 10)]:
    z = np.load(f"problems/{name}.npz")
    H = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    probs.append((name, H, z["priors"], list(z["syndromes"][:shots])))
for name, H, pri, S in probs:
    for sched in ["parallel", "serial"]:
        for cls, kw in [(BpLsdDecoder, dict(lsd_method="lsd_cs", lsd_order=2)), (BpLsdDecoder, dict(lsd_method="lsd0", lsd_order=0)),
                        (BeliefFindDecoder, dict(uf_method="peeling" if H.shape[1] < 0 else "inversion"))]:
            if cls is BeliefFindDecoder and (np.diff(H.tocsc().indptr) == 0).any():
                continue
            d = cls(H, error_channel=list(pri), bp_method="ms", ms_scaling_factor=0.625, max_iter=10, schedule=sched, **kw)
            h = hashlib.sha256()
            for s in S:
                h.update(np.asarray(d.decode(s)).tobytes())
            res[f"{name}|{sched}|{cls.__name__}|{json.dumps(kw)}"] = h.hexdigest()
json.dump(res, open(sys.argv[1], "w"), indent=0, sort_keys=True)
print(len(res), "cases")
