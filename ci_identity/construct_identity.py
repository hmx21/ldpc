"""Decoders built from different input formats: matrix round trip and decodings (digest per case)."""
import hashlib, json, sys
import numpy as np, scipy.sparse as sp
from ldpc import BpDecoder, BpOsdDecoder
from ldpc.mod2 import rank as gf2_rank
from ldpc.bp_decoder import io_test
rng = np.random.default_rng(5)
res = {}
z = np.load("problems/bb144_dem.npz")
Hdem = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
mats = [("dem", Hdem, z["syndromes"][:15])]
for t in range(6):
    m, n = int(rng.integers(3, 20)), int(rng.integers(10, 60))
    H = (rng.random((m, n)) < 0.25).astype(np.uint8)
    S = [(H @ (rng.random(n) < 0.1)) % 2 for _ in range(20)]
    mats.append((f"r{t}", sp.csr_matrix(H), np.array(S, np.uint8)))
for name, H, S in mats:
    coo = H.tocoo()
    dup = sp.coo_matrix((np.concatenate([coo.data, coo.data[:5]]), (np.concatenate([coo.row, coo.row[:5]]), np.concatenate([coo.col, coo.col[:5]]))), shape=H.shape)
    explicit_zero = H.tolil(); explicit_zero = explicit_zero.tocsr(); explicit_zero.data = explicit_zero.data.copy()
    if explicit_zero.nnz: explicit_zero.data[0] = 0   # explicit zero kept in storage
    formats = {"csr": H, "csc": H.tocsc(), "coo": coo, "coo_dup": dup, "explicit_zero": explicit_zero}
    if H.shape[1] < 100: formats["ndarray"] = H.toarray()
    for fmt, M in formats.items():
        h = hashlib.sha256()
        back = io_test(M)
        h.update(np.asarray(back.toarray()).tobytes())
        k = H.shape[1] - gf2_rank(H.toarray()) if H.shape[1] < 1000 else 4
        for cls, kw in [(BpDecoder, {}), (BpOsdDecoder, dict(osd_method="osd_cs", osd_order=min(4, k)))]:
            d = cls(M, error_rate=0.05, bp_method="ms", max_iter=10, schedule="serial", **kw)
            for s in S:
                h.update(d.decode(s).tobytes()); h.update(d.log_prob_ratios.tobytes())
        res[f"{name}|{fmt}"] = h.hexdigest()
json.dump(res, open(sys.argv[1], "w"), indent=0, sort_keys=True)
print(len(res), "cases")
