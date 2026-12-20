"""Min-sum stress cases: long rows (cached-row kernel), tied and zero LLRs, p in {0, 1}."""
import hashlib, json, sys, warnings
import numpy as np
from scipy.sparse import csr_matrix
from ldpc import BpDecoder, BpOsdDecoder
warnings.simplefilter("ignore")
rng = np.random.default_rng(99)
res = {}
for t in range(40):
    m = int(rng.integers(2, 25)); n = int(rng.integers(20, 260))
    dens = rng.uniform(0.05, 0.5)
    H = (rng.random((m, n)) < dens).astype(np.uint8)
    choice = [0.5, 0.1, 0.1, 0.01, 0.3, 0.2]
    if t % 5 == 3: choice = choice + [0.0]
    if t % 5 == 4: choice = choice + [1.0, 0.0]
    if t % 7 == 0: choice = [0.05]
    pri = rng.choice(choice, size=n)
    S = [(H @ (rng.random(n) < 0.08).astype(np.uint8)) % 2 for _ in range(25)] + [rng.integers(0, 2, m).astype(np.uint8) for _ in range(5)]
    for sched in ["serial", "parallel", "serial_relative"]:
        for scale, iters in [(0.625, 25), (0.0, 12), (1.0, 4)]:
            d = BpDecoder(csr_matrix(H), error_channel=list(pri), bp_method="minimum_sum", schedule=sched, ms_scaling_factor=scale, max_iter=iters)
            hsh = hashlib.sha256()
            for s in S:
                o = d.decode(s)
                for part in (o, d.log_prob_ratios, np.array([d.iter, int(d.converge)])):
                    hsh.update(np.ascontiguousarray(part).tobytes())
            res[f"{t}|{sched}|{scale}"] = hsh.hexdigest()
    # random serial schedule
    d = BpDecoder(csr_matrix(H), error_channel=list(pri), bp_method="minimum_sum", schedule="serial", ms_scaling_factor=0.7, max_iter=9, random_serial_schedule=True, random_schedule_seed=t + 1)
    hsh = hashlib.sha256()
    for s in S:
        o = d.decode(s); hsh.update(o.tobytes()); hsh.update(d.log_prob_ratios.tobytes())
    res[f"{t}|random"] = hsh.hexdigest()
json.dump(res, open(sys.argv[1], "w"), indent=0, sort_keys=True)
print(len(res), "cases")
