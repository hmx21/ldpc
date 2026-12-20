import numpy as np, pickle, sys, warnings
from ldpc import BpDecoder, BpOsdDecoder
H = np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1]])
base = np.array([1,0,1,0,1,1], dtype=np.int64)
cases = {
 "u8": np.array([1,0,1],np.uint8), "bool": np.array([1,0,1],bool), "i8": np.array([1,0,1],np.int8),
 "i64_2": np.array([2,0,1]), "neg": np.array([-1,0,1]), "big": np.array([256,0,1]), "u16max": np.array([255,0,1],np.uint16),
 "f_trunc": np.array([1.7,0.2,-0.5]), "f_nan": np.array([np.nan,0,1]), "f_inf": np.array([np.inf,0,1]), "f_neg1": np.array([-1.0,0,1]),
 "f32": np.array([1,0,1],np.float32), "be_i8": np.array([1,0,1],dtype=">i8"), "strided": base[::2], "rev": base[::-1][:3].copy()[::-1],
 "readonly": np.frombuffer(bytes([1,0,1]),np.uint8), "2d": np.array([[1],[0],[1]]), "obj": np.array([1,0,1],dtype=object),
 "zeros_f": np.zeros(3), "zeros_bool": np.zeros(3,bool), "list": [1,0,1], "c128": np.array([1,0,1],complex),
 "f16": np.array([1,0,1],np.float16), "u8_strided_bool": np.array([1,1,0,0,1,1],bool)[::2],
}
res = {}
for name, s in cases.items():
    for cls, kw in [(BpDecoder, {}), (BpOsdDecoder, dict(osd_method="osd_cs", osd_order=1))]:
        d = cls(H, error_rate=0.1, max_iter=5, **kw)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                o = d.decode(s); r = (o.dtype.str, o.tolist(), [type(x).__name__ for x in o.tolist()][:1], d.converge, d.log_prob_ratios.tolist())
            except Exception as e:
                r = ("ERR", type(e).__name__, str(e))
            r = r + (tuple(str(x.message) for x in w),)
        res[(name, cls.__name__)] = r
pickle.dump(res, open(sys.argv[1], "wb"))
