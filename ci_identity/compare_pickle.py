import pickle, sys, math
a, b = (pickle.load(open(p, "rb")) for p in sys.argv[1:3])
def same(x, y):
    if isinstance(x, float) and isinstance(y, float):
        return x == y or (math.isnan(x) and math.isnan(y))
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(u, v) for u, v in zip(x, y))
    return x == y
diff = [k for k in a if k not in b or not same(a[k], b[k])]
print(f"{len(a)} cases, {len(diff)} differ, {len(set(a) ^ set(b))} missing")
for k in diff[:20]: print("  DIFF", k)
sys.exit(1 if diff or set(a) ^ set(b) else 0)
