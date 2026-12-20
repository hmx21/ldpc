import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
diff = [k for k in a if a[k] != b.get(k)]
missing = set(a) ^ set(b)
print(f"{len(a)} cases, {len(diff)} differ, {len(missing)} missing")
for k in diff[:30]: print("  DIFF", k)
sys.exit(1 if diff or missing else 0)
