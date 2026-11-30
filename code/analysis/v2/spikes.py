exec(open("stats.py").read().split("for name in")[0])
from collections import defaultdict
for name in ["A10","A18","A34","B","C","D"]:
    rows = cond(name); g = defaultdict(list)
    for r in rows: g[(r["cfg"]["lr"], r["cfg"]["bias"])].append(r)
    print(name)
    for lr in sorted({k[0] for k in g}):
        s = lambda b: " ".join(f"{r['loss_spikes']}{'d' if r['diverged'] else ''}" for r in g[(lr,b)])
        print(f"  {lr:<6g} on[{s(True)}]  off[{s(False)}]")
