exec(open("stats.py").read().split("for name in")[0])
from collections import defaultdict
from math import comb
for name in ["A10","A18","A34","B","C","D"]:
    rows = cond(name); g = defaultdict(list)
    for r in rows: g[(r["cfg"]["lr"], r["cfg"]["bias"])].append(r)
    son, soff, more, n = [], [], 0, 0
    for lr in sorted({k[0] for k in g}):
        a = [r["test_acc"] for r in g[(lr,True)] if not r["diverged"]]
        b = [r["test_acc"] for r in g[(lr,False)] if not r["diverged"]]
        if len(a) >= 2 and len(b) >= 2:
            x, y = st.stdev(a), st.stdev(b); son.append(x); soff.append(y)
            if abs(x-y) > 1e-9:
                n += 1; more += y > x
    k = max(more, n-more); p = min(1, 2*sum(comb(n,i) for i in range(k, n+1))/2**n)
    sp = lambda b: sum(r["loss_spikes"]>0 for r in rows if r["cfg"]["bias"]==b)
    print(f"{name}: mean sd on {st.mean(son):.2f} off {st.mean(soff):.2f} | median {st.median(son):.2f}/{st.median(soff):.2f} | off larger {more}/{n} sign p={p:.2f} | runs w/ spike on {sp(True)} off {sp(False)}")
