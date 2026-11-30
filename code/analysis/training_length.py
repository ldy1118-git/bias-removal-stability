"""학습 길이 실험(사전 설계 §9) 분석: A 18층, RTX A6000, 시드 0~5, 30에폭 대 90에폭.

    python code/analysis/training_length.py > docs/analysis_outputs/학습길이_분석_1116.txt
"""
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as an  # noqa: E402

rows = [r for r in an.A6K.values() if r['cfg']['arch'] == 'resnet18' and r['cfg']['norm'] == 'none'
        and r['cfg']['blocks'] == '2,2,2,2' and not (r['cfg'].get('res_scale') or 0) and r['cfg']['lr'] in (0.4, 0.48)]
print("학습 길이 실험 (A 18층, A6000, 시드 0~5) — 설계 문서 §9의 판정 기준")


def cell(ep, lr, b):
    return [r for r in rows if r['cfg']['epochs'] == ep and r['cfg']['lr'] == lr and r['cfg']['bias'] == b]


out = {}
for lr in (0.4, 0.48):
    for ep in (30, 90):
        on, off = cell(ep, lr, True), cell(ep, lr, False)
        a1, a0 = an.acc_ok(on), an.acc_ok(off)
        d = st.mean(a0) - st.mean(a1)
        ci = an.diff_ci(a1, a0)
        p = an.mw_p(an.vals(on), an.vals(off))
        fl = lambda rs: st.mean(r['final_train_loss'] for r in rs if not r['diverged'])
        out[(lr, ep)] = (a1, a0)
        print(f"  lr {lr} {ep}에폭: 있음 {st.mean(a1):.2f} (n {len(on)}, 발산 {len(on)-len(a1)}) → 없음 {st.mean(a0):.2f} (n {len(off)}, 발산 {len(off)-len(a0)})"
              f"  차이 {d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  순위 p={p:.4f}  최종 훈련 손실 {fl(on):.3f} / {fl(off):.3f}")
        print(f"      시드별 있음 {[round(x,1) for x in sorted(a1)]}  없음 {[round(x,1) for x in sorted(a0)]}")
    (b1, b0), (c1, c0) = out[(lr, 30)], out[(lr, 90)]

    def f(rnd):
        m = lambda x: st.mean(rnd.choices(x, k=len(x)))
        return (m(c0) - m(c1)) - (m(b0) - m(b1))
    ci = an.boot(f)
    ch = (st.mean(c0) - st.mean(c1)) - (st.mean(b0) - st.mean(b1))
    print(f"  lr {lr} 변화(90에폭 효과 − 30에폭 효과): {ch:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
