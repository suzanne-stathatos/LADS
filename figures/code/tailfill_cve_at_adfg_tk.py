"""TailFill tail check on the 259 F-cap CVe clips, at the ADFG annotator's own t_F.

For each clip: keep the CVe clicks before the ADFG 5th mark (t_F, the whole-second trial n of clustered_bands.csv),
add the TailFill tail already computed for that clip (clust_mean - 5, which includes the post-cap large-fish marks K),
and compare with the full CVe count. This isolates the tail fill from the two annotators' different counts in the
watched part. The 95 % band is the clip's TailFill band shifted by (CVe clicks before t_F) - 5.
Direction for upstream nMNE / nMANE: watched CVe clicks keep their own, K by the ADFG large-fish directions, the
simulated fish take the majority direction of the ADFG small-fish marks.

Output  paper/data/tailfill_cve_at_adfg_tk.csv / .json
Run     python figures/code/tailfill_cve_at_adfg_tk.py
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT))
import eval_count as ec  # noqa: E402
import fig8_fcap_effect as f8  # noqa: E402

b = pd.read_csv(ROOT / "latex/bands/data/clustered_bands.csv")
cache = {r["clip"]: r for r in json.load(open(ROOT / "latex/bands/data/caphit_cache.json")) if r["clip"]}
e = f8.load().set_index("clip")
rows = []
for r in b.itertuples():
    row, c = e.loc[r.clip], cache[r.clip]
    meta = json.loads(Path(f"{LADS_DATA}/aris_jsons/Kenai_{row.camera}_{r.clip}_expertgt.json").read_text())
    fps = float(meta["frame_rate"]); pts = json.loads(row.fish_points)
    upl = str(row.upstream_direction).strip().lower() == "right"
    t = np.array([int(p["t"]) / fps for p in pts])
    up = np.array([(str(p.get("direction", "")).lower() == "ltr") == upl for p in pts], bool)
    w = t < r.n
    K = int(r.kings); ku = min(int(c["k_up"]), K); kd = K - ku
    mtail = r.clust_mean - 5; sim = mtail - K
    maj_up = c["s_up"] * 2 > (c["s_up"] + c["s_dn"])
    rows.append(dict(clip=r.clip, tk=r.n, T=r.T, true=len(t), true_up=int(up.sum()), true_dn=int((~up).sum()),
                     seen=int(w.sum()), after=int((~w).sum()), mtail=mtail, K=K,
                     pred_up=(up & w).sum() + ku + (sim if maj_up else 0), pred_dn=(~up & w).sum() + kd + (0 if maj_up else sim),
                     lo=r.clust_lo95 - 5 + w.sum(), hi=r.clust_hi95 - 5 + w.sum(),
                     old=r.clust_mean, old_lo=r.clust_lo95, old_hi=r.clust_hi95))
d = pd.DataFrame(rows)
d.to_csv(ROOT / "paper/data/tailfill_cve_at_adfg_tk.csv", index=False)
y = d.true.astype(float); x = d.seen + d.mtail
S = dict(n=len(d), sum_true=float(y.sum()), sum_est=float(x.sum()), sum_ratio=float(x.sum() / y.sum()),
         nmae=float(abs(x - y).sum() / y.sum()),
         nmne_up=float(ec.nmne_upstream(d.pred_up, d.true_up, d.pred_dn, d.true_dn)),
         nmane_up=float(ec.nmane_upstream(d.pred_up, d.true_up, d.pred_dn, d.true_dn)),
         coverage95=float(((d.lo <= y) & (y <= d.hi)).mean()), above=int((y > d.hi).sum()), below=int((y < d.lo).sum()),
         cve_before_tk=dict(sum=int(d.seen.sum()), median=float(d.seen.median()), mean=float(d.seen.mean()),
                            share_eq5=float((d.seen == 5).mean()), share_gt5=float((d.seen > 5).mean()), share_lt5=float((d.seen < 5).mean())),
         tail_only=dict(sum_cve_after=int(d.after.sum()), sum_model_tail=float(d.mtail.sum()),
                        ratio=float(d.mtail.sum() / d.after.sum()), nmae=float(abs(d.mtail - d.after).sum() / d.after.sum())),
         adfg5_plus_tail=dict(sum_ratio=float(d.old.sum() / y.sum()), nmae=float(abs(d.old - y).sum() / y.sum()),
                              coverage95=float(((d.old_lo <= y) & (y <= d.old_hi)).mean())))
(ROOT / "paper/data/tailfill_cve_at_adfg_tk.json").write_text(json.dumps(S, indent=2))
print(json.dumps(S, indent=1))
