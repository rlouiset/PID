"""
Top-k Food101 test samples where pointwise source and mechanistic redundancy
disagree most, keeping only samples that are extreme on EVERY seed.

Definitions (paper Sec. 3.2.1): r = sign-filtered pointwise I_min (Eq. 3),
r_src = min_m i(z^R_m; y) (Eq. 8), r_mech = r - r_src. No pointwise clipping:
r_mech can be negative per sample (the E.2 correction is distribution-level only).

Input: one .npz per seed, written by food101_comm_ccs_pid.py (same test set).
Output: <out>.html (image grid with recipe titles + values) and <out>.csv.

Usage:
  python food101/food101_redundancy_examples.py \
      food101_pointwise_convnext_roberta_seed0.npz food101_pointwise_convnext_roberta_seed1.npz \
      [--k 10] [--stable-pct 10] [--only-correct] [--min-R 1.0] [--leak none partial]
      [--allow-negative-mech] [--train-csv PATH] [--min-train-dup N]
"""
import argparse
import base64
import csv
import html
from collections import Counter
import io
import os

import numpy as np
from PIL import Image

from food101_title_leakage import leak_level  # same folder as this script

ap = argparse.ArgumentParser()
ap.add_argument("npz", nargs="+", help="One pointwise .npz per seed")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--stable-pct", type=float, default=10.0,
                help="A sample is kept for a list only if it is in the top (or bottom) "
                     "this-many percent of the filtered pool on every seed")
ap.add_argument("--only-correct", action="store_true",
                help="Keep only samples the joint model classifies correctly on every seed")
ap.add_argument("--min-R", type=float, default=1.0,
                help="Keep only samples whose total redundancy r is at least this many nats on every seed")
ap.add_argument("--leak", choices=["full", "partial", "none"], nargs="+", default=None,
                help="Keep only titles with these class-name leak levels (see food101_title_leakage.py)")
ap.add_argument("--allow-negative-mech", action="store_true",
                help="Keep samples with r_src > r (negative r_mech) on some seed; excluded by default "
                     "because the two estimators then disagree rather than showing pure source redundancy")
ap.add_argument("--train-csv", default=None,
                help="train_titles.csv used to count how often each test title appears in training "
                     "(default: <data_root>/texts/train_titles.csv, derived from the npz image root)")
ap.add_argument("--min-train-dup", type=int, default=0,
                help="Keep only titles that appear at least this many times in training")
ap.add_argument("--img-root", default=None, help="Override the image root stored in the npz")
ap.add_argument("--out", default="food101_redundancy_examples")
args = ap.parse_args()

zs = [np.load(p, allow_pickle=False) for p in args.npz]
z = zs[0]
for p, zi in zip(args.npz[1:], zs[1:]):
    if not np.array_equal(zi["filenames"], z["filenames"]):
        raise SystemExit(f"{p} is not on the same test set (sample order differs) as {args.npz[0]}")
img_root = args.img_root or str(z["img_root"])
S, N = len(zs), len(z["filenames"])

R_s    = np.stack([zi["mech_red"] for zi in zs])   # npz field name: total redundancy r (Eq. 3)
src_s  = np.stack([zi["src_red"] for zi in zs])
mech_s = R_s - src_s
gap_s  = src_s - mech_s
R, src, mech, gap = (a.mean(0) for a in (R_s, src_s, mech_s, gap_s))
ce = {k: np.stack([zi[k] for zi in zs]).mean(0) for k in ("mod0_ce", "mod1_ce", "joint_ce")}
correct_s = np.stack([zi["joint_pred"] == zi["labels"] for zi in zs])


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


for s, p in enumerate(args.npz):
    print(f"[{os.path.basename(p)}] mean r={R_s[s].mean():.3f}  r_src={src_s[s].mean():.3f}  "
          f"source fraction={src_s[s].mean() / max(R_s[s].mean(), 1e-12):.1%} (paper Table 5: 57%)  "
          f"r_mech<0 on {np.mean(mech_s[s] < 0):.1%}  r=0 on {np.mean(R_s[s] == 0):.1%}")
if S > 1:
    print("Cross-seed Spearman (seed 0 vs others):")
    for s in range(1, S):
        print(f"  seed{s}: r={spearman(R_s[0], R_s[s]):.3f}  r_src={spearman(src_s[0], src_s[s]):.3f}  "
              f"r_mech={spearman(mech_s[0], mech_s[s]):.3f}  gap={spearman(gap_s[0], gap_s[s]):.3f}")
else:
    print("Only one seed given: no stability filter is applied beyond that seed's own ranking.")

leak = np.array([leak_level(str(t), str(c)) for t, c in zip(z["titles"], z["classes"])])

# How often each test title appears verbatim in the training CSV, and with the same class.
# Titles are processed as in Food101Dataset (strip + html.unescape), as stored in the npz.
train_csv = args.train_csv or os.path.join(os.path.dirname(os.path.dirname(img_root.rstrip("/"))),
                                           "texts", "train_titles.csv")
if os.path.isfile(train_csv):
    tr_title, tr_pair = Counter(), Counter()
    with open(train_csv, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            t = html.unescape(row[1].strip())
            tr_title[t] += 1
            tr_pair[(t, row[2].strip())] += 1
    dup = np.array([tr_title[str(t)] for t in z["titles"]])
    dup_same = np.array([tr_pair[(str(t), str(c))] for t, c in zip(z["titles"], z["classes"])])
    print(f"train duplicates ({train_csv}): {np.mean(dup > 0):.1%} of test titles appear in training; "
          f"{np.mean(dup >= 10):.1%} appear 10+ times")
else:
    if args.min_train_dup:
        raise SystemExit(f"--min-train-dup needs the training titles, not found at {train_csv} (use --train-csv)")
    print(f"No training titles at {train_csv}: duplicate counts not shown (use --train-csv)")
    dup = dup_same = None
pool = np.arange(N)
if args.only_correct:
    pool = pool[correct_s[:, pool].all(0)]
pool = pool[(R_s[:, pool] >= args.min_R).all(0)]
if not args.allow_negative_mech:
    pool = pool[(mech_s[:, pool] >= 0).all(0)]
if args.leak:
    pool = pool[np.isin(leak[pool], args.leak)]
if args.min_train_dup:
    pool = pool[dup[pool] >= args.min_train_dup]
if len(pool) == 0:
    raise SystemExit("No samples left after filters: loosen --min-R / --leak / --only-correct.")

# Per-seed percentile of the gap within the filtered pool (0 = most mechanistic, 100 = most source).
pct = np.stack([100.0 * np.argsort(np.argsort(g[pool])) / max(len(pool) - 1, 1) for g in gap_s])
hi = pool[(pct >= 100 - args.stable_pct).all(0)]
lo = pool[(pct <= args.stable_pct).all(0)]
print(f"pool after filters: {len(pool)}  stable source-dominated: {len(hi)}  "
      f"stable mechanistic-dominated: {len(lo)}  (top/bottom {args.stable_pct:g}% on all {S} seed(s))")

selections = {
    "High source, low mechanistic redundancy": hi[np.argsort(-gap[hi])][: args.k],
    "High mechanistic, low source redundancy": lo[np.argsort(gap[lo])][: args.k],
}


def thumb(path, size=224):
    try:
        im = Image.open(path).convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception as e:  # keep going if an image is missing
        print(f"  could not read {path}: {e}")
        return ""


def rng(a, i):
    return f"{a[:, i].min():.2f}–{a[:, i].max():.2f}" if S > 1 else f"{a[0, i]:.2f}"


rows, sections = [], []
for name, idxs in selections.items():
    print(f"\n== {name} ({len(idxs)}) ==")
    cards = []
    for rank, i in enumerate(idxs, 1):
        cls, fn, title = str(z["classes"][i]), str(z["filenames"][i]), str(z["titles"][i])
        pred = str(z["class_names"][z["joint_pred"][i]])
        print(f"{rank:2d}. [{cls}] r={R[i]:.3f} src={src[i]:.3f} mech={mech[i]:.3f} leak={leak[i]}{'' if dup is None else f' train_dup={dup[i]}({dup_same[i]} same class)'}  {title}")
        rows.append(dict(selection=name, rank=rank, index=int(i), cls=cls, pred_seed0=pred,
                         filename=fn, title=title, leak=str(leak[i]),
                         train_dup=None if dup is None else int(dup[i]),
                         train_dup_same_class=None if dup is None else int(dup_same[i]),
                         R=float(R[i]), src_red=float(src[i]), mech_red=float(mech[i]), gap=float(gap[i]),
                         **{f"src_red_seed{s}": float(src_s[s, i]) for s in range(S)},
                         **{f"mech_red_seed{s}": float(mech_s[s, i]) for s in range(S)},
                         img_ce=float(ce["mod0_ce"][i]), txt_ce=float(ce["mod1_ce"][i]),
                         joint_ce=float(ce["joint_ce"][i])))
        cards.append(f"""<figure><img src="{thumb(os.path.join(img_root, cls, fn))}" alt="">
<figcaption><b>{rank}. {html.escape(cls)}</b>{'' if pred == cls else f' <span class=bad>(pred: {html.escape(pred)})</span>'}<br>
<span class=t>{html.escape(title)}</span> <small>[leak: {leak[i]}{'' if dup is None else f' · in training {dup[i]}× ({dup_same[i]}× same class)'}]</small><br>
r = {R[i]:.2f} = source {src[i]:.2f} + mech {mech[i]:.2f}<br>
<small>across seeds: source {rng(src_s, i)} · mech {rng(mech_s, i)}</small><br>
CE img {ce['mod0_ce'][i]:.2f} · txt {ce['mod1_ce'][i]:.2f} · joint {ce['joint_ce'][i]:.2f}</figcaption></figure>""")
    if not cards:
        cards.append("<p>No sample passes the stability filter: raise --stable-pct.</p>")
    sections.append(f"<h2>{name}</h2><div class=grid>{''.join(cards)}</div>")

if rows:
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

with open(args.out + ".html", "w") as f:
    f.write(f"""<!doctype html><meta charset=utf-8><title>Food101 redundancy examples</title>
<style>body{{font:14px system-ui,sans-serif;margin:16px;background:#fff;color:#111}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}}
figure{{margin:0}} img{{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px}}
.t{{color:#444}} .bad{{color:#b00}}</style>
<h1>Food101: source vs mechanistic redundancy</h1>
<p>{S} seed(s): {html.escape(', '.join(os.path.basename(p) for p in args.npz))} ·
values in nats, mean over seeds; r_mech = r − r_source ·
{'' if args.allow_negative_mech else 'r_mech ≥ 0 on every seed · '}kept if in top/bottom {args.stable_pct:g}% on every seed · r ≥ {args.min_R:g} on every seed ·
{'correct on every seed' if args.only_correct else 'all test samples'} ·
leak: {', '.join(args.leak) if args.leak else 'any'}{f' · title seen ≥ {args.min_train_dup}× in training' if args.min_train_dup else ''}</p>
{''.join(sections)}""")
print(f"\nWrote {args.out}.html" + (f" and {args.out}.csv" if rows else ""))
