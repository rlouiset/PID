"""
Top-k Food101 test samples where pointwise source redundancy and pointwise
mechanistic (CCS) redundancy disagree most.

Input: the .npz written by food101_comm_ccs_pid.py.
Output: <out>.html (image grid with recipe titles + values) and <out>.csv.

Usage:
  python food101/food101_redundancy_examples.py food101_pointwise_convnext_roberta_seed0.npz \
      [--k 10] [--only-correct] [--out food101_redundancy_examples]
"""
import argparse
import base64
import csv
import html
import io
import os

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--only-correct", action="store_true",
                help="Restrict to samples the joint model classifies correctly")
ap.add_argument("--img-root", default=None, help="Override the image root stored in the npz")
ap.add_argument("--out", default="food101_redundancy_examples")
args = ap.parse_args()

z = np.load(args.npz, allow_pickle=False)
img_root = args.img_root or str(z["img_root"])
src, mech = z["src_red"], z["mech_red"]
gap = src - mech  # both in nats, same scale

pool = np.arange(len(gap))
if args.only_correct:
    pool = pool[z["joint_pred"] == z["labels"]]

selections = {
    "High source, low mechanistic redundancy": pool[np.argsort(-gap[pool])][: args.k],
    "High mechanistic, low source redundancy": pool[np.argsort(gap[pool])][: args.k],
}

print(f"N={len(gap)}  mean src_red={src.mean():.3f}  mean mech_red={mech.mean():.3f}  "
      f"spearman={np.corrcoef(np.argsort(np.argsort(src)), np.argsort(np.argsort(mech)))[0,1]:.3f}")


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


rows, sections = [], []
for name, idxs in selections.items():
    print(f"\n== {name} ==")
    cards = []
    for rank, i in enumerate(idxs, 1):
        cls, fn, title = str(z["classes"][i]), str(z["filenames"][i]), str(z["titles"][i])
        pred = str(z["class_names"][z["joint_pred"][i]])
        print(f"{rank:2d}. [{cls}] src={src[i]:.3f} mech={mech[i]:.3f}  {title}")
        rows.append(dict(selection=name, rank=rank, index=int(i), cls=cls, pred=pred,
                         filename=fn, title=title, src_red=float(src[i]),
                         mech_red=float(mech[i]), gap=float(gap[i]),
                         img_ce=float(z["mod0_ce"][i]), txt_ce=float(z["mod1_ce"][i]),
                         joint_ce=float(z["joint_ce"][i])))
        cards.append(f"""<figure><img src="{thumb(os.path.join(img_root, cls, fn))}" alt="">
<figcaption><b>{rank}. {html.escape(cls)}</b>{'' if pred == cls else f' <span class=bad>(pred: {html.escape(pred)})</span>'}<br>
<span class=t>{html.escape(title)}</span><br>
source R = {src[i]:.2f} · mech R = {mech[i]:.2f}<br>
CE img {z['mod0_ce'][i]:.2f} · txt {z['mod1_ce'][i]:.2f} · joint {z['joint_ce'][i]:.2f}</figcaption></figure>""")
    sections.append(f"<h2>{name}</h2><div class=grid>{''.join(cards)}</div>")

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
<p>{html.escape(os.path.basename(args.npz))} · values in nats (H(Y) − CE) · {'correct joint predictions only' if args.only_correct else 'all test samples'}</p>
{''.join(sections)}""")
print(f"\nWrote {args.out}.html and {args.out}.csv")
