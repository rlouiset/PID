"""
How often does a UPMC Food-101 title name its own class?

  full    : every word of the class name appears in the title ("apple pie" in "Best Apple Pie Recipe")
  partial : some but not all class words appear ("chicken" from chicken_quesadilla)
  none    : no class word appears

Words are lower-cased, punctuation stripped, simple plural 's'/'es' removed.

Usage:
  python food101/food101_title_leakage.py $SCRATCH/datasets/Food101/texts/test_titles.csv [--show 5]
"""
import argparse
import csv
import html
import re
import unicodedata
from collections import Counter, defaultdict


def _clean(text):
    """Undo HTML entities and literal '\\xc3\\xa8'-style escapes, then strip accents."""
    text = html.unescape(text)
    if "\\x" in text:
        try:
            raw = re.sub(r"\\x([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), text)
            text = raw.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def _words(text):
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        out.add(w)
        if len(w) > 3 and w.endswith("es"):
            out.add(w[:-2])
        if len(w) > 2 and w.endswith("s"):
            out.add(w[:-1])
    return out


def leak_level(title, cls):
    """'full', 'partial' or 'none' (see module docstring)."""
    cls_words = [w for w in cls.lower().split("_") if w not in {"and", "de", "a", "la"}]
    clean = _clean(title)
    t = _words(clean)
    # Class written as one word ("cupcake" for cup_cakes, "hotdog" for hot_dog).
    squashed = re.sub(r"[^a-z0-9]", "", clean.lower())
    joined = "".join(cls_words)
    if len(cls_words) > 1 and any(v in squashed for v in (joined, joined.rstrip("s"))):
        return "full"
    hits = sum(any(v in t for v in _words(w)) for w in cls_words)
    return "full" if hits == len(cls_words) else ("partial" if hits else "none")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--show", type=int, default=5, help="Example titles to print per class with no leak")
    args = ap.parse_args()

    per_cls = defaultdict(Counter)
    examples = defaultdict(list)
    with open(args.csv, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            title, cls = row[1].strip(), row[2].strip()
            lvl = leak_level(title, cls)
            per_cls[cls][lvl] += 1
            if lvl == "none" and len(examples[cls]) < args.show:
                examples[cls].append(_clean(title))

    tot = sum(per_cls.values(), Counter())
    n = sum(tot.values())
    print(f"N={n}  full={tot['full']/n:.1%}  partial={tot['partial']/n:.1%}  none={tot['none']/n:.1%}\n")
    print(f"{'class':<28s} {'n':>5s} {'full':>6s} {'part':>6s} {'none':>6s}")
    for cls, c in sorted(per_cls.items(), key=lambda kv: -kv[1]["none"] / sum(kv[1].values())):
        k = sum(c.values())
        print(f"{cls:<28s} {k:5d} {c['full']/k:6.1%} {c['partial']/k:6.1%} {c['none']/k:6.1%}")
    print("\nExample titles with no class word:")
    for cls, ex in sorted(examples.items()):
        for t in ex:
            print(f"  [{cls}] {t}")
