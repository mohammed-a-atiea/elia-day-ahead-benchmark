import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (ALIGNED, DATASET_REPORT, NWP, WEATHER_CENTROID, WEATHER_PREVDAY1,
                   IMB, IMB_VAL, DA_PRICE, CAPACITY, CAPACITY_SPLIT,
                   ROOT, DATA, EXTRACTS, RESULTS, FIGURES, RAW, result, figure)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import textwrap, json

W = 16.2/2.54
FS_H, FS_B, FS_N = 8.0, 7.4, 7.8
PAD_X, PAD_Y = 0.050, 0.048
BUL_IND = 0.105
GAP_X, GAP_Y = 0.10, 0.10
MARGIN = 0.09
FILL = {"blue":"#e6eef8","green":"#e7f3e7","amber":"#fdf1da","red":"#fbe6e6","purple":"#ece6f5"}
EDGE = {"blue":"#3d6fa8","green":"#4a8a4f","amber":"#b8862f","red":"#a94a4a","purple":"#6b5696"}

COLS = [
 ("1", "blue", [
   ("Elia open data", ["load, wind, PV", "capacity", "imbalance prices"]),
   ("Open-Meteo NWP", ["wind at 10 m", "wind at 100 m", "gusts, temp.", "cloud, radiation"]),
 ]),
 ("2", "green", [
   ("Feature layer", ["calendar terms", "lags 24-168 h", "rolling stats", "NWP fields", "all at t-24 h", "or earlier"]),
 ]),
 ("3", "amber", [
   ("Forecast models", ["targets:", "load, wind, PV", "persistence", "ridge", "MLP, 64-32", "shared trunk", "quantile"]),
 ]),
 ("4", "red", [
   ("Point error", ["RMSE, MAE", "R\u00b2, skill score"]),
   ("Simulated cost", ["day-ahead energy", "imbalance settlement", "at realised prices"]),
 ]),
 ("5", "purple", [
   ("Two rankings", ["rank by RMSE", "rank by cost", "orders diverge"]),
 ]),
]

def measure(wrap_chars, do_draw=False):
    fig = plt.figure(figsize=(W, 3.0), dpi=300)
    ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,3.0); ax.axis("off")
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    def tw(s, fs, bold=False):
        t = ax.text(0,0,s,fontsize=fs,family="DejaVu Sans", fontweight="bold" if bold else "normal")
        w = t.get_window_extent(renderer=r).width/fig.dpi
        t.remove(); return w
    lh_h, lh_b = FS_H*1.34/72, FS_B*1.40/72
    cols=[]
    for num,key,boxes in COLS:
        cb=[]
        for head,bul in boxes:
            items=[textwrap.wrap(b, wrap_chars) or [b] for b in bul]
            lines=[l for it in items for l in it]
            bw = max([tw(head,FS_H,True)] + [tw(l,FS_B) for l in lines]) + 2*PAD_X + BUL_IND
            bh = lh_h + len(lines)*lh_b + 2*PAD_Y
            cb.append(dict(head=head, items=items, w=bw, h=bh))
        colw = max(b["w"] for b in cb)
        colh = sum(b["h"] for b in cb) + GAP_Y*(len(cb)-1)
        cols.append(dict(num=num,key=key,boxes=cb,w=colw,h=colh,
                         label_w=tw(num,FS_N,True)+0.06))
    total = sum(c["w"] for c in cols) + GAP_X*(len(cols)-1)
    plt.close(fig)
    return cols, total

wrap = 22
while True:
    cols, total = measure(wrap)
    if total <= W - 2*MARGIN or wrap <= 8: break
    wrap -= 1

LABEL_H = 0.20
H = max(c["h"] for c in cols) + LABEL_H + 2*MARGIN
fig = plt.figure(figsize=(W, H), dpi=600)
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off")
fig.canvas.draw(); rr = fig.canvas.get_renderer()
lh_h, lh_b = FS_H*1.34/72, FS_B*1.40/72

xs=[]; x=MARGIN
for c in cols: xs.append(x); x += c["w"] + GAP_X
used_right = x - GAP_X

rects={}
for ci,c in enumerate(cols):
    top = H - MARGIN
    ax.text(xs[ci]+c["w"]/2, top-0.02, c["num"], ha="center", va="top",
            fontsize=FS_N, fontweight="bold", color=EDGE[c["key"]], family="DejaVu Sans")
    y = top - LABEL_H
    for bi,b in enumerate(c["boxes"]):
        y0 = y - b["h"]
        rects[(ci,bi)] = (xs[ci], y0, c["w"], b["h"])
        ax.add_patch(FancyBboxPatch((xs[ci], y0), c["w"], b["h"],
            boxstyle="round,pad=0,rounding_size=0.055", linewidth=1.0,
            facecolor=FILL[c["key"]], edgecolor=EDGE[c["key"]], zorder=2))
        ax.text(xs[ci]+c["w"]/2, y0+b["h"]-PAD_Y-lh_h/2, b["head"], ha="center", va="center",
                fontsize=FS_H, fontweight="bold", color="#1a1a1a", family="DejaVu Sans", zorder=3)
        ty = y0+b["h"]-PAD_Y-lh_h-lh_b/2
        tx = xs[ci]+PAD_X+BUL_IND
        for item in b["items"]:
            for k,l in enumerate(item):
                if k == 0:
                    ax.text(xs[ci]+PAD_X, ty, "\u2022", ha="left", va="center", fontsize=FS_B,
                            color=EDGE[c["key"]], family="DejaVu Sans", zorder=3)
                ax.text(tx, ty, l, ha="left", va="center", fontsize=FS_B,
                        color="#222222", family="DejaVu Sans", zorder=3)
                ty -= lh_b
        y = y0 - GAP_Y

for ci in range(len(cols)-1):
    for bi in range(len(cols[ci]["boxes"])):
        x0,y0,w,h = rects[(ci,bi)]
        for bj in range(len(cols[ci+1]["boxes"])):
            x1,y1,w1,h1 = rects[(ci+1,bj)]
            ax.add_patch(FancyArrowPatch((x0+w, y0+h/2), (x1, y1+h1/2),
                arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color="#555555",
                shrinkA=0, shrinkB=0, zorder=1))

fig.savefig(os.path.join(FIGURES, "fig0_framework.png"), dpi=600, facecolor="white")
fig.savefig(os.path.join(FIGURES, "fig0_framework.svg"), facecolor="white")
fig.savefig(os.path.join(FIGURES, "fig0_framework.pdf"), facecolor="white")

fig.canvas.draw(); ren = fig.canvas.get_renderer()
issues=[]
for ci,c in enumerate(cols):
    for bi,b in enumerate(c["boxes"]):
        x0,y0,w,h = rects[(ci,bi)]
        for t in ax.texts:
            tb = t.get_window_extent(renderer=ren).transformed(ax.transData.inverted())
            if x0-1e-9 <= tb.x0 and tb.x1 <= x0+w+1e-9 and y0-1e-9 <= tb.y0 and tb.y1 <= y0+h+1e-9:
                pads = dict(left=tb.x0-x0, right=(x0+w)-tb.x1, top=(y0+h)-tb.y1, bottom=tb.y0-y0)
                if min(pads.values()) < 0.02:
                    issues.append([b["head"], t.get_text()[:36], {k:round(v,3) for k,v in pads.items()}])
print(json.dumps(dict(fig_in=[round(W,3),round(H,3)], used_right=round(used_right,3),
  right_margin=round(W-used_right,3), wrap=wrap, colw=[round(c["w"],3) for c in cols],
  colh=[round(c["h"],3) for c in cols], tight=issues), indent=1))
