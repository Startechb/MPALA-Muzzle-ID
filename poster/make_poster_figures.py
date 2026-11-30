import json, sys, numpy as np, pandas as pd, matplotlib, cv2
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib import font_manager as fm
from PIL import Image
R = "/home/claude/results/MPALA_project"; sys.path.insert(0, R + "/code")
from muzzle_preprocess import load_rgb, enhance, letterbox_square, crop_with_padding

for f in ["/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
          "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", "/usr/share/fonts/opentype/inter/Inter-Italic.otf"]:
    try: fm.fontManager.addfont(f)
    except Exception as e: print(e)
NAVY, BLUE, TEAL, GREEN, LGREEN, LIGHT, INK, MUTED, GRID = "#0b2a55", "#1f5fa8", "#3fb6c6", "#3e9a45", "#e3f1df", "#eaf3fd", "#14213d", "#5b6478", "#d9e3ef"
plt.rcParams.update({"font.family": "Inter", "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#b8c4d6", "savefig.dpi": 300})
S = 2.6  # output px per Canva px  -> slot W canva px => figsize W*S/300 in

def fig_for(w, h):
    return plt.figure(figsize=(w * S / 300, h * S / 300), dpi=300)

def table(ax, header, rows, widths, hl=None, fs=7.2, hfs=7.2, bold_first=False):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n = len(rows) + 1; rh = 1 / n; xs = np.concatenate([[0], np.cumsum(widths)]) / sum(widths)
    for j, h in enumerate(header):
        ax.add_patch(Rectangle((xs[j], 1 - rh), xs[j + 1] - xs[j], rh, fc=NAVY, ec="white", lw=1.2))
        ax.text((xs[j] + xs[j + 1]) / 2, 1 - rh / 2, h, ha="center", va="center", color="white", fontsize=hfs, fontweight="bold")
    for i, r in enumerate(rows):
        y = 1 - rh * (i + 2)
        fc = LGREEN if hl == i else ("white" if i % 2 == 0 else "#f3f7fc")
        for j, v in enumerate(r):
            ax.add_patch(Rectangle((xs[j], y), xs[j + 1] - xs[j], rh, fc=fc, ec=GRID, lw=0.8))
            bold = (hl == i) or (bold_first and j == 0)
            ax.text((xs[j] + xs[j + 1]) / 2 if j else xs[j] + 0.012, y + rh / 2, v, ha="center" if j else "left", va="center",
                    fontsize=fs, fontweight="bold" if bold else "normal", color=NAVY if hl == i else INK)

def clean(ax):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

man = pd.read_csv(f"{R}/manifest_splits.csv")
abl = pd.read_csv(f"{R}/ablation_results.csv")

# ---------------- 1. EDA ----------------
fig = fig_for(640, 300)
ax = fig.add_axes([0.075, 0.20, 0.50, 0.66])
cnt = man.groupby("animal_id").size()
bins = np.arange(4, cnt.max() + 4, 3)
ax.hist(cnt, bins=bins, color=BLUE, edgecolor="white", lw=0.8)
ax.axvline(cnt.median(), color=GREEN, lw=1.6, ls="--")
ax.text(cnt.median() + 1, ax.get_ylim()[1] * 0.92, f"median {int(cnt.median())}", color=GREEN, fontsize=7, fontweight="bold")
ax.set_xlabel("photos per cow", fontsize=7); ax.set_ylabel("number of cows", fontsize=7)
ax.tick_params(labelsize=6.5); clean(ax)
ax.set_title(f"Photos per cow (242 cows, range {cnt.min()}–{cnt.max()})", fontsize=7.8, loc="left", fontweight="bold", color=NAVY)
ax2 = fig.add_axes([0.66, 0.20, 0.32, 0.66])
labs = ["Annotated", "Null\nremoved", "Usable"]; vals = [4994, 558, 4428]
b = ax2.bar(labs, vals, color=[BLUE, "#9aa8bd", GREEN], width=0.62)
for r, v in zip(b, vals): ax2.text(r.get_x() + r.get_width() / 2, v + 70, f"{v:,}", ha="center", fontsize=7, fontweight="bold", color=INK)
ax2.set_ylim(0, 5600); ax2.tick_params(labelsize=6.3); clean(ax2)
ax2.set_title("Quality filtering (photos)", fontsize=7.8, loc="left", fontweight="bold", color=NAVY)
fig.savefig("p_eda.png", facecolor="white"); plt.close()

# ---------------- 2. Method flow with real images ----------------
f = "sample_02.jpg"; info = json.load(open(f"/home/claude/results/info_{f}.json")); emb = np.load(f"/home/claude/results/emb_{f}.npy")
rgb = load_rgb(f"{R}/demo/samples/{f}"); h, w = rgb.shape[:2]; s = 1600 / max(h, w)
if s < 1: rgb = cv2.resize(rgb, (int(w * s), int(h * s)))
bx = [int(v) for v in info["box"]]; ann = rgb.copy(); cv2.rectangle(ann, (bx[0], bx[1]), (bx[2], bx[3]), (62, 154, 69), max(8, ann.shape[1] // 70))
raw_crop = letterbox_square(crop_with_padding(rgb, info["box"], 0.1), 300)
enh = letterbox_square(enhance(crop_with_padding(rgb, info["box"], 0.1)), 300)
best_id, best_sim, thumb = info["top3"][0]; match = load_rgb(f"{R}/demo/{thumb}")
W, H = 1040, 250
fig = fig_for(W, H)
n = 5; pw = 0.155; gap = (1 - n * pw) / (n - 1 + 0.0001)
caps = ["① Photo + YOLOv5\nmuzzle box", "② 10% padded crop\n300×300 letterbox", "③ CLAHE + unsharp\nmask (ridges pop)",
        "④ 128-d embedding\n(L2-normalised)", f"⑤ Cosine match → cow {best_id}\nsim {best_sim:.2f}  (correct)"]
imgs = [ann, raw_crop, enh, None, match]
for i in range(n):
    x = i * (pw + gap)
    ax = fig.add_axes([x, 0.24, pw, 0.75])
    if imgs[i] is None:
        e = (emb - emb.min()) / (emb.max() - emb.min()); ax.imshow(e.reshape(8, 16), cmap="Blues")
    else:
        ax.imshow(imgs[i])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(GREEN if i == 4 else "#b8c4d6"); sp.set_linewidth(2 if i == 4 else 0.8)
    fig.text(x + pw / 2, 0.01, caps[i], ha="center", va="bottom", fontsize=7, color=NAVY if i < 4 else GREEN, fontweight="bold")
    if i < n - 1: fig.text(x + pw + gap / 2, 0.62, "➜", ha="center", va="center", fontsize=14, color=BLUE, fontfamily="DejaVu Sans")
fig.savefig("p_method.png", facecolor="white"); plt.close()

# ---------------- 3. Data split table ----------------
fig = fig_for(300, 190); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
table(ax, ["Set", "Cows", "Photos"], [["Train", "170", "3,169"], ["Validation", "36", "556"], ["Test (unseen)", "36", "703"], ["Total", "242", "4,428"]],
      [1.4, 1, 1], hl=3, fs=7.4, hfs=7.6)
fig.savefig("p_split.png", facecolor="white"); plt.close()

# ---------------- 4. Detector table + crops ----------------
det = pd.read_csv(f"{R}/detection_report.csv").set_index("split").loc[["train", "val", "test"]]
fig = fig_for(420, 175); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
rows = [[n_, f"{r.yolo_detected*100:.1f}%", f"{r.mean_iou:.3f}", f"{r.iou_above_0_5*100:.1f}%"] for n_, r in zip(["Train", "Validation", "Test"], det.itertuples())]
table(ax, ["Split", "Detected", "Mean IoU", "IoU ≥ 0.5"], rows, [1.3, 1, 1, 1], hl=2, fs=7.4, hfs=7.4)
fig.savefig("p_det_table.png", facecolor="white"); plt.close()
im = Image.open(f"{R}/figures/yolo_roi_crop_samples.png"); im.save("p_det_samples.png")

# ---------------- 5. Recognition table ----------------
names = ["E1  ResNet50 + CE (baseline)", "E2  ResNet50 + weighted CE", "E3  ResNet50 + WCE + heavy aug.",
         "E5  ResNet50 + WCE + triplet", "E6  VGG16-BN + WCE + triplet"]
rows = []
for nm, r in zip(names, abl.itertuples()):
    rows.append([nm, f"{r.val_rank1*100:.1f}%", f"{r.test_rank1_3shot*100:.1f}%", f"{r.test_rank5*100:.1f}%", f"{r.test_auc:.3f}", f"{r.test_eer*100:.1f}%", f"{r.params_M:.1f}M"])
fig = fig_for(720, 250); ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
table(ax, ["Experiment", "Val R-1", "Test R-1", "Test R-5", "ROC-AUC", "EER", "Params"], rows, [3.3, 1, 1, 1, 1, 0.9, 0.9], hl=4, fs=7.2, hfs=7.2)
fig.savefig("p_recog.png", facecolor="white"); plt.close()

# ---------------- 6. t-SNE (best model only, clean) ----------------
im = Image.open(f"{R}/figures/tsne_baseline_vs_best.png"); Wt, Ht = im.size
both = im.crop((0, int(Ht * 0.07), int(Wt * 0.935), Ht)); both.save("p_tsne.png")

# ---------------- 7. Enrolment bars + JPEG ----------------
fig = fig_for(640, 230)
ax = fig.add_axes([0.08, 0.17, 0.36, 0.68])
e6 = abl.iloc[4]; vals = [e6.test_rank1_1shot * 100, e6.test_rank1_3shot * 100, e6.test_rank1_5shot * 100]
e1 = abl.iloc[0]; v1 = [e1.test_rank1_1shot * 100, e1.test_rank1_3shot * 100, e1.test_rank1_5shot * 100]
x = np.arange(3); bw = 0.38
ax.bar(x - bw / 2, v1, bw, color="#9aa8bd", label="E1 baseline")
bb = ax.bar(x + bw / 2, vals, bw, color=[BLUE, TEAL, GREEN], label="E6 best")
for r, v in zip(bb, vals): ax.text(r.get_x() + r.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=6.6, fontweight="bold")
for i, v in enumerate(v1): ax.text(i - bw / 2, v + 2, f"{v:.0f}", ha="center", fontsize=5.8, color=MUTED)
ax.set_xticks(x); ax.set_xticklabels(["1 photo", "3 photos", "5 photos"], fontsize=6.6); ax.set_ylim(0, 100)
ax.set_ylabel("Rank-1 (%)", fontsize=6.6); ax.tick_params(axis="y", labelsize=6); clean(ax)
ax.legend(fontsize=5.6, frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.02))
ax.set_title("Enrolment photos per new cow", fontsize=7.6, loc="left", fontweight="bold", color=NAVY, pad=10)
axt = fig.add_axes([0.52, 0.17, 0.47, 0.62])
jp = pd.read_csv(f"{R}/jpeg_robustness.csv")
table(axt, ["JPEG quality", "Mean size", "Detected", "Rank-1"],
      [[f"{int(r.jpeg_quality)}%", f"{r.mean_photo_KB:.0f} KB", f"{r.muzzle_detected*100:.1f}%", f"{r.rank1_accuracy*100:.1f}%"] for r in jp.itertuples()],
      [1.1, 1, 1, 0.9], fs=6.8, hfs=6.8)
fig.text(0.52, 0.85, "JPEG compression through full pipeline", fontsize=7.6, fontweight="bold", color=NAVY)
fig.savefig("p_enrol_jpeg.png", facecolor="white"); plt.close()

# ---------------- 8. Latency ----------------
lt = pd.read_csv(f"{R}/latency_cpu_vs_gpu.csv").set_index("device")
fig = fig_for(330, 230); ax = fig.add_axes([0.2, 0.15, 0.76, 0.72])
devs = ["CPU", "CUDA"]; yolo = [lt.loc[d, "yolo_detection_ms"] for d in devs]; embm = [lt.loc[d, "embedding_model_ms"] for d in devs]
tot = [lt.loc[d, "end_to_end_ms"] for d in devs]; other = [t - y - e for t, y, e in zip(tot, yolo, embm)]
ax.bar(devs, yolo, 0.55, color=TEAL, label="YOLO detect")
ax.bar(devs, embm, 0.55, bottom=yolo, color=BLUE, label="Embedding")
ax.bar(devs, other, 0.55, bottom=np.add(yolo, embm), color="#9aa8bd", label="Crop/prep")
for i, t in enumerate(tot): ax.text(i, t + 12, f"{t:.0f} ms", ha="center", fontsize=7, fontweight="bold")
ax.set_ylim(0, 650); ax.set_ylabel("ms per photo", fontsize=6.6); ax.tick_params(labelsize=6.4); clean(ax)
ax.legend(fontsize=5.6, frameon=False, loc="upper right")
ax.set_title("End-to-end latency", fontsize=7.6, loc="left", fontweight="bold", color=NAVY)
fig.savefig("p_latency.png", facecolor="white"); plt.close()

# ---------------- 9. Demo strip: query -> top match (correct) + unknown ----------------
ret = Image.open(f"{R}/figures/retrieval_examples.png"); Wr, Hr = ret.size
row = ret.crop((0, int(Hr * 0.352), Wr, int(Hr * 0.508)))  # M116 correct row
row.save("p_demo_row.png")
print("done")
