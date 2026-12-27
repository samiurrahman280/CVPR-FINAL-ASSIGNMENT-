"""Builds DeepWeeds_E6b_detection.ipynb: python3 build_e6_detection.py out.ipynb"""
import nbformat as nf, sys
import build_e6_networks as base
SETUP, DATA = base.SETUP, base.DATA
C = []
def md(s): C.append(nf.v4.new_markdown_cell(s.strip()))
def code(s, tag):
    c = nf.v4.new_code_cell(s.strip()); c.metadata['tags'] = [tag]; C.append(c)
md('''
# DeepWeeds E6b: finding the weed (object detection)

E1 to E5 name the weed in a photo. A sprayer must also know **where** it is. This notebook covers the two object detection lectures, using the 240 photos with weed boxes from E3.

| Part | Lecture topic | What is done here |
|---|---|---|
| 1 | Bounding boxes, IoU, NMS | Both box formats, IoU and NMS written by hand and checked |
| 2 | Sliding window, anchors | How many windows and anchors one photo needs |
| 3 | Localisation, keypoints as regression | One box per photo from a frozen ResNet-50 (MSE and Smooth L1) |
| 4 | Precision, recall, AP | Written by hand, at IoU 0.5 and 0.5 to 0.95 |
| 5 | Two-stage and one-stage detectors | Faster R-CNN and YOLO11n trained on weed boxes |

**This is a small pilot.** There are 190 usable photos from 6 days. The boxes were drafted by AI and checked by a person. The detectors look for one class, "weed", because most species with boxes were photographed on a single day.
''')
md('## Setup and photos'); code(SETUP.replace("timm gdown", "timm gdown ultralytics"), 'setup'); code(DATA, 'data')
md('### Load the checked boxes\n`boxes.csv` is the file you already used for E3. Photos marked "full", where the weed fills everything, are left out because they have no useful box.')
code('''
bpath = next(p for p in (OUT / "boxes.csv", OUT / "boxes_checked.csv", Path("results/boxes_checked.csv"), Path("../results/boxes_checked.csv")) if p.exists())
boxes = pd.read_csv(bpath); boxes = boxes[boxes.status == "box"]; boxes["day"] = boxes.Filename.str[:8]
BOX = {f: torch.tensor(g[["x0", "y0", "x1", "y1"]].to_numpy(), dtype=torch.float32) for f, g in boxes.groupby("Filename")}
info = boxes.groupby("Filename").agg(Species=("Species", "first"), day=("day", "first"), n=("x0", "size")).reset_index()
print(len(info), "photos,", len(boxes), "boxes"); info.groupby(["day", "Species"]).size().rename("photos").reset_index()
''', 'boxes')

md('## Part 1. Boxes, IoU and NMS by hand')
code('''
def to_centre(b): return torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
def to_corner(c): return torch.stack([c[:, 0] - c[:, 2] / 2, c[:, 1] - c[:, 3] / 2, c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2], 1)
def iou(a, b):
    """IoU of every box in a with every box in b (corner form)."""
    lt, rb = torch.maximum(a[:, None, :2], b[None, :, :2]), torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(2); area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter)
def nms(b, score, thr=0.5):
    order, keep = score.argsort(descending=True).tolist(), []
    while order:
        k = order.pop(0); keep.append(k); order = [j for j in order if iou(b[k:k + 1], b[j:j + 1]).item() <= thr]
    return keep
import torchvision.ops as ops
allb = torch.cat(list(BOX.values())); assert torch.allclose(to_corner(to_centre(allb)), allb) and torch.allclose(iou(allb, allb), ops.box_iou(allb, allb))
T = lambda *v: torch.tensor([v], dtype=torch.float32)
print("lecture examples:", [round(iou(a, b).item(), 2) for a, b in ((T(2, 2, 6, 6), T(3, 2, 7, 6)), (T(1, 1, 5, 5), T(3, 1, 7, 5)), (T(0, 0, 4, 4), T(2, 2, 6, 6)), (T(2, 2, 8, 8), T(4, 4, 10, 10)))])
seed(0); f0 = info.sort_values("n").Filename.iloc[-1]; t = BOX[f0]; noisy = (t.repeat_interleave(5, 0) + 5 * torch.randn(5 * len(t), 4)).clamp(0, 256); sc = torch.rand(len(noisy))
mine = nms(noisy, sc); assert mine == ops.nms(noisy, sc, 0.5).tolist(); print(f"NMS: {len(noisy)} overlapping boxes on {len(t)} weeds -> {len(mine)} left (same as torchvision)")
''', 'iou')

md('## Part 2. Why not slide a window? Windows against anchors')
code('''
from torchvision.models.detection.anchor_utils import AnchorGenerator, DefaultBoxGenerator
from torchvision.models.detection.image_list import ImageList
W = 256; windows = sum(((W - s) // 16 + 1) ** 2 for s in (48, 64, 96, 128, 160, 192)) * 3
grid = AnchorGenerator(((32, 64, 128),), ((0.5, 1.0, 2.0),))(ImageList(torch.zeros(1, 3, 256, 256), [(256, 256)]), [torch.zeros(1, 1, 16, 16)])[0]
ssd = DefaultBoxGenerator([[2], [2, 3], [2, 3], [2, 3], [2], [2]])(ImageList(torch.zeros(1, 3, 300, 300), [(300, 300)]), [torch.zeros(1, 1, k, k) for k in (38, 19, 10, 5, 3, 1)])[0]
best = iou(grid, allb).max(0).values; share = np.mean([(iou(grid, b).max(1).values < .5).float().mean().item() for b in BOX.values()])
res = timm.create_model("resnet50.tv_in1k", pretrained=True).to(DEVICE).eval()
with torch.no_grad():
    x = torch.rand(16, 3, 224, 224).to(DEVICE); res(x); t = time.time(); res(x); ms = 1000 * (time.time() - t) / 16
print(f"sliding window on one 256 x 256 photo: {windows:,} crops x {ms:.0f} ms = {windows * ms / 1000:.0f} s with ResNet-50 on this machine")
print(f"anchors on a 16 x 16 grid, 9 shapes: {len(grid):,} in one pass | SSD300 default boxes over 6 grids: {len(ssd):,}")
print(f"{100 * (best >= .5).float().mean():.0f}% of the weed boxes have an anchor with IoU of at least 0.5; {100 * share:.1f}% of anchors are background")
p = torch.tensor([.95, .6, .1]); print("cross-entropy for p =", p.tolist(), (-p.log()).numpy().round(3), "| focal loss, gamma 2:", (-(1 - p) ** 2 * p.log()).numpy().round(3))
''', 'anchors')

md('''
## Splits
- **Mixed days:** photos are mixed at random, so test photos share days with training photos.
- **New days:** the test photos come from 20170130 and 20171121 (Lantana and Siam weed). Both the days and these species are new to the detector.

The same split is used for every method below.
''')
code('''
NEW = {"20170130", "20171121"}; is_new = info.day.isin(NEW); n_test = int(is_new.sum()); order = np.random.RandomState(0).permutation(len(info))
SPLIT = {"mixed days": (info.iloc[order[n_test:]], info.iloc[order[:n_test]]), "new days": (info[~is_new], info[is_new])}
IMGS = {f: Image.open(PATHS[f]).convert("RGB") for f in info.Filename}
{k: (len(a), len(b)) for k, (a, b) in SPLIT.items()}
''', 'splits')

md('''
## Part 3. Localisation as regression: one box per photo
As in keypoint detection, the network outputs coordinates and is trained with mean squared error, here the two corners of the area that holds all weeds, divided by 256. The backbone is frozen ResNet-50. Its 7 x 7 map is kept instead of averaged, because averaging removes position. The simple rival always answers the average training box.
''')
code('''
norm = lambda ims: (torch.stack([torch.from_numpy(np.array(i.resize((224, 224)))).permute(2, 0, 1) for i in ims]).float() / 255 - torch.tensor([.485, .456, .406]).view(3, 1, 1)) / torch.tensor([.229, .224, .225]).view(3, 1, 1)
with torch.no_grad(): FEAT = dict(zip(IMGS, torch.cat([res.forward_features(norm(list(IMGS.values())[i:i + 32]).to(DEVICE)).cpu() for i in range(0, len(IMGS), 32)])))
AREA = {f: torch.cat([b[:, :2].min(0).values, b[:, 2:].max(0).values]) / 256 for f, b in BOX.items()}
rows = []
for split, (tr, te) in SPLIT.items():
    A, B = [torch.stack([FEAT[f] for f in t.Filename]) for t in (tr, te)]; ya, yb = [torch.stack([AREA[f] for f in t.Filename]) for t in (tr, te)]
    pair = lambda p: ops.box_iou(p, yb).diag()
    rows.append(dict(split=split, method="Average training box", mean_iou=pair(ya.mean(0).expand_as(yb)).mean().item(), share_iou_50=(pair(ya.mean(0).expand_as(yb)) >= .5).float().mean().item()))
    for lname, lf in (("MSE", F.mse_loss), ("Smooth L1", lambda a, b: F.smooth_l1_loss(a, b, beta=.1))):
        ious = []
        for s in (0, 1, 2):
            seed(s); net = nn.Sequential(nn.Conv2d(2048, 32, 1), nn.ReLU(), nn.Flatten(), nn.Dropout(.3), nn.Linear(32 * 49, 256), nn.ReLU(), nn.Linear(256, 4)).to(DEVICE); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            for ep in range(25):
                net.train()
                for i in torch.randperm(len(A)).split(16): loss = lf(net(A[i].to(DEVICE)), ya[i].to(DEVICE)); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): ious.append(pair(net(B.to(DEVICE)).cpu()))
        ious = torch.stack(ious); rows.append(dict(split=split, method=f"ResNet-50 regression, {lname}", mean_iou=ious.mean().item(), share_iou_50=(ious >= .5).float().mean().item()))
loc = pd.DataFrame(rows).round(3); loc.to_csv(OUT / "e6_localisation.csv", index=False); loc
''', 'localise')

md('## Part 4. How a detector is scored\nA prediction is right (TP) if its IoU with a weed box that is still free is high enough. Otherwise it is a false positive. AP is the area under the precision-recall curve. With one class, mAP equals AP.')
code('''
def average_precision(preds, files, thr=0.5):
    """preds: {file: (boxes, scores)}. Returns AP and the precision and recall lists."""
    items = sorted(((s.item(), f, b) for f in files for b, s in zip(*preds[f])), key=lambda v: -v[0]); used = {f: set() for f in files}; tp = []
    for s, f, b in items:
        o = iou(b[None], BOX[f])[0]
        for j in used[f]: o[j] = -1
        j = int(o.argmax()); hit = o[j].item() >= thr; tp.append(hit)
        if hit: used[f].add(j)
    tp = np.array(tp, dtype=float); total = sum(len(BOX[f]) for f in files)
    if not len(tp): return 0.0, np.zeros(1), np.zeros(1)
    rec, pre = tp.cumsum() / total, tp.cumsum() / np.arange(1, len(tp) + 1)
    env = np.maximum.accumulate(pre[::-1])[::-1]; pts = np.linspace(0, 1, 101); at = np.searchsorted(rec, pts)       # 101 points, as COCO does
    return float(np.mean([env[i] if i < len(env) else 0 for i in at])), pre, rec
def score(preds, files, conf=.5):
    kept = {f: (b[s >= conf], s[s >= conf]) for f, (b, s) in preds.items()}; _, p, r = average_precision(kept, files)
    return dict(precision=p[-1], recall=r[-1], AP50=average_precision(preds, files)[0], AP50_95=np.mean([average_precision(preds, files, t)[0] for t in np.arange(.5, .96, .05)]))
f = [info.Filename[0]]; print("perfect boxes give AP", average_precision({f[0]: (BOX[f[0]], torch.ones(len(BOX[f[0]])))}, f)[0])
''', 'metric')

md('''
## Part 5. Two detectors
- **Faster R-CNN (two-stage):** a region proposal network suggests areas, then a second stage checks them. The backbone is ResNet-18 trained on ImageNet; the rest starts from zero.
- **YOLO11n (one-stage):** predicts all boxes in one pass. All its layers were first trained on COCO, so it has a head start. This is a test of two ready tools, **not** a fair contest between the two families.
''')
code('''
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models import resnet18
import torchvision.transforms.functional as TF
def make_frcnn():
    b = resnet18(weights=None, norm_layer=ops.FrozenBatchNorm2d); sd = timm.create_model("resnet18.tv_in1k", pretrained=True).state_dict(); b.load_state_dict({k: v for k, v in sd.items() if "num_batches" not in k})
    anchors = AnchorGenerator(((32, 45), (64, 90), (128, 180), (200, 240)), ((0.5, 1.0, 2.0),) * 4)          # boxes are large, so the finest grid is left out
    pool = ops.MultiScaleRoIAlign(["0", "1", "2"], output_size=7, sampling_ratio=2)
    return FasterRCNN(_resnet_fpn_extractor(b, 3, returned_layers=[2, 3, 4]), num_classes=2, min_size=256, max_size=256, rpn_anchor_generator=anchors, box_roi_pool=pool,
                      rpn_pre_nms_top_n_train=500, rpn_post_nms_top_n_train=300, rpn_post_nms_top_n_test=200, box_batch_size_per_image=64).to(DEVICE)
def flip(im, b): w = b.clone(); w[:, [0, 2]] = 256 - b[:, [2, 0]]; return im.flip(2), w
RAWT = {f: TF.to_tensor(i) for f, i in IMGS.items()}
def train_frcnn(files, epochs=12, bs=8):
    seed(0); m = make_frcnn(); opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], 2e-4, weight_decay=.01); steps = epochs * -(-len(files) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=steps); log = []
    for ep in range(epochs):
        m.train(); tot = {}
        for idx in np.array_split(np.random.permutation(len(files)), -(-len(files) // bs)):
            xs, ts = [], []
            for i in idx:
                im, b = RAWT[files[i]], BOX[files[i]]
                if random.random() < .5: im, b = flip(im, b)
                xs.append(im.to(DEVICE)); ts.append(dict(boxes=b.to(DEVICE), labels=torch.ones(len(b), dtype=torch.int64, device=DEVICE)))
            L = m(xs, ts); loss = sum(L.values()); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step(); sch.step()
            for k, v in L.items(): tot[k] = tot.get(k, 0) + v.item()
        log.append(tot)
    return m.eval(), pd.DataFrame(log)
@torch.no_grad()
def run_frcnn(m, files):
    out, t = {}, time.time()
    for f in files: o = m([RAWT[f].to(DEVICE)])[0]; out[f] = (o["boxes"].cpu(), o["scores"].cpu())
    return out, 1000 * (time.time() - t) / len(files)

from ultralytics import YOLO, settings
settings.update({"sync": False})
def train_yolo(name, tr, te, epochs=25):
    root = WORK / ("yolo_" + name.replace(" ", "_"))
    for part, t in (("train", tr), ("val", te)):
        for d in ("images", "labels"): (root / d / part).mkdir(parents=True, exist_ok=True)
        for f in t.Filename:
            IMGS[f].save(root / "images" / part / f, quality=95); c = to_centre(BOX[f]) / 256
            (root / "labels" / part / f.replace(".jpg", ".txt")).write_text("\\n".join("0 " + " ".join(f"{v:.5f}" for v in r) for r in c.tolist()))
    (root / "data.yaml").write_text(f"path: {root.resolve()}\\ntrain: images/train\\nval: images/val\\nnames: {{0: weed}}\\n")
    m = YOLO("yolo11n.pt")          # fixed number of epochs and the last weights, so the test photos never choose the model
    m.train(data=str(root / "data.yaml"), epochs=epochs, imgsz=256, batch=16, seed=0, val=False, plots=False, verbose=False, workers=0, device=0 if DEVICE == "cuda" else "cpu", project=str((WORK / "runs").resolve()), name=name.replace(" ", "_"), exist_ok=True)
    return YOLO(WORK / "runs" / name.replace(" ", "_") / "weights" / "last.pt")
def run_yolo(m, files):
    out = {}; m.predict(IMGS[files[0]], imgsz=256, verbose=False); t = time.time()
    for f in files: r = m.predict(IMGS[f], imgsz=256, conf=.001, iou=.5, verbose=False)[0].boxes; out[f] = (r.xyxy.cpu(), r.conf.cpu())
    return out, 1000 * (time.time() - t) / len(files)
print("ready")
''', 'detectors')
code('''
rows, PRED = [], {}
for split, (tr, te) in SPLIT.items():
    files = te.Filename.tolist(); t = time.time(); m, log = train_frcnn(tr.Filename.tolist()); mins = (time.time() - t) / 60
    if split == "mixed days": losses = log
    PRED[split, "Faster R-CNN"], ms = run_frcnn(m, files); rows.append(dict(split=split, detector="Faster R-CNN", **score(PRED[split, "Faster R-CNN"], files), ms_per_photo=ms, train_minutes=mins)); print(rows[-1])
    t = time.time(); y = train_yolo(split, tr, te); mins = (time.time() - t) / 60
    PRED[split, "YOLO11n"], ms = run_yolo(y, files); rows.append(dict(split=split, detector="YOLO11n", **score(PRED[split, "YOLO11n"], files), ms_per_photo=ms, train_minutes=mins)); print(rows[-1])
det = pd.DataFrame(rows).round(3); det.to_csv(OUT / "e6_detection.csv", index=False)
print("Faster R-CNN losses, first and last epoch (sums):"); display(losses.iloc[[0, -1]].round(2)); det
''', 'traindet')
code('''
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, split in zip(axes, SPLIT):
    for d, c in (("Faster R-CNN", GREEN), ("YOLO11n", ORANGE)):
        ap, p, r = average_precision(PRED[split, d], SPLIT[split][1].Filename.tolist()); ax.plot(r, p, color=c, label=f"{d}, AP {100 * ap:.0f}%")
    ax.set(title=f"Test photos from {split}", xlabel="Recall", xlim=(0, 1), ylim=(0, 1.02)); ax.legend(frameon=False, loc="lower left")
axes[0].set_ylabel("Precision"); plt.tight_layout(); plt.savefig(OUT / "e6_detection_pr.png", dpi=160); plt.show()

import matplotlib.patches as pt
pick = SPLIT["new days"][1].groupby("Species").head(3).sort_values("Species").Filename.tolist()       # the first three of each species, not hand-picked
fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for i, f in enumerate(pick):
    for r, d in enumerate(("Faster R-CNN", "YOLO11n")):
        ax = axes[r, i]; ax.imshow(IMGS[f]); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
        for b in BOX[f].tolist(): ax.add_patch(pt.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="white", lw=1.8, ls="--"))
        b, s = PRED["new days", d][f]
        for q, v in zip(b[s >= .5].tolist(), s[s >= .5].tolist()):
            ax.add_patch(pt.Rectangle(q[:2], q[2] - q[0], q[3] - q[1], fill=False, ec="#ff9d3c", lw=2)); ax.text(q[0] + 3, q[1] + 16, f"{v:.2f}", color="black", fontsize=8, bbox=dict(fc="#ff9d3c", ec="none", pad=1))
        if i == 0: ax.set_ylabel(d)
        if r == 0: ax.set_title(info.set_index("Filename").Species[f], fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "e6_detection_examples.png", dpi=160); plt.show()
''', 'figs')
md('''
## How to read this
- Dashed white boxes are the checked answers. Orange boxes are predictions with a score of at least 0.5.
- The test sets are small and come from few days, so differences of a few points mean little.
- A detector for real use needs more photos with boxes, from many days.

Dataset: Olsen et al. (2019), *DeepWeeds*, Scientific Reports 9, 2058. CC BY 4.0.
''')
nb = nf.v4.new_notebook(cells=C); nb.metadata.update({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
nf.validate(nb); nf.write(nb, sys.argv[1])
