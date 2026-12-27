import nbformat as nf, sys
C=[]
def md(s): C.append(nf.v4.new_markdown_cell(s.strip()))
def code(s,tag): 
    c=nf.v4.new_code_cell(s.strip()); c.metadata['tags']=[tag]; C.append(c)

md('''
# DeepWeeds: do weed classifiers work on a new day?

This notebook runs the first two experiments of the project.

| Experiment | Training and testing photos | What it tells you |
|---|---|---|
| **E1, random split** | Mixed at random, as most papers do | The usual (possibly too high) score |
| **E2, new-day split** | No photo day appears in both | The score on days the model has never seen |

Four models (DINOv2 ViT-S/14, ConvNeXt-Tiny, ResNet-50, EfficientNet-B0) x 2 splits x 3 repeats = **24 training runs**.

**How to use it**
1. Turn on a GPU. Colab: *Runtime > Change runtime type > T4 GPU*. Kaggle: *Settings > Accelerator > GPU T4*, and switch *Internet* on.
2. Run the cells from top to bottom, one at a time.
3. If the session disconnects, run everything again from the top. Finished runs are saved and skipped.
''')

md('## Step 1. Check the GPU and choose where results are saved\nColab will ask for permission to use your Google Drive. Results go in a folder called `deepweeds_results`.')
code('''
%pip install -q timm gdown
import os, sys, time, json, random, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, timm, sklearn
from PIL import Image

ON_KAGGLE = Path("/kaggle/working").exists()
ON_COLAB = "google.colab" in sys.modules or Path("/content").exists()
if ON_KAGGLE:
    WORK, OUT = Path("/kaggle/temp"), Path("/kaggle/working/deepweeds_results")
elif ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK, OUT = Path("/content/work"), Path("/content/drive/MyDrive/deepweeds_results")
else:
    WORK, OUT = Path("work"), Path("deepweeds_results")
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("GPU:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "NONE - turn on the GPU before you continue")
print("torch", torch.__version__, "| timm", timm.__version__, "| results in", OUT)
''','setup')

md('''
## Step 2. Download DeepWeeds (468 MB)
The photos come from the authors' Google Drive link on [their GitHub page](https://github.com/AlexOlsen/DeepWeeds).

If the download fails with a "quota" message, open [images.zip](https://drive.google.com/file/d/1xnK3B6K6KekDI55vwJ0vnc2IGoDga9cj) in your browser, choose *Add shortcut to Drive* or download it, put `images.zip` in your `deepweeds_results` folder, and run this cell again.
''')
code('''
LABELS_URL = "https://raw.githubusercontent.com/AlexOlsen/DeepWeeds/master/labels/labels.csv"
IMAGES_ID = "1xnK3B6K6KekDI55vwJ0vnc2IGoDga9cj"

labels = pd.read_csv(LABELS_URL)
img_root = WORK / "images"
if len(list(img_root.rglob("*.jpg"))) < len(labels):
    zpath = OUT / "images.zip"                     # a copy you uploaded yourself, if there is one
    if not zpath.exists():
        import gdown
        zpath = WORK / "images.zip"
        gdown.download(id=IMAGES_ID, output=str(zpath), quiet=False)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(img_root)

PATHS = {p.name: str(p) for p in img_root.rglob("*.jpg")}
missing = [f for f in labels.Filename if f not in PATHS]
assert not missing, f"{len(missing)} photos are missing, for example {missing[:3]}. Run this cell again."
print(len(labels), "photos ready")
labels.Species.value_counts()
''','data')

md('''
## Step 3. Build the splits
- **New-day split:** whole days go to testing. The three lists of test days below are the ones from your proposal.
- **Random split:** has exactly the same number of photos per class as the new-day split, so a lower score can't be blamed on less training data.
- **Validation:** about 10% of the training photos, taken in blocks of time. It is used only to choose the best epoch.
- **Negative** (no target weed) is capped at 1,000 training and 300 test photos, so it doesn't dominate.
- **Box photos:** 240 photos (30 per species) are chosen now and kept in *every* test set. You will draw boxes on them for the background test (E3), so the models never have to be retrained.
''')
code('''
TEST_DAYS = {
 1: "20170127 20170130 20170207 20170217 20170404 20170405 20170521 20170707 20170711 20170715 20170729 20170913 20171102 20171121 20171122 20171212 20171219 20180105 20180322",
 2: "20161207 20170126 20170128 20170129 20170130 20170217 20170501 20170521 20170522 20170610 20170718 20170729 20170804 20170913 20171102 20171121 20171122 20171205 20180112 20180322",
 3: "20170126 20170127 20170130 20170207 20170217 20170304 20170315 20170410 20170610 20170721 20170728 20170913 20171102 20171121 20171122 20171201 20171218 20171220 20180125",
}
TEST_DAYS = {k: set(v.split()) for k, v in TEST_DAYS.items()}
NEG_TRAIN, NEG_TEST, VAL_FRACTION, VAL_BLOCKS = 1000, 300, 0.10, 5

df = labels.sort_values("Filename").reset_index(drop=True)
df["day"] = df.Filename.str[:8]
df["time"] = pd.to_datetime(df.Filename.str[:15], format="%Y%m%d-%H%M%S")
CLASSES = df.drop_duplicates("Label").sort_values("Label").Species.tolist()

# 240 photos for the background test: always test photos, in every split
always_test = df[df.day.isin(set.intersection(*TEST_DAYS.values())) & (df.Species != "Negative")]
rng = np.random.RandomState(0)
BOX = set()
for lab in range(8):
    names = always_test[always_test.Label == lab].Filename.to_numpy()
    BOX |= set(rng.choice(names, 30, replace=False))

def add_validation(train, rng):
    """Move about 10% of each class to validation, as blocks of photos taken one after another."""
    val = []
    for lab, g in train.groupby("Label"):
        idx = g.sort_values("Filename").index.to_numpy()
        size = max(1, round(len(idx) * VAL_FRACTION / VAL_BLOCKS))
        blocks = [idx[i:i + size] for i in range(0, len(idx) - size + 1, size)]
        for b in rng.choice(len(blocks), VAL_BLOCKS, replace=False):
            val.extend(blocks[b])
    return train.drop(index=val), train.loc[val]

def make_split(kind, rep):
    rng = np.random.RandomState(100 + rep)
    is_test = df.day.isin(TEST_DAYS[rep])
    train, test = [], []
    for lab, g in df.groupby("Label"):
        tr, te = g[~is_test[g.index]], g[is_test[g.index]]
        n_tr, n_te = len(tr), len(te)
        if lab == 8:
            n_tr, n_te = min(n_tr, NEG_TRAIN), min(n_te, NEG_TEST)
        if kind == "newday":
            tr, te = tr.loc[rng.permutation(tr.index)[:n_tr]], te.loc[rng.permutation(te.index)[:n_te]]
        else:
            fixed = g[g.Filename.isin(BOX)].index.to_numpy()
            rest = rng.permutation(g.index.difference(fixed))
            k = n_te - len(fixed)
            te, tr = g.loc[np.r_[fixed, rest[:k]]], g.loc[rest[k:k + n_tr]]
        train.append(tr); test.append(te)
    train, val = add_validation(pd.concat(train), rng)
    return {"train": train, "val": val, "test": pd.concat(test)}

SPLITS = {(kind, rep): make_split(kind, rep) for rep in (1, 2, 3) for kind in ("random", "newday")}

def share_within(test, train, seconds=30):
    """Percent of test photos with a training photo taken within `seconds`."""
    t = np.sort(train.time.astype("datetime64[s]").astype("int64").to_numpy())
    x = test.time.astype("datetime64[s]").astype("int64").to_numpy()
    i = np.searchsorted(t, x)
    gap = np.minimum(np.abs(x - t[np.clip(i - 1, 0, len(t) - 1)]), np.abs(t[np.clip(i, 0, len(t) - 1)] - x))
    return 100 * (gap <= seconds).mean()

rows = []
for (kind, rep), s in SPLITS.items():
    names = {k: set(v.Filename) for k, v in s.items()}
    assert not (names["train"] & names["test"]) and not (names["train"] & names["val"]) and not (names["val"] & names["test"])
    assert BOX <= names["test"]
    seen = pd.concat([s["train"], s["val"]])
    if kind == "newday":
        assert not set(seen.day) & set(s["test"].day), "a day is shared between training and testing"
    for part in ("train", "val", "test"):   # both split types must have equal class counts
        assert (s[part].Label.value_counts().sort_index() == SPLITS["newday", rep][part].Label.value_counts().sort_index()).all()
    rows.append(dict(split=kind, repeat=rep, train=len(s["train"]), val=len(s["val"]), test=len(s["test"]),
                     test_photos_within_30s_of_training=f"{share_within(s['test'], seen):.0f}%"))
    pd.concat([v.assign(part=k) for k, v in s.items()])[["Filename", "Label", "Species", "part"]].to_csv(OUT / f"split_{kind}_{rep}.csv", index=False)
df[df.Filename.isin(BOX)][["Filename", "Species"]].to_csv(OUT / "box_photos_240.csv", index=False)
print("All split checks passed")
pd.DataFrame(rows)
''','splits')

md('### Look at a few photos\nOne test photo per class.')
code('''
fig, axes = plt.subplots(1, 9, figsize=(18, 2.6))
for ax, (lab, g) in zip(axes, SPLITS["newday", 1]["test"].groupby("Label")):
    ax.imshow(Image.open(PATHS[g.Filename.iloc[0]])); ax.set_title(CLASSES[lab], fontsize=10); ax.axis("off")
plt.tight_layout(); plt.show()
''','look')

md('''
## Step 4. Models and training code
Every model gets the same 224 x 224 input, the same augmentation and the same two stages:
1. **Stage 1 (2 epochs):** train only the new last layer. The pretrained part is frozen.
2. **Stage 2 (8 epochs):** train the whole network slowly, and keep the epoch with the best validation macro-F1.

The only setting that differs is the stage 2 learning rate. DINOv2 gets a smaller one because transformers are usually fine-tuned more gently than CNNs. Say this in your report.
''')
code('''
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

MODELS = {   # short name: (timm name, stage 2 learning rate)
    "DINOv2 ViT-S/14": ("vit_small_patch14_dinov2.lvd142m", 2e-5),
    "ConvNeXt-Tiny":   ("convnext_tiny.fb_in22k_ft_in1k", 1e-4),
    "ResNet-50":       ("resnet50.tv_in1k", 1e-4),
    "EfficientNet-B0": ("efficientnet_b0.ra_in1k", 1e-4),
}
PRETRAINED = True
HEAD_EPOCHS, FULL_EPOCHS = 2, 8
HEAD_LR, WEIGHT_DECAY, BATCH = 1e-3, 0.05, 32
WORKERS = min(4, os.cpu_count() or 2)

NORM = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), NORM])
TEST_TF = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), NORM])

class Photos(Dataset):
    def __init__(self, table, tf):
        self.files, self.y, self.tf = table.Filename.tolist(), table.Label.tolist(), tf
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        with Image.open(PATHS[self.files[i]]) as im:
            return self.tf(im.convert("RGB")), self.y[i]

def loader(table, train):
    return DataLoader(Photos(table, TRAIN_TF if train else TEST_TF), batch_size=BATCH if train else 2 * BATCH,
                      shuffle=train, drop_last=train, num_workers=WORKERS, pin_memory=DEVICE == "cuda")

def build(model_name, pretrained=None):
    extra = {"img_size": 224} if "dinov2" in MODELS[model_name][0] else {}
    return timm.create_model(MODELS[model_name][0], pretrained=PRETRAINED if pretrained is None else pretrained,
                             num_classes=9, **extra).to(DEVICE)

@torch.no_grad()
def predict(model, table):
    model.eval(); out = []
    for x, _ in loader(table, False):
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda", dtype=torch.float16 if DEVICE == "cuda" else torch.bfloat16):
            logits = model(x.to(DEVICE, non_blocking=True))
        out.append(logits.float().softmax(1).cpu())
    return torch.cat(out).numpy()

def macro_f1(y, p): return f1_score(y, p, labels=range(9), average="macro", zero_division=0)

def train_run(model_name, kind, rep):
    """Train one model on one split, then test it. Finished runs are loaded instead of repeated."""
    run = f"{timm_safe(model_name)}_{kind}_{rep}"
    done = OUT / f"{run}.json"
    if done.exists():
        print("already done:", run); return json.loads(done.read_text())
    random.seed(rep); np.random.seed(rep); torch.manual_seed(rep)
    s, start = SPLITS[kind, rep], time.time()
    model, lr2 = build(model_name), MODELS[model_name][1]
    train_dl, loss_fn = loader(s["train"], True), nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    best_f1, best_state, history = -1, None, []
    for stage, epochs, lr in ((1, HEAD_EPOCHS, HEAD_LR), (2, FULL_EPOCHS, lr2)):
        for p in model.parameters(): p.requires_grad = stage == 2
        for p in model.get_classifier().parameters(): p.requires_grad = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=WEIGHT_DECAY)
        total = max(1, epochs * len(train_dl)); warm = max(1, total // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + np.cos(np.pi * (i - warm) / max(1, total - warm))))
        for ep in range(epochs):
            model.train(stage == 2)          # frozen layers stay in eval mode during stage 1
            losses = []
            for x, y in train_dl:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(DEVICE, enabled=DEVICE == "cuda", dtype=torch.float16 if DEVICE == "cuda" else torch.bfloat16):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                losses.append(loss.item())
            f1 = macro_f1(s["val"].Label, predict(model, s["val"]).argmax(1))
            history.append(dict(stage=stage, epoch=ep + 1, loss=float(np.mean(losses)), val_macro_f1=f1))
            print(f"  {run} | stage {stage} epoch {ep + 1}/{epochs} | loss {np.mean(losses):.3f} | val macro-F1 {100 * f1:.1f}")
            if f1 > best_f1:
                best_f1, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    probs = predict(model, s["test"]); pred = probs.argmax(1); y = s["test"].Label.to_numpy()
    table = s["test"][["Filename", "day", "Label"]].assign(pred=pred)
    for c in range(9): table[f"p{c}"] = probs[:, c].round(5)
    table.to_csv(OUT / f"{run}_predictions.csv", index=False)
    torch.save(best_state, OUT / f"{run}.pt")
    result = dict(model=model_name, split=kind, repeat=rep, accuracy=float(accuracy_score(y, pred)), macro_f1=float(macro_f1(y, pred)),
                  val_macro_f1=float(best_f1), minutes=(time.time() - start) / 60, history=history)
    done.write_text(json.dumps(result))      # written last, so a run only counts when everything is saved
    print(f"  finished {run}: test macro-F1 {100 * result['macro_f1']:.1f}, accuracy {100 * result['accuracy']:.1f}, {result['minutes']:.1f} min")
    return result

def timm_safe(name): return name.lower().replace(" ", "-").replace("/", "")
print("Ready")
''','train')

md('''
## Step 5. First run: one model, to check that everything works
This trains ResNet-50 on random split 1. It is a real run and counts towards E1. Use its time to estimate the rest.
''')
code('''
first = train_run("ResNet-50", "random", 1)
print(f"One run took {first['minutes']:.1f} minutes, so E1 (12 runs) needs very roughly {first['minutes'] * 12 / 60:.1f} hours. Other models can be slower or faster.")
''','first')

md('## Step 6. Experiment E1: random split\n12 runs. If the session stops, run the notebook again from the top and it continues where it stopped.')
code('''
for rep in (1, 2, 3):
    for name in MODELS:
        train_run(name, "random", rep)
''','e1')
md('## Step 7. Experiment E2: new-day split\nThe same 12 runs, but tested on days the models have never seen.')
code('''
for rep in (1, 2, 3):
    for name in MODELS:
        train_run(name, "newday", rep)
''','e2')

md('## Step 8. Results\nYou can run this at any time. It uses whatever runs are finished.')
code('''
res = pd.DataFrame([json.loads(p.read_text()) for p in sorted(OUT.glob("*_[123].json"))]).drop(columns="history")
res.to_csv(OUT / "all_results.csv", index=False)
order = [m for m in MODELS if m in set(res.model)]
summary = (100 * res.groupby(["model", "split"])[["macro_f1", "accuracy"]].agg(["mean", "std"])).round(1)
summary["runs"] = res.groupby(["model", "split"]).size()
display(summary)

mean = (100 * res.pivot_table(index="model", columns="split", values="macro_f1")).reindex(order)
fig, ax = plt.subplots(figsize=(8, 4))
names = {"random": ("Random split (E1)", "#9DB8A5"), "newday": ("New-day split (E2)", "#B85512")}
cols = [c for c in names if c in mean]
for i, c in enumerate(cols):
    x = np.arange(len(mean)) + (i - (len(cols) - 1) / 2) * 0.38
    bars = ax.bar(x, mean[c], 0.36, alpha=0.9, label=names[c][0], color=names[c][1])
    ax.bar_label(bars, fmt="%.1f", label_type="center", fontsize=10, fontweight="bold")
    for xi, m in zip(x, mean.index):
        pts = 100 * res[(res.model == m) & (res.split == c)].macro_f1
        ax.scatter([xi] * len(pts), pts, color="black", s=10, zorder=3)
ax.set_xticks(range(len(mean)), mean.index); ax.set_ylim(0, 108); ax.set_ylabel("Test macro-F1 (%)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False); ax.spines[["top", "right"]].set_visible(False)
ax.set_xlabel("Dots are single repeats"); plt.tight_layout(); plt.savefig(OUT / "e1_e2_macro_f1.png", dpi=200); plt.show()

if len(res) == 24:
    drop = (mean["random"] - mean["newday"]).round(1)
    print("Drop from random to new-day macro-F1, in points:"); print(drop.to_string())
    cnn = drop.drop("DINOv2 ViT-S/14")
    print("H1 (every model drops at least 5 points):", "supported" if (drop >= 5).all() else "not supported")
    print("H2 (DINOv2 drops less than all three CNNs):", "supported" if (drop["DINOv2 ViT-S/14"] < cnn).all() else "not supported")
    print("These use averages of 3 repeats. Add confidence intervals before you write the conclusion.")
else:
    print(f"{len(res)} of 24 runs finished. H1 and H2 are decided when all 24 are done.")
''','results')

md('### Which weeds get confused?\nRows are the true class and columns are the predicted class, added up over the finished repeats.')
code('''
SHOW = "DINOv2 ViT-S/14"     # change to any model name from Step 4
kinds = [k for k in ("random", "newday") if list(OUT.glob(f"{timm_safe(SHOW)}_{k}_*_predictions.csv"))]
if not kinds: print("No finished runs for", SHOW)
else:
    fig, axes = plt.subplots(1, len(kinds), figsize=(7.5 * len(kinds), 6.5), squeeze=False)
    for ax, k in zip(axes[0], kinds):
        t = pd.concat([pd.read_csv(p) for p in OUT.glob(f"{timm_safe(SHOW)}_{k}_*_predictions.csv")])
        cm = confusion_matrix(t.Label, t.pred, labels=range(9), normalize="true") * 100
        ax.imshow(cm, cmap="Greens", vmin=0, vmax=100)
        for i in range(9):
            for j in range(9):
                if cm[i, j] >= 0.5: ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", color="white" if cm[i, j] > 55 else "black", fontsize=9)
        ax.set_xticks(range(9), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(9), CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{SHOW}, {names[k][0]} (% of each true class)")
    plt.tight_layout(); plt.savefig(OUT / f"confusion_{timm_safe(SHOW)}.png", dpi=200); plt.show()
''','confusion')

md('''
## What to do next
- Send `all_results.csv` and the charts from the `deepweeds_results` folder back to the project.
- Keep the `.pt` files. The background test (E3) and Grad-CAM (E4) reuse these trained models.
- Your 240 photos to draw boxes on are listed in `box_photos_240.csv`.

Dataset: Olsen et al. (2019), *DeepWeeds*, Scientific Reports 9, 2058. CC BY 4.0.
''')
nb=nf.v4.new_notebook(cells=C); nb.metadata.update({"accelerator":"GPU","colab":{"provenance":[],"gpuType":"T4"},"kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}})
nf.validate(nb); nf.write(nb,sys.argv[1])
