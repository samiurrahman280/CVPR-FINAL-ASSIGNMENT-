"""Builds DeepWeeds_E6a_networks.ipynb: python3 build_e6_networks.py out.ipynb"""
import nbformat as nf, sys
C = []
def md(s): C.append(nf.v4.new_markdown_cell(s.strip()))
def code(s, tag):
    c = nf.v4.new_code_cell(s.strip()); c.metadata['tags'] = [tag]; C.append(c)

md('''
# DeepWeeds E6a: course methods, from one neuron to transfer learning

Every method from the course lectures, run on the DeepWeeds photos. The second notebook, `DeepWeeds_E6b_detection.ipynb`, covers object detection.

| Part | Lecture | What is done here |
|---|---|---|
| 1 | PyTorch fundamentals | Tensors, autograd, `Dataset`, `DataLoader`, own loss, hidden layers, `Sequential`, saving |
| 2 | 3.1 ANN, feed forward | One weed photo through a tiny network by hand; activation functions; losses |
| 3 | 3.2 Back propagation | Numerical gradient, chain rule and autograd compared; learning rates |
| 4 | 4.1 Training basics | An ANN on weed photos: scaling, batch size, optimizers |
| 5 | 4.2 Basics of CNN | Filters, feature maps, ReLU, stride, padding, pooling; ANN against CNN |
| 6 | Training better CNNs | Counting parameters, vanishing gradients, batch norm, regularization |
| 7 | Transfer learning | VGG16 and ResNet-50, feature extraction and fine-tuning, report, Grad-CAM |
| 8 | Transfer learning, regression | Predicting the time of day from a photo (same design as age prediction) |

**These are small teaching experiments** on 100 training photos per class. The main results of the project are still E1 to E5.

**To run:** *Runtime > Run all*. A GPU is optional. Everything is saved in the `deepweeds_results` folder in your Drive.
''')

SETUP = '''
%pip install -q timm gdown
import os, sys, time, json, random, zipfile, copy
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, timm
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

if "google.colab" in sys.modules or Path("/content").exists():
    from google.colab import drive
    drive.mount("/content/drive")
    WORK, OUT = Path("/content/work"), Path("/content/drive/MyDrive/deepweeds_results")
else:
    WORK, OUT = Path(os.environ.get("DW_WORK", "work")), Path(os.environ.get("DW_OUT", "deepweeds_results"))
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
GREEN, ORANGE, GREY = "#1f5c43", "#B85512", "#8a958e"
def seed(s=0): random.seed(s); np.random.seed(s); torch.manual_seed(s)
print("device:", DEVICE, "| torch", torch.__version__)
'''
DATA = '''
LABELS_URL = "https://raw.githubusercontent.com/AlexOlsen/DeepWeeds/master/labels/labels.csv"
labels = pd.read_csv(LABELS_URL)
img_root = WORK / "images"
if len(list(img_root.rglob("*.jpg"))) < len(labels):
    zpath = OUT / "images.zip"
    if not zpath.exists():
        import gdown
        zpath = WORK / "images.zip"
        gdown.download(id="1xnK3B6K6KekDI55vwJ0vnc2IGoDga9cj", output=str(zpath), quiet=False)
    with zipfile.ZipFile(zpath) as z: z.extractall(img_root)
PATHS = {p.name: str(p) for p in img_root.rglob("*.jpg")}
df = labels.sort_values("Filename").reset_index(drop=True)
df["day"] = df.Filename.str[:8]
CLASSES = df.drop_duplicates("Label").sort_values("Label").Species.tolist()
print(len(PATHS), "photos;", CLASSES)
'''
md('## Setup and photos'); code(SETUP, 'setup'); code(DATA, 'data')
md('''
### A small sample, split by day
Test days are those of new-day split 1 in the project, so **no test photo shares a day with a training photo**. Validation photos are other photos from the training days. Comparing the two shows whether a method also works on a new day.
''')
code('''
TEST_DAYS = set("20170127 20170130 20170207 20170217 20170404 20170405 20170521 20170707 20170711 20170715 20170729 20170913 20171102 20171121 20171122 20171212 20171219 20180105 20180322".split())
N_TRAIN, N_VAL, N_TEST = 100, 30, 50      # photos per class
rng = np.random.RandomState(0); parts = {"train": [], "val": [], "test": []}
for lab, g in df.groupby("Label"):
    seen, new = g[~g.day.isin(TEST_DAYS)], g[g.day.isin(TEST_DAYS)]
    pick = seen.loc[rng.permutation(seen.index)[:N_TRAIN + N_VAL]]
    parts["train"].append(pick[:N_TRAIN]); parts["val"].append(pick[N_TRAIN:])
    parts["test"].append(new.loc[rng.permutation(new.index)[:N_TEST]])
S = {k: pd.concat(v).reset_index(drop=True) for k, v in parts.items()}
assert not set(S["test"].day) & (set(S["train"].day) | set(S["val"].day))

def load(table, size):
    out = torch.empty(len(table), 3, size, size, dtype=torch.uint8)
    for i, f in enumerate(table.Filename):
        with Image.open(PATHS[f]) as im:
            out[i] = torch.from_numpy(np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR)).copy()).permute(2, 0, 1)
    return out
X224 = {k: load(t, 224) for k, t in S.items()}
X64 = {k: torch.cat([F.interpolate(b.float(), 64, mode="area") for b in x.split(256)]).round().byte() for k, x in X224.items()}
Y = {k: torch.tensor(t.Label.to_numpy()) for k, t in S.items()}
print({k: tuple(v.shape) for k, v in X224.items()}, "| guessing gives", f"{100/9:.1f}%")
''', 'sample')

md('## Part 1. PyTorch fundamentals\nA photo is a tensor. The steps below follow the course chapter, with a weed photo as the data.')
code('''
photo = X224["train"][0].float()
print("shape", tuple(photo.shape), "| type", photo.dtype, "| min, max", photo.min().item(), photo.max().item())
print("permute to height x width x colour:", tuple(photo.permute(1, 2, 0).shape))
print("view as one long row:", tuple(photo.view(1, -1).shape), "| unsqueeze adds a batch axis:", tuple(photo.unsqueeze(0).shape))
print("average red, green, blue:", [round(v, 1) for v in photo.mean(dim=(1, 2)).tolist()])
value, where = photo.mean(0).view(-1).max(0)
print(f"brightest pixel {value:.0f} at row {where.item() // 224}, column {where.item() % 224}")

# autograd: the gradient of sum(x^2) is 2x
x = torch.tensor([[2., -1.], [1., 1.]], requires_grad=True)
(x ** 2).sum().backward()
print("autograd:", x.grad.tolist(), "| by hand 2x:", (2 * x).tolist())

# the same matrix product three ways
a, b = torch.rand(1200, 1200), torch.rand(1200, 1200)
def timed(f):
    f(); t = time.perf_counter(); [f() for _ in range(5)]; return 1000 * (time.perf_counter() - t) / 5
an, bn = a.numpy(), b.numpy()
print(f"matrix product, ms: torch CPU {timed(lambda: a @ b):.1f} | NumPy {timed(lambda: an @ bn):.1f}", end="")
if DEVICE == "cuda":
    ac, bc = a.cuda(), b.cuda()
    def g(): r = ac @ bc; torch.cuda.synchronize(); return r
    print(f" | torch GPU {timed(g):.2f}")
else: print(" | no GPU in this run")
''', 'tensors')
code('''
class WeedPhotos(Dataset):                       # the three magic methods: __init__, __len__, __getitem__
    def __init__(self, x, y): self.x, self.y = x, y
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i].float() / 255, self.y[i]

ds = WeedPhotos(X64["train"], Y["train"]); dl = DataLoader(ds, batch_size=32, shuffle=True)
xb, yb = next(iter(dl)); print(len(ds), "photos in", len(dl), "batches of up to 32; one batch:", tuple(xb.shape))

net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, 16), nn.ReLU(), nn.Linear(16, 9))    # Sequential method
print("prediction for new photos:", tuple(net(xb).shape))
print("hidden layer values:", tuple(net[:3](xb).shape), "(call the first layers only)")

def my_cross_entropy(z, y):                      # own loss function, checked against the built-in one
    return -(z - z.logsumexp(1, keepdim=True))[torch.arange(len(y)), y].mean()
print(f"own cross-entropy {my_cross_entropy(net(xb), yb).item():.6f} | nn.CrossEntropyLoss {nn.CrossEntropyLoss()(net(xb), yb).item():.6f}")

torch.save(net.state_dict(), WORK / "tiny.pth")  # save, then load into a new model
again = nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, 16), nn.ReLU(), nn.Linear(16, 9))
print("load:", again.load_state_dict(torch.load(WORK / "tiny.pth")), "| same answers:", torch.equal(net(xb), again(xb)))
''', 'torchutils')

md('''
## Part 2. Feed forward by hand (lecture 3.1)
A very small network: the input is the average red, green and blue of one photo, then 3 hidden neurons with sigmoid, then 1 output. The target is 1 because this photo shows a weed. Each step is written with NumPy.
''')
code('''
def sigmoid(z): return 1 / (1 + np.exp(-z))
x = (photo.mean(dim=(1, 2)) / 255).numpy().astype(float); target = 1.0
seed(1); W1, W2 = np.random.uniform(0, 1, (3, 3)), np.random.uniform(0, 1, 3)

def forward(W1, W2, show=False):
    z = x @ W1; h = sigmoid(z); out = h @ W2; loss = (target - out) ** 2
    if show:
        print("input (R, G, B)        ", x.round(3)); print("weighted sums z = xW1  ", z.round(3))
        print("after sigmoid h        ", h.round(3)); print(f"output = h . W2         {out:.4f}"); print(f"squared error           {loss:.4f}")
    return z, h, out, loss
_ = forward(W1, W2, show=True)

logits = torch.tensor([2.0, 1.0, 0.1]); p = logits.softmax(0)
print("softmax of [2, 1, 0.1]:", p.numpy().round(3), "sum", round(p.sum().item(), 3), "| cross-entropy if class 0 is right:", round(-p[0].log().item(), 3))

t = torch.linspace(-6, 6, 400, requires_grad=True)
acts = {"Step": lambda v: (v >= 0).float() + 0 * v, "Sigmoid": torch.sigmoid, "Tanh": torch.tanh, "ReLU": torch.relu}
fig, axes = plt.subplots(1, 4, figsize=(12, 2.7), sharex=True)
for ax, (n, f) in zip(axes, acts.items()):
    v = f(t); g, = torch.autograd.grad(v.sum(), t)
    ax.plot(t.detach(), v.detach(), color=GREEN, lw=2, label="output"); ax.plot(t.detach(), g, color=ORANGE, lw=1.6, ls="--", label="slope")
    ax.set_title(f"{n}: largest slope {g.max():.2f}"); ax.set_ylim(-1.2, 2)
axes[0].legend(frameon=False); plt.tight_layout(); plt.savefig(OUT / "e6_activations.png", dpi=160); plt.show()
''', 'forward')

md('''
## Part 3. Back propagation (lecture 3.2)
The gradient of the same small network is found in three ways: change every weight by 0.0001 (numerical), use the chain rule by hand, and let PyTorch do it.
''')
code('''
eps = 1e-4; base = forward(W1, W2)[3]
num1, num2 = np.zeros_like(W1), np.zeros_like(W2)
for i in np.ndindex(W1.shape): w = W1.copy(); w[i] += eps; num1[i] = (forward(w, W2)[3] - base) / eps
for i in range(3): w = W2.copy(); w[i] += eps; num2[i] = (forward(W1, w)[3] - base) / eps

z, h, out, _ = forward(W1, W2)                   # chain rule: dL/dout x dout/dh x dh/dz x dz/dW
dout = -2 * (target - out); ch2 = dout * h; ch1 = np.outer(x, dout * W2 * h * (1 - h))

tW1, tW2 = torch.tensor(W1, requires_grad=True), torch.tensor(W2, requires_grad=True)
((target - torch.sigmoid(torch.tensor(x) @ tW1) @ tW2) ** 2).backward()
print("W2 numerical ", num2.round(5)); print("W2 chain rule", ch2.round(5)); print("W2 autograd  ", tW2.grad.numpy().round(5))
print(f"largest difference over all 12 weights: numerical {max(abs(num1 - ch1).max(), abs(num2 - ch2).max()):.1e}, autograd {max(abs(tW1.grad.numpy() - ch1).max(), abs(tW2.grad.numpy() - ch2).max()):.1e}")
assert np.allclose(ch1, tW1.grad.numpy()) and np.allclose(num1, ch1, atol=1e-3)
print("numerical gradients need one extra forward pass per weight; ResNet-50 has about 25.6 million weights")

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
xs, ys = np.array([1., 2, 3, 4]), np.array([3., 6, 9, 12])     # the lecture's y = 3x example
for lr, c in ((0.01, GREEN), (0.1, ORANGE), (1.0, GREY)):
    w, path = 0.0, []
    for _ in range(30): path.append(w); w -= lr * (-2 * xs * (ys - w * xs)).mean()
    axes[0].plot(path, color=c, label=f"rate {lr:g}"); print(f"y = 3x, learning rate {lr:g}: weight after 30 steps = {path[-1]:.4g}")
    a, b, L = W1.copy(), W2.copy(), []
    for _ in range(100):
        z, h, o, l = forward(a, b); L.append(l); d = -2 * (target - o)
        a, b = a - lr * np.outer(x, d * b * h * (1 - h)), b - lr * d * h
    axes[1].plot(L, color=c, label=f"rate {lr:g}")
axes[0].axhline(3, color="black", lw=.7, ls=":"); axes[0].set_ylim(-3, 9); axes[0].set(title="y = 3x: weight (answer is 3)", xlabel="step")
axes[1].set(title="Weed colour network: loss", xlabel="step", yscale="log", ylim=(1e-8, 10)); axes[1].legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT / "e6_learning_rate.png", dpi=160); plt.show()
''', 'backprop')

md('''
## Part 4. An ANN on weed photos (lecture 4.1)
Photos are shrunk to 32 x 32, flattened to 3,072 numbers, and passed through one hidden layer. One thing is changed at a time: scaling, batch size, and optimizer. All runs last 15 epochs with learning rate 0.001 (SGD: 0.01).
''')
code('''
X32 = {k: F.interpolate(x.float(), 32, mode="area") for k, x in X64.items()}
mu, sd = X32["train"].mean((0, 2, 3), keepdim=True), X32["train"].std((0, 2, 3), keepdim=True)
RAW, SCALED = X32, {k: (x - mu) / sd for k, x in X32.items()}

def accuracy(model, x, y):
    model.eval()
    with torch.no_grad(): return 100 * (torch.cat([model(b.to(DEVICE)).argmax(1).cpu() for b in x.split(256)]) == y).float().mean().item()

def fit(model, data, epochs=15, lr=1e-3, batch=32, opt="AdamW", wd=0.0, l1=0.0, smooth=0.0, augment=None, patience=None, s=0, params=None):
    """Plain training loop. Returns the model and one row per epoch."""
    seed(s); model = model.to(DEVICE); ps = params or [p for p in model.parameters() if p.requires_grad]
    o = {"SGD": lambda: torch.optim.SGD(ps, lr=lr, weight_decay=wd), "Momentum": lambda: torch.optim.SGD(ps, lr=lr, momentum=0.9, weight_decay=wd),
         "RMSprop": lambda: torch.optim.RMSprop(ps, lr=lr, weight_decay=wd), "Adagrad": lambda: torch.optim.Adagrad(ps, lr=lr, weight_decay=wd),
         "AdamW": lambda: torch.optim.AdamW(ps, lr=lr, weight_decay=wd)}[opt]()
    lossf, x, y, hist, best = nn.CrossEntropyLoss(label_smoothing=smooth), data["train"], Y["train"], [], (-1, None, 0)
    for ep in range(epochs):
        model.train(); tot = 0
        for i in torch.randperm(len(x)).split(batch):
            if len(i) < 2: continue
            xb = x[i]; xb = augment(xb) if augment else xb
            loss = lossf(model(xb.to(DEVICE)), y[i].to(DEVICE)); full = loss + l1 * sum(p.abs().sum() for p in ps) if l1 else loss
            o.zero_grad(); full.backward(); o.step(); tot += loss.item() * len(i)
        hist.append(dict(epoch=ep + 1, loss=tot / len(x), train=accuracy(model, x, y) if ep == epochs - 1 else np.nan, val=accuracy(model, data["val"], Y["val"])))
        if hist[-1]["val"] > best[0]: best = (hist[-1]["val"], copy.deepcopy(model.state_dict()), ep)
        if patience and ep - best[2] >= patience: break
    if patience: model.load_state_dict(best[1])
    return model, pd.DataFrame(hist)

def ann(s=0): seed(s); return nn.Sequential(nn.Flatten(), nn.Linear(3072, 256), nn.ReLU(), nn.Linear(256, 9))
RUNS = {"Base: scaled, batch 32, AdamW": dict(data=SCALED), "No scaling (pixels 0 to 255)": dict(data=RAW), "Batch 256": dict(data=SCALED, batch=256),
        "SGD": dict(data=SCALED, opt="SGD", lr=1e-2), "SGD with momentum": dict(data=SCALED, opt="Momentum", lr=1e-2),
        "RMSprop": dict(data=SCALED, opt="RMSprop"), "Adagrad": dict(data=SCALED, opt="Adagrad")}
rows, curves = [], {}
for name, kw in RUNS.items():
    for s in (0, 1, 2):
        m, h = fit(ann(s), s=s, **kw); d = kw["data"]; curves[name, s] = h
        rows.append(dict(run=name, first_epoch_loss=h.loss.iloc[0], last_loss=h.loss.iloc[-1], train=h.train.iloc[-1], val=h.val.iloc[-1], new_day=accuracy(m, d["test"], Y["test"])))
ann_table = pd.DataFrame(rows).groupby("run", sort=False).mean().round(2); ann_table.to_csv(OUT / "e6_ann.csv"); ann_table
''', 'ann')

md('''
## Part 5. How a CNN sees a weed photo (lecture 4.2)
First, filters written by hand. Then stride, padding and pooling, with the output size formula `(W - K + 2P) / S + 1`.
''')
code('''
box = pd.Series(S["test"].Filename)[S["test"].Species == "Lantana"].iloc[0]
g = load(pd.DataFrame({"Filename": [box]}), 224).float() / 255; gray = g.mean(1, keepdim=True)
K = {"Vertical edges": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], "Horizontal edges": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], "Blur": [[1 / 9] * 3] * 3}
def slow_conv(img, k):                            # the sliding filter, written as loops
    H, W = img.shape; out = np.zeros((H - 2, W - 2))
    for r in range(H - 2):
        for c in range(W - 2): out[r, c] = (img[r:r + 3, c:c + 3] * k).sum()
    return out
small = gray[0, 0, :40, :40].numpy(); k = np.array(K["Vertical edges"], dtype=float)
same = np.allclose(slow_conv(small, k), F.conv2d(gray[:, :, :40, :40], torch.tensor(k, dtype=torch.float32)[None, None])[0, 0].numpy(), atol=1e-5)
print("own loops give the same feature map as PyTorch:", same)
maps = {n: F.conv2d(gray, torch.tensor(v, dtype=torch.float32)[None, None], padding=1) for n, v in K.items()}
show = [("Photo", g[0].permute(1, 2, 0)), *[(n, m[0, 0]) for n, m in maps.items()], ("Vertical edges + ReLU", maps["Vertical edges"].relu()[0, 0]),
        ("... + 4x4 max pooling", F.max_pool2d(maps["Vertical edges"].relu(), 4)[0, 0])]
fig, axes = plt.subplots(1, 6, figsize=(15, 2.9))
for ax, (n, im) in zip(axes, show): ax.imshow(im, cmap=None if n == "Photo" else "gray"); ax.set_title(n, fontsize=10); ax.axis("off")
plt.tight_layout(); plt.savefig(OUT / "e6_feature_maps.png", dpi=160); plt.show()

shapes = []
for ks, st, pad in ((3, 1, 0), (3, 1, 1), (3, 2, 1), (7, 2, 3), (5, 1, 2)):
    real = nn.Conv2d(3, 8, ks, st, pad)(g).shape[-1]; formula = (224 - ks + 2 * pad) // st + 1; assert real == formula
    shapes.append(dict(kernel=ks, stride=st, padding=pad, output=f"{real} x {real}"))
shapes.append(dict(kernel="max pool 2", stride=2, padding=0, output="112 x 112")); pd.DataFrame(shapes)
''', 'filters')
code('''
class SimpleCNN(nn.Module):
    """The lecture's network: 3 blocks of convolution, ReLU and pooling, then fully connected layers."""
    def __init__(self, size=64, classes=9, bn=False, drop=0.0, gap=False):
        super().__init__(); layers, c = [], 3
        for o in (16, 32, 64): layers += [nn.Conv2d(c, o, 3, padding=1)] + ([nn.BatchNorm2d(o)] if bn else []) + [nn.ReLU(), nn.MaxPool2d(2)]; c = o
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, classes)) if gap else \\
            nn.Sequential(nn.Flatten(), nn.Linear(64 * (size // 8) ** 2, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, classes))
    def forward(self, x): return self.head(self.features(x))

m64, s64 = X64["train"].float().mean((0, 2, 3), keepdim=True), X64["train"].float().std((0, 2, 3), keepdim=True)
IMG = {k: ((x.float() - m64) / s64).contiguous(memory_format=torch.channels_last) for k, x in X64.items()}
def cnn(s=0, **kw): seed(s); return SimpleCNN(**kw).to(memory_format=torch.channels_last)

rows = []
for s in (0, 1, 2):
    m1, _ = fit(ann(s), SCALED, s=s); m2, _ = fit(cnn(s), IMG, epochs=15, s=s)
    for n, m, d in (("ANN, 32 x 32", m1, SCALED), ("Simple CNN, 64 x 64", m2, IMG)):
        px = d["val"].shape[-1] // 16              # move every photo sideways by 1/16 of its width
        moved = torch.roll(d["val"], px, dims=3)
        with torch.no_grad(): keep = 100 * (m(d["val"].to(DEVICE)).argmax(1) == m(moved.to(DEVICE)).argmax(1)).float().mean().item()
        rows.append(dict(model=n, weights=sum(p.numel() for p in m.parameters()), val=accuracy(m, d["val"], Y["val"]), new_day=accuracy(m, d["test"], Y["test"]), same_answer_after_shift=keep))
ann_cnn = pd.DataFrame(rows).groupby("model").mean().round(1); ann_cnn.to_csv(OUT / "e6_ann_vs_cnn.csv"); ann_cnn
''', 'cnn')

md('## Part 6. Training better CNNs\n### 6.1 Counting parameters\nThe lecture\'s SimpleCNN takes 128 x 128 photos. The formulas are checked against PyTorch.')
code('''
def conv_params(k, cin, cout): return (k * k * cin + 1) * cout
def fc_params(nin, nout): return (nin + 1) * nout
want = [conv_params(3, 3, 16), conv_params(3, 16, 32), conv_params(3, 32, 64), fc_params(64 * 16 * 16, 128), fc_params(128, 9)]
lecture_net = SimpleCNN(size=128); real = [sum(p.numel() for p in m.parameters()) for m in lecture_net.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
assert want == real
print("conv1, conv2, conv3, fc1, fc2:", want, "| total", f"{sum(want):,}", f"| fc1 holds {100 * want[3] / sum(want):.1f}%")
print("with global average pooling instead of flatten:", f"{sum(p.numel() for p in SimpleCNN(size=128, gap=True).parameters()):,}")
big = pd.Series({n: sum(p.numel() for p in timm.create_model(t, pretrained=False).parameters()) / 1e6 for n, t in
    {"VGG16": "vgg16", "ResNet-50": "resnet50", "ResNet-18": "resnet18", "EfficientNet-B0": "efficientnet_b0", "ConvNeXt-Tiny": "convnext_tiny", "DINOv2 ViT-S/14": "vit_small_patch14_dinov2"}.items()}, name="million parameters").round(1)
big
''', 'params')
md('### 6.2 Vanishing gradients and batch normalization\nA 16-layer network is trained four ways. The left chart shows how much gradient reaches each layer before training.')
code('''
class Deep(nn.Module):
    def __init__(self, act="sigmoid", bn=False, skip=False, depth=16, w=64):
        super().__init__(); self.inp, self.out, self.skip = nn.Linear(3072, w), nn.Linear(w, 9), skip
        self.act = nn.Sigmoid() if act == "sigmoid" else nn.ReLU()
        self.mid = nn.ModuleList(nn.Linear(w, w) for _ in range(depth - 2)); self.bn = nn.ModuleList(nn.BatchNorm1d(w) if bn else nn.Identity() for _ in range(depth - 2))
        for l in self.mid:
            (nn.init.kaiming_normal_(l.weight) if act == "relu" else nn.init.xavier_normal_(l.weight)); nn.init.zeros_(l.bias)
    def forward(self, x):
        x = self.act(self.inp(x.flatten(1)))
        for l, b in zip(self.mid, self.bn): f = self.act(b(l(x))); x = x + f if self.skip else f
        return self.out(x)
KINDS = {"Sigmoid": dict(), "ReLU + He start": dict(act="relu"), "ReLU + batch norm": dict(act="relu", bn=True), "ReLU + batch norm + skip": dict(act="relu", bn=True, skip=True)}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4)); rows = []
for (n, kw), c in zip(KINDS.items(), (GREY, "#6aa386", GREEN, ORANGE)):
    seed(0); m = Deep(**kw); nn.CrossEntropyLoss()(m(SCALED["train"][::9]), Y["train"][::9]).backward()
    gr = [l.weight.grad.norm().item() for l in m.mid]; axes[0].semilogy(range(2, 16), gr, color=c, marker="o", ms=3, label=n)
    hs = [fit((seed(s), Deep(**kw))[1], SCALED, epochs=15, s=s)[1] for s in (0, 1, 2)]; axes[1].plot(np.mean([h.loss for h in hs], 0), color=c)
    rows.append(dict(network=n, first_over_last_gradient=gr[0] / gr[-1], train=np.mean([h.train.iloc[-1] for h in hs]), val=np.mean([h.val.iloc[-1] for h in hs])))
axes[0].set(title="Gradient size before training", xlabel="layer (2 = close to the photo)"); axes[1].set(title="Training loss", xlabel="epoch"); axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "e6_vanishing.png", dpi=160); plt.show()
van = pd.DataFrame(rows).set_index("network"); van.to_csv(OUT / "e6_vanishing.csv"); van
''', 'vanish')
code('''
# Batch norm by hand on one batch, then the train() / eval() difference
v = IMG["train"][:32, 0, :8, :8]; bn = nn.BatchNorm1d(8); t = v.reshape(-1, 8)
mine = (t - t.mean(0)) / (t.var(0, unbiased=False) + bn.eps).sqrt()
print("own batch norm equals PyTorch:", torch.allclose(mine, bn(t), atol=1e-5), "| train() and eval() give the same output:", torch.allclose(bn(t), bn.eval()(t)))
rows = []
for name, kw, lr in (("No batch norm, rate 0.001", {}, 1e-3), ("Batch norm, rate 0.001", {"bn": True}, 1e-3), ("No batch norm, rate 0.01", {}, 1e-2), ("Batch norm, rate 0.01", {"bn": True}, 1e-2)):
    hs = [fit(cnn(s, **kw), IMG, epochs=12, lr=lr, s=s)[1] for s in (0, 1)]
    rows.append(dict(network=name, loss_after_3_epochs=np.mean([h.loss.iloc[2] for h in hs]), val=np.mean([h.val.iloc[-1] for h in hs])))
bn_table = pd.DataFrame(rows).set_index("network").round(2); bn_table.to_csv(OUT / "e6_batchnorm.csv"); bn_table
''', 'bn')
md('### 6.3 Overfitting and the regularization toolbox\nThe same small CNN, with one tool added at a time. The gap between training and validation accuracy shows overfitting. The new-day column shows what the validation score hides.')
code('''
def augment(x):
    x = torch.where(torch.rand(len(x), 1, 1, 1) < .5, x.flip(3), x); x = torch.where(torch.rand(len(x), 1, 1, 1) < .5, x.flip(2), x)
    r, c = np.random.randint(0, 9, 2); x = F.pad(x, (4, 4, 4, 4), mode="reflect")[:, :, r:r + 64, c:c + 64]
    return x * (1 + .4 * (torch.rand(len(x), 1, 1, 1) - .5)) + .4 * (torch.rand(len(x), 1, 1, 1) - .5)      # contrast and brightness
TOOLS = {"None": ({}, {}), "Flips, shifts, light": ({}, dict(augment=augment)), "Dropout 0.5": (dict(drop=.5), {}), "L2 (weight decay 0.05)": ({}, dict(wd=.05)), "L1 (0.0001)": ({}, dict(l1=1e-4)),
         "Label smoothing 0.1": ({}, dict(smooth=.1)), "Early stopping": ({}, dict(patience=3)), "All but L1": (dict(drop=.5), dict(augment=augment, wd=.05, smooth=.1, patience=6))}
rows = []
for name, (net_kw, fit_kw) in TOOLS.items():
    for s in (0, 1, 2):
        m, h = fit(cnn(s, **net_kw), IMG, epochs=20, s=s, **fit_kw)
        rows.append(dict(tool=name, epochs=len(h), train=accuracy(m, IMG["train"], Y["train"]), val=accuracy(m, IMG["val"], Y["val"]), new_day=accuracy(m, IMG["test"], Y["test"])))
reg_raw = pd.DataFrame(rows); reg_raw.to_csv(OUT / "e6_regularization_runs.csv", index=False)
reg = reg_raw.groupby("tool", sort=False).mean().round(1); reg.insert(3, "gap", (reg.train - reg.val).round(1)); reg.to_csv(OUT / "e6_regularization.csv"); reg
''', 'reg')

md('''
## Part 7. Transfer learning: VGG16 and ResNet-50
Both networks were trained on ImageNet. In **feature extraction** the pretrained layers are frozen and only a new last layer is trained. In **fine-tuning** the last ResNet stage (`layer4`) is trained too, with a rate 10 times smaller. Frozen layers always give the same output, so it is computed once and stored.
''')
code('''
MEAN, STD = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
def prep(x): return (x.float() / 255 - MEAN) / STD
@torch.no_grad()
def frozen(f, x, bs=32): return torch.cat([f(prep(b).to(DEVICE)).cpu() for b in x.split(bs)])

vgg = timm.create_model("vgg16.tv_in1k", pretrained=True).to(DEVICE).eval()
res = timm.create_model("resnet50.tv_in1k", pretrained=True).to(DEVICE).eval()
t = time.time(); VGG = {k: frozen(lambda b: vgg.forward_head(vgg.forward_features(b), pre_logits=True), x) for k, x in X224.items()}; print(f"VGG16 features {tuple(VGG['train'].shape)}, {time.time() - t:.0f} s")
def to_layer3(b): return res.layer3(res.layer2(res.layer1(res.maxpool(res.act1(res.bn1(res.conv1(b)))))))
t = time.time(); L3 = {k: frozen(to_layer3, x) for k, x in X224.items()}
@torch.no_grad()
def pool4(x): return torch.cat([res.layer4(b.to(DEVICE)).mean((2, 3)).cpu() for b in x.split(64)])
RES = {k: pool4(x) for k, x in L3.items()}; print(f"ResNet-50 features {tuple(RES['train'].shape)}, {time.time() - t:.0f} s")
''', 'features')
code('''
class Stage4(nn.Module):                         # layer4 + new head; batch norm keeps its ImageNet statistics
    def __init__(self, head): super().__init__(); self.layer4, self.fc = copy.deepcopy(res.layer4), copy.deepcopy(head)
    def forward(self, x): return self.fc(self.layer4(x).mean((2, 3)))
    def train(self, mode=True): super().train(mode); self.layer4.eval(); return self
def report(name, m, d, h, trained): return dict(model=name, trained_weights=trained, train=accuracy(m, d["train"], Y["train"]), val=accuracy(m, d["val"], Y["val"]), new_day=accuracy(m, d["test"], Y["test"]))
rows, KEEP = [], {}
for s in (0, 1, 2):
    m, h = fit(cnn(s, drop=.5), IMG, epochs=25, s=s, augment=augment, wd=.05, smooth=.1, patience=6); rows.append(report("Simple CNN from scratch", m, IMG, h, sum(p.numel() for p in m.parameters())))
    for name, D in (("VGG16, frozen", VGG), ("ResNet-50, frozen", RES)):
        seed(s); m, h = fit(nn.Linear(D["train"].shape[1], 9), D, epochs=15, s=s); rows.append(report(name, m, D, h, sum(p.numel() for p in m.parameters())))
    KEEP["head", s] = m
for s in (0, 1, 2) if DEVICE == "cuda" else (0,):
    m, h = fit(Stage4(KEEP["head", s]), L3, epochs=5, lr=1e-4, s=s); rows.append(report("ResNet-50, layer4 fine-tuned", m, L3, h, sum(p.numel() for p in m.parameters()))); KEEP["fine", s] = m
tl_raw = pd.DataFrame(rows); tl_raw.to_csv(OUT / "e6_transfer_runs.csv", index=False)
tl = tl_raw.groupby("model", sort=False).mean().round(1); tl["runs"] = tl_raw.groupby("model").size(); tl.to_csv(OUT / "e6_transfer.csv"); tl
''', 'transfer')
code('''
from sklearn.metrics import classification_report, confusion_matrix
best = KEEP["fine", 0].eval()
with torch.no_grad(): pred = torch.cat([best(b.to(DEVICE)).argmax(1).cpu() for b in L3["test"].split(64)])
print("Fine-tuned ResNet-50 on new days"); print(classification_report(Y["test"], pred, target_names=CLASSES, digits=2, zero_division=0))
cm = confusion_matrix(Y["test"], pred, normalize="true") * 100
fig, ax = plt.subplots(figsize=(6.2, 5.2)); ax.imshow(cm, cmap="Greens", vmin=0, vmax=100)
for i, j in np.ndindex(9, 9):
    if cm[i, j] >= 1: ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 55 else "black")
ax.set_xticks(range(9), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(9), CLASSES); ax.set(xlabel="Predicted", ylabel="True"); plt.tight_layout(); plt.savefig(OUT / "e6_confusion.png", dpi=160); plt.show()

# Grad-CAM on layer4 for one new-day photo of each of the first four species
fig, axes = plt.subplots(1, 8, figsize=(15, 2.3))
for n in range(4):
    i = int((Y["test"] == n).nonzero()[0]); act = best.layer4(L3["test"][i:i + 1].to(DEVICE)).detach().requires_grad_()
    best.fc(act.mean((2, 3)))[0, n].backward(); cam = (act.grad.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True).relu().detach().cpu()
    cam = F.interpolate(cam / cam.max().clamp(min=1e-8), 224, mode="bilinear")[0, 0]; im = X224["test"][i].permute(1, 2, 0)
    axes[2 * n].imshow(im); axes[2 * n].set_title(CLASSES[n], fontsize=9); axes[2 * n + 1].imshow(im); axes[2 * n + 1].imshow(cam, cmap="inferno", alpha=.55); axes[2 * n + 1].set_title("says " + CLASSES[pred[i]], fontsize=9)
for a in axes: a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "e6_gradcam.png", dpi=160); plt.show()
''', 'report')

md('''
## Part 8. Regression: what time was the photo taken?
Age prediction reads the age from the file name and trains one output neuron with mean absolute error. The same design works here, because a DeepWeeds file name holds the time of day. The backbone is frozen ResNet-50, then a layer of 256, dropout 0.4 and one neuron. The simple rival always answers the median training time.
''')
code('''
def hours(t): c = t.Filename.str[9:15]; return torch.tensor((c.str[:2].astype(int) + c.str[2:4].astype(int) / 60 + c.str[4:].astype(int) / 3600).to_numpy(), dtype=torch.float32)
H = {k: hours(t) for k, t in S.items()}; print("training photos were taken between", f"{H['train'].min():.1f} and {H['train'].max():.1f} h")
rows = []
for s in (0, 1, 2):
    seed(s); net = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(.4), nn.Linear(256, 1)).to(DEVICE); opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for ep in range(40):
        net.train()
        for i in torch.randperm(len(H["train"])).split(32):
            loss = F.l1_loss(net(RES["train"][i].to(DEVICE))[:, 0], H["train"][i].to(DEVICE) / 24); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): rows.append({k: 24 * F.l1_loss(net(RES[k].to(DEVICE))[:, 0].cpu(), H[k] / 24).item() for k in ("val", "test")})
mid = H["train"].median()
time_table = pd.DataFrame({"ResNet-50 regression": pd.DataFrame(rows).mean(), "Always the median time": {k: (H[k] - mid).abs().mean().item() for k in ("val", "test")}}).T.rename(columns={"val": "error in hours, known days", "test": "error in hours, new days"}).round(2)
time_table.to_csv(OUT / "e6_time_regression.csv"); time_table
''', 'time')
md('Next: open `DeepWeeds_E6b_detection.ipynb` for bounding boxes, IoU, NMS, anchors, Faster R-CNN and YOLO.\n\nDataset: Olsen et al. (2019), *DeepWeeds*, Scientific Reports 9, 2058. CC BY 4.0.')
if __name__ == '__main__':
    nb = nf.v4.new_notebook(cells=C); nb.metadata.update({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
    nf.validate(nb); nf.write(nb, sys.argv[1])
