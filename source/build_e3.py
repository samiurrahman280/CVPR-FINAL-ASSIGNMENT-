import nbformat as nf,sys
src={ (c.metadata.get('tags') or [''])[0]:c.source for c in nf.read(sys.argv[1],4).cells if c.cell_type=='code'}
C=[]
md=lambda s:C.append(nf.v4.new_markdown_cell(s.strip()))
def code(s,t):
    c=nf.v4.new_code_cell(s.strip());c.metadata['tags']=[t];C.append(c)
md('''
# DeepWeeds E3: do the models use the background?

This notebook tests your 24 saved models on changed versions of the 240 box photos. **Nothing is trained again.**

| Version of the photo | What it tells you |
|---|---|
| Original | Normal score on these photos |
| Weed covered (grey) | Can the model still name the weed when it can't see it? If yes, it uses the background |
| Weed covered (blur) | The same test with a softer cover |
| Background covered | Control: hides the same amount of photo, but not the weed |
| Only the weed visible | Can the model name the weed without any background? |

**Before you start:** check all 240 photos in `DeepWeeds_box_tool.html` and download `boxes.csv`. The first boxes are AI drafts, so this notebook only accepts them after you have checked them.

**How to use it:** turn on the GPU, use the same Google account as before (the saved models are in your Drive), and run the cells from top to bottom.
''')
md('## Step 1. Check the GPU and open the results folder');code(src['setup'],'setup')
md('## Step 2. Download DeepWeeds again\nColab deletes the photos when a session ends, so this step is needed each time.');code(src['data'],'data')
md('''
## Step 3. Load your boxes
If `boxes.csv` is not in your `deepweeds_results` folder yet, Colab asks you to upload it here.

**The rule for a fair test, fixed before seeing any result:** the main result uses only photos where the boxes cover **at most half** of the photo. If a box covers nearly everything, there is no background left to test, and no room for the control.
''')
code('''
bpath = OUT / "boxes.csv"
UPLOADED = False
if not bpath.exists() and ON_COLAB and not ON_KAGGLE:
    from google.colab import files
    up = files.upload()
    assert up, "Choose your boxes.csv file."
    bpath.write_bytes(next(iter(up.values())))
    UPLOADED = True
assert bpath.exists(), f"Put boxes.csv in {OUT} and run this cell again."

boxes = pd.read_csv(bpath)
unchecked = boxes[boxes.checked != "yes"].Filename.nunique() if "checked" in boxes else 0
if unchecked or not len(boxes):
    if UPLOADED: bpath.unlink()              # so the next run asks for the file again
    why = f"{unchecked} photos still have AI-drafted boxes that nobody has checked" if unchecked else "boxes.csv is empty"
    raise ValueError(f"{why}. Finish them in the box tool, download boxes.csv again, delete the old boxes.csv from {OUT} if it is there, and run this cell again.")
want = pd.read_csv(OUT / "box_photos_240.csv")
unknown = set(boxes.Filename) - set(want.Filename)
assert not unknown, f"boxes.csv has photos that are not in the list of 240: {sorted(unknown)[:3]}"
left = len(set(want.Filename) - set(boxes.Filename))
if left: print(f"WARNING: {left} of 240 photos are not marked yet. You can continue, but finish them before you use the results.")

LABEL = dict(zip(labels.Filename, labels.Label))
MASKS = {}                                   # True where the weed is
for f, g in boxes[boxes.status != "none"].groupby("Filename"):
    m = np.zeros((256, 256), bool)
    for x0, y0, x1, y1 in g[["x0", "y0", "x1", "y1"]].astype(int).to_numpy():
        m[y0:y1, x0:x1] = True
    if m.any(): MASKS[f] = m
info = pd.DataFrame({"Filename": list(MASKS), "covered": [m.mean() for m in MASKS.values()]})
info["Label"] = info.Filename.map(LABEL); info["Species"] = info.Filename.map(dict(zip(want.Filename, want.Species)))
info["fair"] = info.covered <= 0.5
print(f"{len(info)} photos have boxes. {info.fair.sum()} of them are in the fair test (boxes cover at most half).")
if info.fair.sum() < 80: print("WARNING: fewer than 80 fair photos. The result will be uncertain, so say this in your report.")
info.groupby("Species").agg(with_boxes=("fair", "size"), fair=("fair", "sum"), average_covered=("covered", lambda v: f"{100 * v.mean():.0f}%"))
''','boxes')
md('## Step 4. Make the changed photos\nCheck the examples. The weed should be hidden in the second and third pictures.')
code('''
from PIL import ImageFilter
VERSIONS = {"original": "Original", "weed_grey": "Weed covered (grey)", "weed_blur": "Weed covered (blur)",
            "background_grey": "Background covered (control)", "weed_only": "Only the weed visible"}

def control_mask(f):
    """A background area with exactly as many pixels as the weed boxes, in one corner of the photo."""
    weed = MASKS[f]; n = int(weed.sum())
    if n > (~weed).sum(): return None
    corner = np.random.RandomState(int(f[9:15])).randint(4)          # same corner every time for a given photo
    yy, xx = np.mgrid[0:256, 0:256]
    cy, cx = [(0, 0), (0, 255), (255, 0), (255, 255)][corner]
    dist = np.maximum(abs(yy - cy), abs(xx - cx)).astype(float); dist[weed] = np.inf
    m = np.zeros(65536, bool); m[np.argsort(dist, axis=None, kind="stable")[:n]] = True
    return m.reshape(256, 256)

def make(f, version):
    im = Image.open(PATHS[f]).convert("RGB")
    assert im.size == (256, 256), f"{f} is {im.size}, expected 256 x 256"
    a = np.array(im); weed = MASKS[f]
    if version == "weed_grey": a[weed] = 128
    elif version == "weed_blur": a[weed] = np.array(im.filter(ImageFilter.GaussianBlur(24)))[weed]
    elif version == "weed_only": a[~weed] = 128
    elif version == "background_grey":
        c = control_mask(f)
        if c is None: return None
        a[c] = 128
    return Image.fromarray(a)

show = info[info.fair].groupby("Species").Filename.first().tolist()[:4] or info.Filename.tolist()[:4]
fig, axes = plt.subplots(len(show), 5, figsize=(13, 2.7 * len(show)), squeeze=False)
for row, f in zip(axes, show):
    for ax, (v, title) in zip(row, VERSIONS.items()):
        im = make(f, v); ax.axis("off")
        if im is not None: ax.imshow(im)
        if row is axes[0]: ax.set_title(title, fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "e3_examples.png", dpi=150); plt.show()
''','make')
md('## Step 5. Test the 24 saved models\nThis only makes predictions, so it is much faster than training.')
code('''
from torchvision import transforms as T
MODELS = {"DINOv2 ViT-S/14": ("dinov2-vit-s14", "vit_small_patch14_dinov2.lvd142m"),
          "ConvNeXt-Tiny":   ("convnext-tiny", "convnext_tiny.fb_in22k_ft_in1k"),
          "ResNet-50":       ("resnet-50", "resnet50.tv_in1k"),
          "EfficientNet-B0": ("efficientnet-b0", "efficientnet_b0.ra_in1k")}
TEST_TF = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

items, tensors = [], []
for f in info.Filename:
    for v in VERSIONS:
        im = make(f, v)
        if im is not None: items.append((f, v)); tensors.append(TEST_TF(im))
X = torch.stack(tensors)

rows, absent = [], []
for name, (short, timm_name) in MODELS.items():
    model = timm.create_model(timm_name, pretrained=False, num_classes=9, **({"img_size": 224} if "dinov2" in timm_name else {})).to(DEVICE).eval()
    for split in ("random", "newday"):
        for rep in (1, 2, 3):
            ck = OUT / f"{short}_{split}_{rep}.pt"
            if not ck.exists(): absent.append(ck.name); continue
            model.load_state_dict(torch.load(ck, map_location=DEVICE, weights_only=True))
            with torch.no_grad():
                p = torch.cat([model(X[i:i + 64].to(DEVICE)).softmax(1).cpu() for i in range(0, len(X), 64)]).numpy()
            for (f, v), q in zip(items, p):
                rows.append((name, split, rep, v, f, LABEL[f], int(q.argmax()), round(float(q[LABEL[f]]), 5)))
    print("tested", name)
pred = pd.DataFrame(rows, columns=["model", "split", "repeat", "version", "Filename", "Label", "pred", "p_true"]).merge(info[["Filename", "covered", "fair"]])
pred["correct"] = pred.pred == pred.Label
pred.to_csv(OUT / "e3_predictions.csv", index=False)
if absent: print("WARNING: these saved models were not found:", absent)
''','test')
md('''
### Check: do the original photos give the same answers as before?
The predictions should match the ones saved during training. A difference of a few photos is normal, because training used a slightly different number format on the GPU.
''')
code('''
same = []
for (name, split, rep), g in pred[pred.version == "original"].groupby(["model", "split", "repeat"]):
    old = OUT / f"{MODELS[name][0]}_{split}_{rep}_predictions.csv"
    if old.exists():
        j = g.merge(pd.read_csv(old)[["Filename", "pred"]], on="Filename", suffixes=("", "_old"))
        if len(j): same.append((j.pred == j.pred_old).mean())
if same:
    print(f"Lowest agreement in any run: {100 * min(same):.1f}%")
    if min(same) < 0.95: print("WARNING: this is too low. Stop and send this message to the project.")
''','check')
md('''
## Step 6. Results
The number is **balanced accuracy**: the average score over the weed species, so each species counts equally. Guessing gives about 11%.
''')
code('''
def table(t):
    per_species = t.groupby(["model", "split", "repeat", "version", "Label"]).correct.mean()
    per_run = 100 * per_species.groupby(["model", "split", "repeat", "version"]).mean()
    return per_run.groupby(["model", "split", "version"]).mean().unstack("version").reindex(columns=list(VERSIONS)).reindex(list(MODELS), level="model")
main = pred[pred.fair]
CHANCE = 100 / 9
if len(main) == 0: print("No fair photos yet, so there is no main result.")
else:
    result = table(main); result.to_csv(OUT / "e3_results.csv")
    display(result.rename(columns=VERSIONS).round(1))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    colors = {"original": "#1F4D36", "weed_grey": "#B85512", "weed_blur": "#E0A070", "background_grey": "#9DB8A5", "weed_only": "#5B7FA6"}
    for ax, (s, title) in zip(axes, {"random": "Models trained on the random split", "newday": "Models trained on the new-day split"}.items()):
        if s not in result.index.get_level_values("split"): ax.set_visible(False); continue
        r = result.xs(s, level="split")
        for i, v in enumerate(VERSIONS):
            ax.bar(np.arange(len(r)) + (i - 2) * 0.16, r[v], 0.15, color=colors[v], label=VERSIONS[v])
        ax.axhline(CHANCE, color="black", lw=1, ls="--"); ax.text(len(r) - 0.5, CHANCE + 1.5, "chance", ha="right", fontsize=9)
        ax.set_xticks(range(len(r)), r.index, fontsize=9); ax.set_title(title); ax.set_ylim(0, 105); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Balanced accuracy (%)")
    h, l = axes[0].get_legend_handles_labels() if axes[0].get_visible() else axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False); plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(OUT / "e3_background_test.png", dpi=200); plt.show()

    above = (result["weed_grey"] - CHANCE).round(1)
    print("With the weed covered in grey, points above chance:"); print(above.to_string())
    if absent or left: print("H3 is decided when all 24 models and all 240 photos are included.")
    else: print("H3 (at least one model is 10 or more points above chance):", "supported" if (above >= 10).any() else "not supported",
                "- send e3_predictions.csv to the project for confidence intervals before you write the conclusion.")
''','results')
md('''
## How to read it
- **Weed covered is far above chance:** the model can name the weed without seeing it, so it uses the background. Loose boxes that leave leaves visible can also cause this.
- **Weed covered is near chance:** the model really needs the plant.
- **Background covered drops as much as weed covered:** the drop comes from hiding part of the photo, not from hiding the weed.
- **New-day models with the weed covered:** answering "Negative" is the correct behaviour, because no weed is visible.

Your results are saved in `deepweeds_results` as `e3_predictions.csv`, `e3_results.csv` and two pictures.
''')
nb=nf.v4.new_notebook(cells=C);nb.metadata.update({"accelerator":"GPU","colab":{"provenance":[],"gpuType":"T4"},"kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}})
nf.validate(nb);nf.write(nb,sys.argv[2])
