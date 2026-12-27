"""python build_e4.py DeepWeeds_E3_background.ipynb DeepWeeds_E4_gradcam.ipynb"""
import nbformat as nf,sys
src={(c.metadata.get('tags') or [''])[0]:c.source for c in nf.read(sys.argv[1],4).cells if c.cell_type=='code'}
C=[]
md=lambda s:C.append(nf.v4.new_markdown_cell(s.strip()))
def code(s,t):
    c=nf.v4.new_code_cell(s.strip());c.metadata['tags']=[t];C.append(c)
md('''
# DeepWeeds E4: where do the models look?

**Grad-CAM** makes a heatmap that shows which parts of a photo pushed the model towards an answer. This notebook makes heatmaps for your 24 saved models and measures how much of the heat falls on the weed. **Nothing is trained again.**

It answers two questions:
1. Do the models look at the weed, and does that differ between correct and wrong answers?
2. Was the E3 result caused by leaves left outside the boxes? (Step 7)

**How to use it:** turn on the GPU, use the same Google account as before, and run the cells from top to bottom.
''')
md('## Step 1. Check the GPU and open the results folder');code(src['setup'],'setup')
md('## Step 2. Download DeepWeeds again');code(src['data'],'data')
md('## Step 3. Load your boxes\nThis uses the `boxes.csv` that is already in your `deepweeds_results` folder.');code(src['boxes'],'boxes')
md('''
## Step 4. Set up Grad-CAM
The heatmap comes from the last feature layer of each model. Heatmaps from DINOv2 are often patchier, because it is a transformer. So compare a model with **itself** (random split against new days, correct against wrong) before you compare DINOv2 with the CNNs.
''')
code('''
from torchvision import transforms as T
import torch.nn.functional as TF
MODELS = {"DINOv2 ViT-S/14": ("dinov2-vit-s14", "vit_small_patch14_dinov2.lvd142m"),
          "ConvNeXt-Tiny":   ("convnext-tiny", "convnext_tiny.fb_in22k_ft_in1k"),
          "ResNet-50":       ("resnet-50", "resnet50.tv_in1k"),
          "EfficientNet-B0": ("efficientnet-b0", "efficientnet_b0.ra_in1k")}
NAMES = dict(zip(labels.Label, labels.Species))
TEST_TF = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

def feature_layer(name, model):
    return {"DINOv2 ViT-S/14": lambda: model.blocks[-1].norm1, "ConvNeXt-Tiny": lambda: model.stages[-1],
            "ResNet-50": lambda: model.layer4, "EfficientNet-B0": lambda: model.bn2}[name]()

def grad_cam(name, model, x, target=None):
    """Heatmaps for a batch. target: class numbers, or None for the model's own answer. Returns (maps, answers)."""
    kept = {}
    def hook(_, __, out):
        out = out.detach().requires_grad_(True) if not out.requires_grad else out
        out.retain_grad(); kept["a"] = out
        return out
    h = feature_layer(name, model).register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(x)
            answer = logits.argmax(1)
            t = answer if target is None else target
            g, = torch.autograd.grad(logits.gather(1, t[:, None]).sum(), kept["a"])
    finally: h.remove()
    a = kept["a"].detach()
    if a.ndim == 3:                                  # transformer: drop the class token, put the patches back in a grid
        k = model.num_prefix_tokens; n = int((a.shape[1] - k) ** 0.5)
        a, g = [v[:, k:].transpose(1, 2).reshape(len(v), -1, n, n) for v in (a, g)]
    cam = (g.mean((2, 3), keepdim=True) * a).sum(1).clamp(min=0)
    return cam.float().cpu().numpy(), answer.cpu().numpy()

def enlarge(cam):
    return TF.interpolate(torch.tensor(cam)[None, None].float(), size=(256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()

files = info.Filename.tolist()
IMAGES = {f: np.array(Image.open(PATHS[f]).convert("RGB")) for f in files}
X = torch.stack([TEST_TF(Image.fromarray(IMAGES[f])) for f in files])
Y = torch.tensor([LABEL[f] for f in files])
RUNS = [(n, s, r) for n in MODELS for s in ("random", "newday") for r in (1, 2, 3)]
def load(name, split, rep):
    short, timm_name = MODELS[name]; ck = OUT / f"{short}_{split}_{rep}.pt"
    if not ck.exists(): return None
    m = timm.create_model(timm_name, pretrained=False, num_classes=9, **({"img_size": 224} if "dinov2" in timm_name else {}))
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    return m.to(DEVICE).eval()
print(len(files), "photos,", sum((OUT / f"{MODELS[n][0]}_{s}_{r}.pt").exists() for n, s, r in RUNS), "of 24 saved models found")
''','cam')
md('''
## Step 5. Make the heatmaps and measure them
**How the score works, fixed before seeing any result:**
- **Heat on the weed:** the share of the heat that falls inside your boxes.
- **Heat on mirrored boxes:** the same boxes flipped left-right, up-down, and both. They have the same size and the same distance from the centre, so they show what you would get by luck.
- **Focus = heat on the weed minus heat on mirrored boxes.** Above 0 means the model looks at the weed more than luck explains.

The main result uses the heatmap for the **correct species**, on the same photos as E3 (boxes cover at most half).
''')
code('''
def scores(cam, f):
    h = enlarge(cam); total = h.sum()
    if total <= 1e-8: return None                    # empty heatmap: nothing in the photo speaks for this class
    h = h / total; m = MASKS[f]
    mirrored = np.mean([h[v].sum() for v in (m[:, ::-1], m[::-1], m[::-1, ::-1])])
    y, x = np.unravel_index(h.argmax(), h.shape)
    return h[m].sum(), mirrored, bool(m[y, x])

rows, maps, absent = [], {}, []
for name, split, rep in RUNS:
    model = load(name, split, rep)
    if model is None: absent.append(f"{name} {split} {rep}"); continue
    true_maps, own_maps, answers = [], [], []
    for i in range(0, len(X), 32):
        x = X[i:i + 32].to(DEVICE)
        c, a = grad_cam(name, model, x, Y[i:i + 32].to(DEVICE)); true_maps.append(c); answers.append(a)
        own_maps.append(grad_cam(name, model, x)[0])
    answers = np.concatenate(answers)
    for target, cams in (("correct species", np.concatenate(true_maps)), ("model's answer", np.concatenate(own_maps))):
        maps[f"{name}|{split}|{rep}|{target}"] = cams.astype("float32")
        for f, c, a in zip(files, cams, answers):
            s = scores(c, f)
            rows.append((name, split, rep, target, f, LABEL[f], int(a), *(s or (np.nan, np.nan, np.nan))))
    print("done", name, split, rep); del model
cam = pd.DataFrame(rows, columns=["model", "split", "repeat", "target", "Filename", "Label", "pred", "on_weed", "on_mirrored", "peak_on_weed"]).merge(info[["Filename", "covered", "fair"]])
cam["correct"] = cam.pred == cam.Label; cam["focus"] = cam.on_weed - cam.on_mirrored
cam.to_csv(OUT / "e4_heatmap_scores.csv", index=False)
np.savez_compressed(OUT / "e4_heatmaps.npz", files=np.array(files), **maps)
if absent: print("WARNING: these saved models were not found:", absent)

e3 = OUT / "e3_predictions.csv"
if e3.exists():
    old = pd.read_csv(e3).query("version == 'original'")
    j = cam[cam.target == "correct species"].merge(old, on=["model", "split", "repeat", "Filename"], suffixes=("", "_e3"))
    same = 100 * (j.pred == j.pred_e3).mean() if len(j) else float("nan")
    print(f"Same answers as in E3: {same:.1f}%", "" if same > 99 else "- WARNING: this should be about 100%. Send this message to the project.")
''','score')
md('## Step 6. Results')
code('''
main = cam[cam.fair & (cam.target == "correct species")]
def average(t, cols):                                # species count equally, then the repeats
    keys = ["model", "split"]
    a = t.groupby(keys + ["repeat", "Label"])[cols].mean().groupby(keys + ["repeat"]).mean().groupby(keys).mean()
    return a.reindex(pd.MultiIndex.from_product([MODELS, ["random", "newday"]], names=keys)).dropna(how="all")
if not len(main): print("No fair photos, so there is no main result.")
else:
    res = 100 * average(main.assign(peak_on_weed=main.peak_on_weed.astype(float)), ["covered", "on_weed", "on_mirrored", "focus", "peak_on_weed"])
    res["empty_maps_%"] = 100 * main.on_weed.isna().groupby([main.model, main.split]).mean()
    res.to_csv(OUT / "e4_results.csv"); print("All numbers are percentages. Focus is in points."); display(res.round(1))

    two = main.groupby(["model", "split", "correct"]).focus.agg(["mean", "count"]).unstack("correct")
    two["mean"] *= 100; print("Focus on correct (True) and wrong (False) answers, all photos counted equally:"); display(two.round(1))

    fig, ax = plt.subplots(figsize=(8, 3.8)); names = [m for m in MODELS if m in res.index.get_level_values("model")]
    for k, (s, color, title) in enumerate((("random", "#1F4D36", "Random split"), ("newday", "#B85512", "New-day split"))):
        ax.bar(np.arange(len(names)) + (k - .5) * .36, [res.focus.get((m, s), np.nan) for m in names], .34, color=color, label=title)
    ax.axhline(0, color="black", lw=1); ax.set_xticks(range(len(names)), names); ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("Focus on the weed (points)\\n0 = no more than luck"); ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1)); plt.tight_layout()
    plt.savefig(OUT / "e4_focus.png", dpi=200); plt.show()
''','results')
md('### Example heatmaps\nThe first E3 photo of each species, so the examples are not hand-picked. Red is where the model looks for the correct species. The title shows the model\'s answer.')
code('''
show = info[info.fair].sort_values("Filename").groupby("Species").Filename.first().tolist()
for split, title in (("random", "Trained on the random split"), ("newday", "Trained on the new-day split")):
    names = [m for m in MODELS if f"{m}|{split}|1|correct species" in maps]
    if not names or not show: continue
    fig, axes = plt.subplots(len(show), len(names) + 1, figsize=(2.3 * (len(names) + 1), 2.55 * len(show)), squeeze=False)
    for row, f in zip(axes, show):
        row[0].imshow(IMAGES[f]); row[0].contour(MASKS[f], levels=[.5], colors="#FFC400", linewidths=1.5); row[0].set_title(NAMES[LABEL[f]], fontsize=9)
        for ax, m in zip(row[1:], names):
            h = enlarge(maps[f"{m}|{split}|1|correct species"][files.index(f)]); a = cam[(cam.model == m) & (cam.split == split) & (cam["repeat"] == 1) & (cam.Filename == f)].pred.iloc[0]
            ax.imshow(IMAGES[f]); ax.imshow(h / h.max() if h.max() > 0 else h, cmap="jet", alpha=.45, vmin=0, vmax=1); ax.contour(MASKS[f], levels=[.5], colors="white", linewidths=1)
            ax.set_title(f"{m.split()[0]}: {NAMES[a]}", fontsize=8, color="#1F4D36" if a == LABEL[f] else "#B00020")
    for ax in axes.ravel(): ax.axis("off")
    fig.suptitle(f"{title} (green = correct answer, red = wrong)", fontsize=11); plt.tight_layout(rect=(0, 0, 1, .985))
    plt.savefig(OUT / f"e4_examples_{split}.png", dpi=150); plt.show()
''','examples')
md('''
## Step 7. Check E3 again with wider boxes
In E3, leaves just outside a box could have helped the models. Here the grey cover grows by 16 and then 32 pixels on every side.
- **Score stays well above chance:** leaves at the box edge do not explain the E3 result.
- **Score falls to chance:** this check cannot say why. Leaves outside the box may have helped, but a wider cover also hides more background.

This check was added after seeing the E3 result, so call it an extra check in the report. It does not replace the H3 decision.
''')
code('''
from PIL import ImageFilter
fair = info[info.fair].Filename.tolist(); WIDER = (0, 16, 32)
def widen(m, px): return np.array(Image.fromarray(m.astype("uint8") * 255).filter(ImageFilter.MaxFilter(2 * px + 1))) > 0 if px else m
wide = {(f, px): widen(MASKS[f], px) for f in fair for px in WIDER}; items = list(wide)
def covered_photo(f, px): a = IMAGES[f].copy(); a[wide[f, px]] = 128; return Image.fromarray(a)
XW = torch.stack([TEST_TF(covered_photo(*k)) for k in items]) if items else None
rows = []
for name, split, rep in (RUNS if items else []):
    model = load(name, split, rep)
    if model is None: continue
    with torch.no_grad(): p = torch.cat([model(XW[i:i + 64].to(DEVICE)).argmax(1).cpu() for i in range(0, len(XW), 64)]).numpy()
    rows += [(name, split, rep, px, f, LABEL[f], int(a), wide[f, px].mean()) for (f, px), a in zip(items, p)]; del model
if rows:
    w = pd.DataFrame(rows, columns=["model", "split", "repeat", "wider_px", "Filename", "Label", "pred", "covered"]); w["correct"] = w.pred == w.Label
    w.to_csv(OUT / "e4_wider_boxes.csv", index=False)
    t = 100 * w.groupby(["model", "split", "wider_px", "repeat", "Label"]).correct.mean().groupby(["model", "split", "wider_px"]).mean().unstack().reindex(list(MODELS), level="model")
    t.columns = [f"+{c} pixels" if c else "Same boxes as E3" for c in t.columns]
    print("Balanced accuracy with the weed covered in grey. Chance is 11.1%."); display(t.round(1))
    print("Average share of the photo covered:", {f"+{k}": f"{100 * v:.0f}%" for k, v in w.groupby("wider_px").covered.mean().items()})
''','wider')
md('''
## How to read it
- **Focus above 0:** the heat is on the weed more than luck explains.
- **Focus near 0:** the heatmap shows no preference for the weed.
- **Lower focus on wrong answers:** fits the idea that the model was looking at the wrong thing, but does not prove it.
- A heatmap is a rough picture, not proof. E3 is the stronger test, because it changes the photo and measures what happens.

Your results are saved in `deepweeds_results`. When everything has run, tell the project "E4 done", and the confidence intervals will be worked out from the saved files.
''')
nb=nf.v4.new_notebook(cells=C);nb.metadata.update({"accelerator":"GPU","colab":{"provenance":[],"gpuType":"T4"},"kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}})
nf.validate(nb);nf.write(nb,sys.argv[2])
