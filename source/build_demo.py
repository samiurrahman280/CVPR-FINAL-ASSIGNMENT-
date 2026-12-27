"""python build_demo.py DeepWeeds_demo.ipynb"""
import nbformat as nf, sys
C = []
def md(s): C.append(nf.v4.new_markdown_cell(s.strip()))
def code(s, tag):
    c = nf.v4.new_code_cell(s.strip()); c.metadata['tags'] = [tag]; c.metadata['cellView'] = 'form'; C.append(c)

md('''
# DeepWeeds demo: ছবি দিন, মডেল আগাছার নাম বলবে

এখানে নতুন করে train হয় না। আগে train করা মডেলগুলো আপনার Google Drive-এর `deepweeds_results` ফোল্ডার থেকে নেওয়া হয়।

**কীভাবে চালাবেন**
1. যে Google account দিয়ে আগের notebook চালিয়েছেন, সেটাই ব্যবহার করুন। GPU লাগবে না।
2. **Step 1** আর **Step 2** একবার করে চালান (বাম পাশের ▶ বোতাম)।
3. **Step 3**-এ নিজের ছবি দিন। যতবার খুশি চালানো যায়।
4. **Step 4** শিক্ষককে দেখানোর জন্য: একই ছবিতে দুই মডেলের উত্তর পাশাপাশি দেখায়।

**মনে রাখবেন**
- মডেল শুধু **৮টা আগাছা** চেনে: Chinee apple, Lantana, Parkinsonia, Parthenium, Prickly acacia, Rubber vine, Siam weed, Snake weed। আর একটা উত্তর হলো **Negative**, মানে এই ৮টার কোনোটা নয়।
- অন্য কোনো গাছ, এমনকি মানুষ বা গাড়ির ছবি দিলেও মডেল এই ৯টার একটা উত্তর দেবে, আর সেটা ভুল হতে পারে।
- মডেল "95% নিশ্চিত" বললেও উত্তর ভুল হতে পারে। এটাই এই project-এর মূল ফল।
''')

md('## Step 1. Drive যুক্ত করা\nColab অনুমতি চাইলে **Connect to Google Drive** চাপুন, তারপর **Allow** দিন।')
code('''
#@title ▶ Step 1 চালান
%pip install -q timm gdown pillow-heif
import io, base64, zipfile
from html import escape
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from PIL import Image, ImageOps
from torchvision import transforms as T
from IPython.display import HTML, display
from pillow_heif import register_heif_opener
from google.colab import drive, files
register_heif_opener()                       # so that iPhone (.heic) photos open too
drive.mount("/content/drive")

OUT, WORK = Path("/content/drive/MyDrive/deepweeds_results"), Path("/content/work")
WORK.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["Chinee apple", "Lantana", "Parkinsonia", "Parthenium", "Prickly acacia", "Rubber vine", "Siam weed", "Snake weed", "Negative"]
MODELS = {"DINOv2 ViT-S/14": ("dinov2-vit-s14", "vit_small_patch14_dinov2.lvd142m"),
          "ConvNeXt-Tiny":   ("convnext-tiny", "convnext_tiny.fb_in22k_ft_in1k"),
          "ResNet-50":       ("resnet-50", "resnet50.tv_in1k"),
          "EfficientNet-B0": ("efficientnet-b0", "efficientnet_b0.ra_in1k")}
# The same photo preparation as in the E1/E2 tests
CROP = T.Compose([T.Resize(224), T.CenterCrop(224)])
TO_INPUT = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

n = len(list(OUT.glob("*_[123].pt")))
if n: print(f"ঠিক আছে: {n}টা train করা মডেল পাওয়া গেছে। এবার Step 2 চালান।")
else: print("মডেল পাওয়া যায়নি। অন্য Google account দিয়ে ঢুকেছেন কি না দেখুন। আগের notebook যে account দিয়ে চালিয়েছেন, সেটা লাগবে।")
''', 'setup')

md('''
## Step 2. মডেল বেছে নেওয়া
শুরুতে যেমন আছে তেমনই রাখতে পারেন। মডেল বদলালে এই Step আবার চালান।

দুইভাবে train করা মডেল একসাথে load হয়:
- **Random মডেল:** train-এর ছবিতে সব দিনের ছবি মেশানো ছিল।
- **New-day মডেল:** কিছু দিনের ছবি train-এর সময় একদম সরিয়ে রাখা হয়েছিল।
''')
code('''
#@title ▶ Step 2 চালান
MODEL = "DINOv2 ViT-S/14" #@param ["DINOv2 ViT-S/14", "ConvNeXt-Tiny", "ResNet-50", "EfficientNet-B0"]
REPEAT = 1 #@param [1, 2, 3] {type:"raw"}
SHORT, TIMM_NAME = MODELS[MODEL]

def load(split):
    path = OUT / f"{SHORT}_{split}_{REPEAT}.pt"
    if not path.exists(): raise FileNotFoundError(f"{path.name} ফাইলটা deepweeds_results ফোল্ডারে নেই। অন্য মডেল বা অন্য REPEAT বেছে নিন।")
    extra = {"img_size": 224} if "dinov2" in TIMM_NAME else {}
    m = timm.create_model(TIMM_NAME, pretrained=False, num_classes=9, **extra)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.to(DEVICE).eval()

@torch.no_grad()
def ask(model, photos):
    """Probabilities (photos x 9 classes) for a list of PIL photos."""
    return model(torch.stack([TO_INPUT(CROP(p)) for p in photos]).to(DEVICE)).float().softmax(1).cpu().numpy()

def saved_answers(split, rep): return pd.read_csv(OUT / f"{SHORT}_{split}_{rep}_predictions.csv")

NETS = {s: load(s) for s in ("random", "newday")}

# How often was this model right on new days when it was at least 90% sure?
new = pd.concat([saved_answers("newday", r) for r in (1, 2, 3) if (OUT / f"{SHORT}_newday_{r}_predictions.csv").exists()])
sure = new[new[[f"p{i}" for i in range(9)]].max(axis=1) >= 0.9]
SURE_RIGHT = round(100 * (sure.pred == sure.Label).mean())
print(f"{MODEL} তৈরি। এবার Step 3 বা Step 4 চালান।")
print(f"আগের পরীক্ষায় নতুন দিনের ছবিতে মডেল 90% বা বেশি নিশ্চিত থাকলেও মাত্র {SURE_RIGHT}% উত্তর ঠিক ছিল।")
''', 'model')

md('''
## Step 3. নিজের ছবি দিন
▶ চাপুন, তারপর **Choose Files** চেপে এক বা একাধিক ছবি দিন।

**ভালো ছবির নিয়ম:** দিনের আলোতে, উপর থেকে, প্রায় ১ মিটার দূর থেকে তুলুন। গাছটা মাঝখানে রাখুন, কারণ মডেল ছবির মাঝের চারকোনা অংশটুকুই দেখে। ফলাফলে সেই অংশটাই দেখানো হয়।

এখানে Random মডেল উত্তর দেয়, কারণ সে বেশি দিনের ছবি দেখে শিখেছে। DeepWeeds-এর নিজের ছবি এখানে দেবেন না: মডেল হয়তো সেগুলো দেখেই শিখেছে, তাই ফল বেশি ভালো দেখাবে। সেগুলোর জন্য Step 4 আছে।
''')
code('''
#@title ▶ Step 3 চালান, তারপর ছবি দিন
def picture(p, size):
    b = io.BytesIO(); CROP(p).save(b, "JPEG", quality=90)
    return f'<img width="{size}" height="{size}" style="border-radius:6px" src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}">'

def bars(p, k=3):
    rows = ""
    for i in np.argsort(-p)[:k]:
        rows += (f'<div style="margin:6px 0"><div>{CLASSES[i]}: <b>{100 * p[i]:.1f}%</b></div>'
                 f'<div style="background:#ddd;width:260px;height:10px"><div style="background:#2E7D4F;width:{260 * p[i]:.0f}px;height:10px"></div></div></div>')
    return rows

def show_answer(name, photo, p):
    best = int(p.argmax())
    title = "Negative (৮টা আগাছার কোনোটা নয়)" if best == 8 else CLASSES[best]
    note = ("মডেল নিজেই নিশ্চিত নয়। এই উত্তর ধরে নেবেন না।" if p[best] < 0.6 else
            f"এটা মডেলের অনুমান, প্রমাণ নয়। নতুন দিনের পরীক্ষায় 90% বা বেশি নিশ্চিত উত্তরেরও মাত্র {SURE_RIGHT}% ঠিক ছিল।")
    display(HTML(f'<div style="display:flex;gap:20px;align-items:center;margin:14px 0">{picture(photo, 224)}'
                 f'<div><div style="opacity:.7">{escape(name)}</div><div style="font-size:22px;font-weight:bold">{title}</div>{bars(p)}'
                 f'<div style="max-width:420px">{note}</div></div></div>'))

uploaded = files.upload()
if not uploaded: print("কোনো ছবি দেওয়া হয়নি। আবার ▶ চাপুন।")
for name, data in uploaded.items():
    try: photo = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception: print(f"{name}: এটা ছবি হিসেবে খোলা যায়নি। JPG বা PNG দিন।"); continue
    show_answer(name, photo, ask(NETS["random"], [photo])[0])
''', 'upload')

md('''
## Step 4. শিক্ষককে দেখানোর demo: পুরোনো দিন বনাম নতুন দিন
প্রতিটা জাতের একটা করে DeepWeeds ছবি **এলোমেলোভাবে** বাছা হয়, মোট ৯টা। **দুই মডেলের কেউই এই ছবিগুলো train-এর সময় দেখেনি।** পার্থক্য হলো:
- **Random মডেল** একই দিনে তোলা অন্য ছবি দেখে শিখেছে, তাই তার জন্য পরীক্ষা সহজ।
- **New-day মডেল** ওই দিনের কোনো ছবিই দেখেনি। মাঠে মডেল ব্যবহার করলে এমনটাই হয়।

প্রথমবার 468 MB ছবি download হবে, তাই একটু সময় লাগবে। আবার চালালে নতুন ৯টা ছবি আসবে।
''')
code('''
#@title ▶ Step 4 চালান
root = WORK / "images"
if len(list(root.rglob("*.jpg"))) < 17509:
    z = OUT / "images.zip"
    if not z.exists():
        import gdown
        z = WORK / "images.zip"; gdown.download(id="1xnK3B6K6KekDI55vwJ0vnc2IGoDga9cj", output=str(z), quiet=False)
    try:
        with zipfile.ZipFile(z) as f: f.extractall(root)
    except (FileNotFoundError, zipfile.BadZipFile):
        raise SystemExit("ছবি download হয়নি। Google-এর limit হতে পারে। কিছুক্ষণ পরে আবার ▶ চাপুন। Step 3 ছবি download ছাড়াই চলে।")
PATHS = {p.name: p for p in root.rglob("*.jpg")}

# Photos that are test photos for BOTH models, so neither was trained on them
both = saved_answers("random", REPEAT).merge(saved_answers("newday", REPEAT), on=["Filename", "Label"], suffixes=("_random", "_newday"))
pick = both.groupby("Label").sample(1).reset_index(drop=True)
photos = [Image.open(PATHS[f]).convert("RGB") for f in pick.Filename]
probs = {s: ask(NETS[s], photos) for s in NETS}

def cell(p, true):
    i = int(p.argmax()); ok = i == true
    return f'<td style="padding:8px 16px;color:{"#2E9E5B" if ok else "#E0483E"}"><b>{"✓" if ok else "✗"} {CLASSES[i]}</b><br>{100 * p[i]:.0f}% নিশ্চিত</td>'
rows = "".join(f'<tr><td style="padding:4px">{picture(im, 110)}</td><td style="padding:8px 16px"><b>{CLASSES[y]}</b></td>{cell(a, y)}{cell(b, y)}</tr>'
               for im, y, a, b in zip(photos, pick.Label, probs["random"], probs["newday"]))
right = {s: int((probs[s].argmax(1) == pick.Label).sum()) for s in NETS}
display(HTML(f'<table style="font-size:15px;text-align:left"><tr><th>ছবি</th><th style="padding:8px 16px">আসল নাম</th><th style="padding:8px 16px">Random মডেল</th><th style="padding:8px 16px">New-day মডেল</th></tr>{rows}</table>'))
print(f"এই ৯টা ছবিতে ঠিক: Random মডেল {right['random']}/9, New-day মডেল {right['newday']}/9")
acc = {s: 100 * (both["pred_" + s] == both.Label).mean() for s in NETS}
print(f"এমন সব {len(both)}টা ছবিতে ঠিক: Random মডেল {acc['random']:.0f}%, New-day মডেল {acc['newday']:.0f}%")
print("৯টা ছবি খুব কম, তাই প্রতিবার ফল বদলাবে। সিদ্ধান্তের জন্য উপরের লাইনের সংখ্যাটা দেখুন, আর রিপোর্টে মূল টেবিলের সংখ্যা ব্যবহার করুন।")

# Self-check: the answers here must match the answers saved during the E1/E2 tests
gap = max(np.abs(probs[s][np.arange(9), pick["pred_" + s]] - pick[[f"p{i}_{s}" for i in range(9)]].to_numpy()[np.arange(9), pick["pred_" + s]]).max() for s in NETS)
if gap < 0.05: print("যাচাই: এখানকার উত্তর আগের পরীক্ষার save করা উত্তরের সাথে মিলেছে।")
else: print(f"সাবধান: আগের save করা উত্তরের সাথে মিলছে না (পার্থক্য {gap:.2f})। এই লাইনটা project-এ পাঠান।")
''', 'compare')

md('''
---
Dataset: Olsen et al. (2019), *DeepWeeds*, Scientific Reports 9, 2058. CC BY 4.0.
''')
nb = nf.v4.new_notebook(cells=C)
nb.metadata.update({"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
nf.validate(nb); nf.write(nb, sys.argv[1])
