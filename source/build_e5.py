"""python build_e5.py DeepWeeds_E1_E2.ipynb DeepWeeds_E5_light.ipynb"""
import nbformat as nf,sys
src={(c.metadata.get('tags') or [''])[0]:c.source for c in nf.read(sys.argv[1],4).cells if c.cell_type=='code'}
C=[]
md=lambda s:C.append(nf.v4.new_markdown_cell(s.strip()))
def code(s,t):
    c=nf.v4.new_code_cell(s.strip());c.metadata['tags']=[t];C.append(c)
def swap(s,a,b):
    assert s.count(a)==1,(s.count(a),a); return s.replace(a,b)
md('''
# DeepWeeds E5: can we make the new-day drop smaller?

**Why:** in E4 the models still looked at the weed on new days, but often named it wrongly. Light and colour change from day to day. A simple test that sees only the average colour and contrast of a photo already names 42-44% of random-split photos correctly, but only 22-27% on new days (guessing gives 11%). So colour is a clue that stops working on new days. So here the models are trained with **stronger random light and colour changes**, to stop them trusting the colour of one day.

| Recipe | Light and colour changes during training |
|---|---|
| **usual** | The same mild changes as in E1 and E2 |
| **light** | Stronger brightness, contrast and saturation changes, random colour casts, and 1 photo in 5 turned grey |

Everything else is the same for both recipes.

**The test uses 21 photo days that were never tested in E2.** The E2 test days have already been looked at, so they are now used for training instead.

**Rule, fixed before any run (H4):** the light recipe helps if new-day macro-F1, averaged over the four models, rises by **at least 3 points** and the 95% interval is **above 0**. The settings below are not tuned. Report the result even if it does not help.

**How to use it:** turn on the GPU (*Runtime > Change runtime type > T4 GPU*), use the same Google account as before, and run the cells from top to bottom. If the session stops, run everything again from the top. Finished runs are skipped.
''')
md('## Step 1. Check the GPU and open the results folder');code(src['setup']+'\nE5 = OUT / "e5"; E5.mkdir(exist_ok=True)','setup')
md('## Step 2. Download DeepWeeds again');code(src['data'],'data')
md('''
## Step 3. Build the splits
- **Fresh-day split (main test):** testing uses the 21 days that no E2 split ever tested. Training uses the other 39 days.
- Negative is capped at 560 training and 600 test photos. The three repeats use the same days, but a different random seed and different validation and Negative photos.
- The three E2 splits are rebuilt too, for the extra check in Step 7.
''')
s=src['splits']
i=s.index('    pd.concat([v.assign(part=k)'); j=s.index('\n',i); s=s[:i]+s[j+1:]          # do not write the E1/E2 split files again
i=s.index('df[df.Filename.isin(BOX)]'); j=s.index('\n',i); s=s[:i]+s[j+1:]
s=swap(s,'pd.DataFrame(rows)','')
code(s.strip()+'''

FRESH_NEG_TRAIN, FRESH_NEG_TEST = 560, 600
fresh_days = set(df.day) - set().union(*TEST_DAYS.values())
def make_fresh(rep):
    rng = np.random.RandomState(500 + rep); is_test = df.day.isin(fresh_days); train, test = [], []
    for lab, g in df.groupby("Label"):
        tr, te = g[~is_test[g.index]], g[is_test[g.index]]
        if lab == 8:
            tr, te = tr.loc[rng.permutation(tr.index)[:FRESH_NEG_TRAIN]], te.loc[rng.permutation(te.index)[:FRESH_NEG_TEST]]
        train.append(tr); test.append(te)
    train, val = add_validation(pd.concat(train), rng)
    return {"train": train, "val": val, "test": pd.concat(test)}
for rep in (1, 2, 3):
    s = SPLITS["fresh", rep] = make_fresh(rep)
    assert not (set(s["train"].day) | set(s["val"].day)) & set(s["test"].day), "a day is shared between training and testing"
    assert not set(s["train"].Filename) & set(s["val"].Filename)
s = SPLITS["fresh", 1]
print(len(fresh_days), "fresh test days |", {k: len(v) for k, v in s.items()})
pd.DataFrame({"training photos": s["train"].Species.value_counts(), "test photos": s["test"].Species.value_counts(), "test days": s["test"].groupby("Species").day.nunique()})''','splits')
md('''
## Step 4. Models, the two recipes and training code
Models, epochs, learning rates and photo size are the same as in E1 and E2. Only the light and colour changes differ. Both recipes use the same photos and the same random seed in each repeat.

The random colour cast multiplies red, green and blue by separate amounts (up to about 28% up or 22% down). This is wide enough to cover the colour differences between the 39 training days.
''')
t=src['train']
t=swap(t,'TEST_TF = T.Compose','''class ColourCast:
    """Multiply red, green and blue by separate random amounts, like light on another day."""
    def __init__(self, strength): self.strength = strength
    def __call__(self, x): return (x * torch.exp((2 * torch.rand(3, 1, 1) - 1) * self.strength)).clamp(0, 1)

LIGHT_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.ColorJitter(0.4, 0.4, 0.4), T.RandomGrayscale(0.2), T.ToTensor(), ColourCast(0.25), NORM])
RECIPES = {"usual": TRAIN_TF, "light": LIGHT_TF}
TEST_TF = T.Compose''')
t=swap(t,'def loader(table, train):','def loader(table, train, recipe="usual"):')
t=swap(t,'TRAIN_TF if train else TEST_TF','RECIPES[recipe] if train else TEST_TF')
t=swap(t,'def train_run(model_name, kind, rep):','def train_run(model_name, kind, rep, recipe):')
t=swap(t,'run = f"{timm_safe(model_name)}_{kind}_{rep}"','run = f"{timm_safe(model_name)}_{kind}_{recipe}_{rep}"')
t=swap(t,'done = OUT / f"{run}.json"','done = E5 / f"{run}.json"')
t=swap(t,'loader(s["train"], True)','loader(s["train"], True, recipe)')
t=swap(t,'table.to_csv(OUT / ','table.to_csv(E5 / ')
i=t.index('    torch.save(best_state'); j=t.index('\n',i); t=t[:i]+t[j+1:]                 # 36 more model files would fill a free Drive
t=swap(t,'dict(model=model_name, split=kind,','dict(model=model_name, recipe=recipe, split=kind,')
code(t,'train')
md('### See the two recipes\nThe same photo, changed six times by each recipe.')
code('''
f = SPLITS["fresh", 1]["train"].query("Label == 1").Filename.iloc[0]
fig, axes = plt.subplots(2, 6, figsize=(13, 4.6))
for row, (name, tf) in zip(axes, RECIPES.items()):
    for ax in row:
        x = tf(Image.open(PATHS[f]).convert("RGB")) * torch.tensor(NORM.std)[:, None, None] + torch.tensor(NORM.mean)[:, None, None]
        ax.imshow(x.permute(1, 2, 0).clamp(0, 1).numpy()); ax.axis("off")
    row[0].set_title(f"{name} recipe", loc="left")
plt.tight_layout(); plt.savefig(E5 / "e5_recipes.png", dpi=150); plt.show()
''','look')
md('## Step 5. Main test: both recipes on the fresh days\n24 runs, about 1.5 to 2 hours in total on a T4 GPU (an estimate from your E2 times).')
code('''
for rep in (1, 2, 3):
    for name in MODELS:
        for recipe in RECIPES:
            train_run(name, "fresh", rep, recipe)
''','main')
md('''
## Step 6. Result
The intervals resample whole photo days, 5,000 times, as in E1 and E2. The verdict is printed only when all 24 runs are finished.
''')
code('''
def f1_scores(c):
    """Macro-F1 from confusion tables (..., 9, 9). A class with no test photos is left out."""
    tp, true, size = np.einsum("...ii->...i", c), c.sum(-1), c.sum(-1) + c.sum(-2)
    return 100 * np.nanmean(np.where(true > 0, 2 * tp / np.maximum(size, 1e-9), np.nan), -1)

def compare(pairs, draws=5000):
    """pairs: {(model, repeat): (usual predictions, light predictions)}. Returns one table with day-resampled intervals."""
    days = sorted(set().union(*[set(t.Filename.str[:8]) for p in pairs.values() for t in p])); at = {d: i for i, d in enumerate(days)}
    W = np.random.default_rng(0).multinomial(len(days), np.ones(len(days)) / len(days), size=draws).astype(float)
    point, boot = {}, {}
    for (m, rep), two in pairs.items():
        for recipe, t in zip(("usual", "light"), two):
            c = np.zeros((len(days), 81)); np.add.at(c, (t.Filename.str[:8].map(at).to_numpy(), (t.Label * 9 + t.pred).to_numpy()), 1)
            point.setdefault((m, recipe), []).append(f1_scores(c.sum(0).reshape(9, 9)))
            boot.setdefault((m, recipe), []).append(f1_scores((W @ c).reshape(-1, 9, 9)))
    point = {k: np.mean(v) for k, v in point.items()}; boot = {k: np.mean(v, 0) for k, v in boot.items()}
    names = [m for m in MODELS if (m, "usual") in point]
    for r in ("usual", "light"):
        point["Average", r] = np.mean([point[m, r] for m in names]); boot["Average", r] = np.mean([boot[m, r] for m in names], 0)
    rows = []
    for m in names + ["Average"]:
        low, high = np.percentile(boot[m, "light"] - boot[m, "usual"], [2.5, 97.5])
        rows.append(dict(model=m, usual=point[m, "usual"], light=point[m, "light"], gain=point[m, "light"] - point[m, "usual"], low=low, high=high))
    return pd.DataFrame(rows).set_index("model")

def saved(folder, run): 
    p = folder / f"{run}_predictions.csv"; return pd.read_csv(p) if p.exists() else None
pairs = {}
for m in MODELS:
    for rep in (1, 2, 3):
        two = [saved(E5, f"{timm_safe(m)}_fresh_{r}_{rep}") for r in RECIPES]
        if all(t is not None for t in two):
            assert (two[0].Filename == two[1].Filename).all(); pairs[m, rep] = two
print(f"{2 * len(pairs)} of 24 runs are ready to compare")
if pairs:
    main = compare(pairs); main.to_csv(E5 / "e5_main.csv")
    print("New-day macro-F1 on the fresh days (%), and the gain in points with its 95% interval"); display(main.round(1))
    fig, ax = plt.subplots(figsize=(7.5, 3.4)); y = np.arange(len(main))[::-1]
    ax.errorbar(main.gain, y, xerr=[(main.gain - main.low).clip(lower=0), (main.high - main.gain).clip(lower=0)], fmt="o", color="#1F4D36", capsize=3)
    ax.axvline(0, color="black", lw=1); ax.axvline(3, color="#B85512", lw=1, ls="--", label="H4 limit: 3 points"); ax.set_yticks(y, main.index)
    ax.set_xlabel("Gain in new-day macro-F1 from the light recipe (points)"); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1)); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(E5 / "e5_gain.png", dpi=200); plt.show()
    if len(pairs) == 12:
        a = main.loc["Average"]
        print(f"H4 (average gain of at least 3 points, interval above 0): {'supported' if a.gain >= 3 and a.low > 0 else 'not supported'} | gain {a.gain:.1f}, interval {a.low:.1f} to {a.high:.1f}")
    else: print("H4 is decided when all 24 runs are finished.")
''','results')
md('''
## Step 7. Extra check: the light recipe on the E2 days
12 more runs (about 1.2 hours), compared with the E2 scores you already have. These days were looked at before, so this check does **not** decide H4. You can run it on another day.
''')
code('''
for rep in (1, 2, 3):
    for name in MODELS:
        train_run(name, "newday", rep, "light")

pairs2 = {}
for m in MODELS:
    for rep in (1, 2, 3):
        old, new = saved(OUT, f"{timm_safe(m)}_newday_{rep}"), saved(E5, f"{timm_safe(m)}_newday_light_{rep}")
        if old is None or new is None: print("missing:", m, rep); continue
        old, new = [t.sort_values("Filename").reset_index(drop=True) for t in (old, new)]
        assert old.Filename.equals(new.Filename), "The test photos differ from E2. Send this message to the project."
        pairs2[m, rep] = (old, new)
if pairs2:
    extra = compare(pairs2); extra.to_csv(E5 / "e5_extra_e2_days.csv"); display(extra.round(1))
''','extra')
md('''
## What to do next
Send the output of Step 6 to the project (and Step 7, if you ran it). Everything is saved in `deepweeds_results/e5`.

Dataset: Olsen et al. (2019), *DeepWeeds*, Scientific Reports 9, 2058. CC BY 4.0.
''')
nb=nf.v4.new_notebook(cells=C,metadata={'accelerator':'GPU','colab':{'provenance':[]},'kernelspec':{'name':'python3','display_name':'Python 3'}})
nf.validate(nb);nf.write(nb,sys.argv[2])
