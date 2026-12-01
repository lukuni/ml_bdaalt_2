"""Retrain the app's models, based on the paper's findings (colour + texture features only, no HOG).

Paper (Хоролмаагийн Дэлгэр, Ч. Оюумаа): PlantVillage colour images, 15 classes, <=300 per class (seed 42) -> 4,327 images,
stratified 70/30 split, 163 colour+texture features at 128x128, 5-fold CV, best models: Gradient boosting
(HistGradientBoosting, learning rate 0.1) and Random forest (300 trees).

The app additionally trains on 2 augmented phone-like copies of each training image (blur, JPEG, light, framing),
evaluated on a clean 30% test split of this sample (not the paper's sample), plus a degraded copy of it.
"""
import io, json, sys, time, numpy as np
from PIL import Image, ImageFilter, ImageEnhance
sys.path.insert(0, ".")
from feat_py import features
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, GroupKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = "/home/claude/data/pv/"
S = json.load(open("image_list.json"))
classes = S["classes"]; paths = [p for p, _ in S["items"]]; y = np.array([c for _, c in S["items"]])
idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
print("train", len(tr), "test", len(te), flush=True)

def load(i): return Image.open(ROOT + paths[i]).convert("RGB").resize((256, 256), Image.BILINEAR)
def feat(im): return features(np.asarray(im))

def augment(im, rng):
    if rng.random() < 0.5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    k = rng.integers(4)
    if k: im = im.rotate(90 * k)
    c = rng.uniform(0.82, 1.0); s = int(256 * c)
    o = (256 - s) // 2 + rng.integers(-(256 - s) // 2, (256 - s) // 2 + 1)
    o2 = (256 - s) // 2 + rng.integers(-(256 - s) // 2, (256 - s) // 2 + 1)
    im = im.crop((o, o2, o + s, o2 + s)).resize((256, 256), Image.BILINEAR)
    if rng.random() < 0.5:
        u = rng.uniform(0.5, 0.9); im = im.resize((int(256 * u),) * 2, Image.BILINEAR).resize((256, 256), Image.BILINEAR)
    if rng.random() < 0.5: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.8, 1.2)); im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.85, 1.15))
    b = io.BytesIO(); im.save(b, "JPEG", quality=int(rng.integers(45, 96))); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")

t = time.time()
F = np.stack([feat(load(i)) for i in idx])
rng = np.random.default_rng(1)
Xa = [F[tr]]; ga = [tr]
for r in range(2):
    Xa.append(np.stack([feat(augment(load(i), rng)) for i in tr])); ga.append(tr)
Xa = np.vstack(Xa); ya = np.concatenate([y[tr]] * 3); ga = np.concatenate(ga)
rng2 = np.random.default_rng(99)
Fte_aug = np.stack([feat(augment(load(i), rng2)) for i in te])
print(f"features done {time.time()-t:.0f}s", flush=True)
np.savez("/home/claude/data/feats.npz", F=F, Xa=Xa, ya=ya, ga=ga, Fte_aug=Fte_aug, tr=tr, te=te, y=y)

def scores(m, X0, X1):
    p0 = m.predict(X0); p1 = m.predict(X1)
    pr, rc, f1, _ = precision_recall_fscore_support(y[te], p0, average="macro")
    return dict(acc=accuracy_score(y[te], p0), prec=pr, rec=rc, f1=f1, acc_aug=accuracy_score(y[te], p1))

res = {}
# ---- 1. clean training data only, paper's algorithms on 163 features (stratified 5-fold CV); not the paper's Table 2
cv = StratifiedKFold(5, shuffle=True, random_state=42)
gb0 = HistGradientBoostingClassifier(learning_rate=0.1, random_state=0)
cv_gb0 = cross_val_score(gb0, F[tr], y[tr], cv=cv); gb0.fit(F[tr], y[tr])
res["paper_gb"] = dict(scores(gb0, F[te], Fte_aug), cv=cv_gb0.mean(), cv_sd=cv_gb0.std())
rf0 = GridSearchCV(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0), {"max_features": ["sqrt", 0.05, 0.1]}, cv=cv)
rf0.fit(F[tr], y[tr])
res["paper_rf"] = dict(scores(rf0, F[te], Fte_aug), cv=rf0.best_score_, cv_sd=float(rf0.cv_results_["std_test_score"][rf0.best_index_]), best=str(rf0.best_params_))
print("paper protocol:", json.dumps(res, indent=1), flush=True)

# ---- 2. app models: same algorithms + hyperparameters, trained with augmented copies (grouped CV)
gcv = GroupKFold(5)
gb = HistGradientBoostingClassifier(learning_rate=0.1, random_state=0)
cv_gb = cross_val_score(gb, Xa, ya, groups=ga, cv=gcv); gb.fit(Xa, ya)
res["app_gb"] = dict(scores(gb, F[te], Fte_aug), cv=cv_gb.mean(), cv_sd=cv_gb.std())
rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0, max_features=rf0.best_params_["max_features"], min_samples_leaf=2)
cv_rf = cross_val_score(rf, Xa, ya, groups=ga, cv=gcv); rf.fit(Xa, ya)
res["app_rf"] = dict(scores(rf, F[te], Fte_aug), cv=cv_rf.mean(), cv_sd=cv_rf.std())
print("app models:", json.dumps({k: res[k] for k in ("app_gb", "app_rf")}, indent=1), flush=True)

# ---- OOD statistics (standardised features, per-class diagonal Gaussian) on the training set
mu = Xa.mean(0); sd = Xa.std(0) + 1e-9
Z = (Xa - mu) / sd
cm = np.stack([Z[ya == c].mean(0) for c in range(len(classes))]); cs = np.stack([Z[ya == c].std(0) + 0.05 for c in range(len(classes))])
def ood(X):
    Zx = (X - mu) / sd
    return np.min(((Zx[:, None, :] - cm[None]) / cs[None]) ** 2, axis=2).mean(axis=2) if False else np.min(np.mean(((Zx[:, None, :] - cm[None]) / cs[None]) ** 2, axis=2), axis=1)
thr = float(np.quantile(ood(Xa), 0.995))
res["ood"] = dict(thr=thr, test=float((ood(F[te]) > thr).mean()), test_aug=float((ood(Fte_aug) > thr).mean()))
print("ood", res["ood"], flush=True)

# ---- export
def export_rf_tree(est):
    t = est.tree_; val = t.value[:, 0, :]; val = val / val.sum(1, keepdims=True)
    v = []
    for i, row in enumerate(val):
        if t.children_left[i] != -1: v.append(0); continue
        nz = [[int(k), round(float(p), 3)] for k, p in enumerate(row) if p > 0.0005]
        v.append(nz[0][0] if len(nz) == 1 else nz)
    return dict(f=t.feature.tolist(), t=[float("%.9g" % x) for x in t.threshold], l=t.children_left.tolist(), r=t.children_right.tolist(), v=v)

def export_gb(m):
    trees = []
    for it in m._predictors:
        row = []
        for p in it:
            n = p.nodes
            row.append(dict(f=n["feature_idx"].tolist(), t=[float(repr(float(x))) for x in n["num_threshold"]],
                            l=[int(a) if not leaf else -1 for a, leaf in zip(n["left"], n["is_leaf"])],
                            r=n["right"].tolist(), v=[round(float(x), 6) if leaf else 0 for x, leaf in zip(n["value"], n["is_leaf"])]))
        trees.append(row)
    return dict(base=np.asarray(m._baseline_prediction).ravel().round(8).tolist(), iters=trees, cls=m.classes_.tolist())

model = dict(classes=classes,
             gb=export_gb(gb),
             rf=dict(trees=[export_rf_tree(e) for e in rf.estimators_], cls=rf.classes_.tolist()),
             ood=dict(mu=mu.tolist(), sd=sd.tolist(), cm=cm.round(6).tolist(), cs=cs.round(6).tolist(), thr=thr),
             metrics={k: {kk: (float(vv) if not isinstance(vv, str) else vv) for kk, vv in v.items()} for k, v in res.items()},
             n_train=int(len(tr)), n_test=int(len(te)), n_aug=int(len(ya)))
json.dump(model, open("/home/claude/data/model.json", "w"), separators=(",", ":"))
np.save("/home/claude/data/py_gb_te.npy", gb.predict_proba(F[te])); np.save("/home/claude/data/py_rf_te.npy", rf.predict_proba(F[te]))
json.dump(res, open("/home/claude/data/results.json", "w"), indent=1)
print("saved")
