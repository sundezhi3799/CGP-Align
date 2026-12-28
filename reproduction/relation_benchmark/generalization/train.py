"""Fixed C=1, training-only PCA and complete cross-modal outer products."""

import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import json, hashlib, warnings, argparse, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from concurrent.futures import ProcessPoolExecutor, as_completed

R = Path(__file__).resolve().parent
F = R.parent / "features"
S = R / "matched_splits"
O = R / "results"
METHODS = [
    "RDKit",
    "RDKit-Morgan",
    "Morgan2048",
    "AtomPair2048",
    "Avalon1024",
    "NYAN",
    "ChemBERTa",
    "MoLFormer",
    "NYAN+RDKit",
    "ChemBERTa+RDKit",
    "MoLFormer+RDKit",
    "CGP-Align_ESM2",
    "CGP-Align+RDKit_ESM2",
    "CGP-Align_aligned",
    "CGP-Align+RDKit_aligned",
]
DIM = int(os.environ.get("RELATION_DIM", 32))
assert DIM in [32, 64]
O = R / ("results" + str(DIM))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def metrics(y, p):
    return {
        "auprc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
    }


def query_ap(pairs, y, score):
    vals = []
    for ci in np.unique(pairs[:, 0]):
        ix = pairs[:, 0] == ci
        if 0 < y[ix].sum() < ix.sum():
            vals.append(average_precision_score(y[ix], score[ix]))
    return float(np.mean(vals))


def one_split(file, features=None, output=None, dimension=None, methods=None):
    global F, O, DIM, METHODS
    if features is not None:
        F = Path(features)
    if output is not None:
        O = Path(output)
    if dimension is not None:
        DIM = dimension
    if methods is not None:
        METHODS = methods
    graph, seed, source = file.stem.split("_")
    seed = int(seed)
    z = np.load(file)
    projection = {}
    proof = {}
    records = []

    def raw(key):
        if key == "CGP":
            return np.load(F / f"CGP_{seed}.npy")
        if key == "CGP_gene":
            return np.load(F / f"CGP_gene_{seed}.npy")
        if key.endswith("+RDKit"):
            return np.c_[raw(key[:-6]), raw("RDKit")]
        return np.load(F / (key + ".npy"))

    def projected(key, axis):
        if key in projection:
            return projection[key]
        x = raw(key)
        x = np.asarray(x, np.float64)
        x[~np.isfinite(x)] = np.nan
        ids = np.unique(z["train_pairs"][:, axis])
        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        tr = imp.fit_transform(x[ids])
        sc = StandardScaler()
        tr = sc.fit_transform(tr)
        pca = PCA(
            n_components=DIM,
            whiten=True,
            svd_solver="randomized",
            iterated_power=7,
            random_state=41,
        )
        pca.fit(tr)
        assert np.min(pca.explained_variance_) > 1e-10, (file.name, key)
        a = pca.transform(sc.transform(imp.transform(x))).astype(np.float32)
        assert np.isfinite(a).all()
        projection[key] = a
        proof[key] = {
            "raw_dim": x.shape[1],
            "training_entities": len(ids),
            "explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        }
        return a

    # Both endpoint marginals must be exactly matched in all three partitions.
    for split in ["train", "val", "test"]:
        p = z[split + "_pairs"]
        y = z[split + "_y"]
        assert y.sum() * 2 == len(y)
        for axis in [0, 1]:
            assert np.array_equal(np.sort(p[y == 1, axis]), np.sort(p[y == 0, axis]))
    tr = z["train_pairs"]
    yt = z["train_y"]
    te = z["test_pairs"]
    y = z["test_y"]
    counts = np.bincount(tr[yt == 1, 1], minlength=len(raw("ESM2")))
    deg = counts[te[:, 1]]
    dm = metrics(y, deg)
    assert abs(dm["auprc"] - 0.5) < 1e-12 and abs(dm["auroc"] - 0.5) < 1e-12
    for method in METHODS:
        dest = O / (file.stem + "_" + method + ".json")

        t0 = time.time()
        if method.startswith("CGP-Align"):
            ck = "CGP+RDKit" if "+RDKit" in method else "CGP"
            gk = "ESM2" if method.endswith("_ESM2") else "CGP_gene"
        else:
            ck = method
            gk = "ESM2"
        c, g = projected(ck, 0), projected(gk, 1)

        def features(pairs):
            a = c[pairs[:, 0]]
            b = g[pairs[:, 1]]
            return np.c_[a, b, np.einsum("bi,bj->bij", a, b).reshape(len(a), -1)]

        x = features(tr)
        sc = StandardScaler()
        x = sc.fit_transform(x).astype(np.float64)
        model = LogisticRegression(
            C=1.0, max_iter=3000, solver="lbfgs", class_weight="balanced", tol=1e-4
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, yt)
        cw = [
            str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
        ]
        score = model.predict_proba(sc.transform(features(te)).astype(np.float64))[:, 1]
        val = model.predict_proba(
            sc.transform(features(z["val_pairs"])).astype(np.float64)
        )[:, 1]
        rec = {
            "graph": graph,
            "seed": seed,
            "source": source,
            "method": method,
            "gene_feature": gk,
            "compound_feature": ck,
            "readout": f"{DIM}+{DIM}+{DIM}x{DIM} full outer product",
            "C": 1.0,
            "features": x.shape[1],
            "n_iter": int(model.n_iter_[0]),
            "warnings": cw,
            "split_sha256": sha(file),
            "seconds": time.time() - t0,
            **metrics(y, score),
            "macro_query_ap": query_ap(te, y, score),
            "validation": metrics(z["val_y"], val),
            "projection": {k: proof[k] for k in [ck, gk]},
        }
        if file.parent.parent.name == "compound":
            sub = R / "unseen/splits" / file.name
            z2 = np.load(sub)
            for k in ["train_pairs", "train_y", "val_pairs", "val_y"]:
                assert np.array_equal(z[k], z2[k])
            te2 = z2["test_pairs"]
            y2 = z2["test_y"]
            extra = model.predict_proba(sc.transform(features(te2)).astype(np.float64))[
                :, 1
            ]
            dest2 = O.parent / "unseen" / dest.name
            np.savez_compressed(dest2.with_suffix(".npz"), y=y2, score=extra)
            dest2.write_text(
                json.dumps(
                    dict(
                        rec,
                        macro_query_ap=query_ap(te2, y2, extra),
                        split_sha256=sha(sub),
                        **metrics(y2, extra),
                    ),
                    indent=2,
                )
            )
        np.savez_compressed(dest.with_suffix(".npz"), y=y, score=score)
        dest.write_text(json.dumps(rec, indent=2))
        records.append(rec)
        print("DONE", file.stem, method, round(rec["auprc"], 4), flush=True)
        if cw:
            raise RuntimeError(("Nonconvergence requires review", dest.name))
    (O / (file.stem + "_COMPLETE")).write_text("complete")
    return records


def work(job):
    f, features, out = job
    return len(one_split(f, features, out / f.parent.parent.name, 32, METHODS[:13]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    for line in (R / "feature_hashes.txt").read_text().splitlines():
        digest, name = line.split()
        if (
            name.startswith("features/")
            and sha(args.features / Path(name).name) != digest
        ):
            raise ValueError(name)
    files = sorted(
        f
        for scenario in ["compound", "gene"]
        for f in (R / scenario / "splits").glob("*.npz")
    )
    if len(files) != 60:
        raise ValueError("Expected 60 training splits")
    for k in ["compound", "gene", "unseen"]:
        (args.output / k).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        count = sum(pool.map(work, [(f, args.features, args.output) for f in files]))
    if count != 780:
        raise ValueError(count)
    rows = []
    for k in ["compound", "gene", "unseen"]:
        for f in files:
            if f.parent.parent.name != ("compound" if k == "unseen" else k):
                continue
            for method in METHODS[:13]:
                row = json.loads(
                    (args.output / k / (f.stem + "_" + method + ".json")).read_text()
                )
                rows.append(dict(scenario=k, **row))
    cols = pd.read_csv(
        R.parents[1] / "figures/figure4/source_data/metrics.csv", nrows=0
    ).columns
    pd.DataFrame(rows)[cols].to_csv(args.output / "metrics.csv", index=False)
