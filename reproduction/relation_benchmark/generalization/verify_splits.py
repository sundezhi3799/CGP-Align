from pathlib import Path
import numpy as np, pandas as pd, json, hashlib

p = Path(__file__).resolve().parent
r = p.parent
e = pd.read_csv(p / "encoder_membership.csv")
idx = np.arange(len(e))
keys = e.group.to_numpy()
genes = json.loads((r / "gene_symbols.json").read_text())
assert len(set(g.upper() for g in genes)) == len(genes)
known = set()
for f in (r / "matched_splits").glob("*.npz"):
    z = np.load(f)
    for part in ["train", "val", "test"]:
        known.update(map(tuple, z[part + "_pairs"][z[part + "_y"] == 1]))
records = []
for f in sorted((r / "matched_splits").glob("*.npz")):
    graph, seed, src = f.stem.split("_")
    enc = {"test": np.flatnonzero(e[f"split_{seed}"] == "test")}
    seen = set(keys[e[f"seen_group_{seed}"]])
    z = np.load(f)
    for typ in ["compound", "gene", "unseen"]:
        a = np.load(p / typ / "splits" / f.name)
        pairs = set()
        entities = set()
        row = dict(scenario=typ, graph=graph, seed=seed, source=src)
        for part in ["test", "train", "val"]:
            x = a[part + "_pairs"]
            y = a[part + "_y"]
            U = set(map(tuple, x))
            assert len(x) == len(U) and not U & pairs
            pairs.update(U)
            assert set(map(tuple, x[y == 1])) <= known and not known & set(
                map(tuple, x[y == 0])
            )
            for j in [0, 1]:
                assert np.array_equal(np.sort(x[y == 1, j]), np.sort(x[y == 0, j]))
            E = set(x[:, 1]) if typ == "gene" else set(keys[idx[x[:, 0]]])
            assert not E & entities
            entities.update(E)
            original = z[part + "_pairs"][z[part + "_y"] == 1]
            assert set(map(tuple, x[y == 1])) <= set(map(tuple, original))
            if part == "test":
                if typ == "unseen":
                    assert not E & seen and set(idx[x[:, 0]]) <= set(enc["test"])
                    assert set(map(tuple, x[y == 1])) == {
                        (i, j) for i, j in original if keys[idx[i]] not in seen
                    }
                else:
                    assert np.array_equal(x, z["test_pairs"]) and np.array_equal(
                        y, z["test_y"]
                    )
            row[part + "_positives"] = int(y.sum())
            row[part + "_compounds"] = len(set(x[:, 0]))
            row[part + "_genes"] = len(set(x[:, 1]))
        records.append(row)
df = pd.DataFrame(records)
df.seed = df.seed.astype(int)
k = ["scenario", "graph", "seed", "source"]
pd.testing.assert_frame_equal(
    df.set_index(k).sort_index(),
    pd.read_csv(p / "audit.csv")[df.columns].set_index(k).sort_index(),
)
print(len(known), "known pairs;", len(df), "audited splits, all checks passed.")

scores = pd.read_csv(p.parents[1] / "figures/figure4/source_data/metrics.csv")
assert len(scores) == 1170
for (scenario, graph, seed, source), group in scores.groupby(k):
    path = p / scenario / "splits" / f"{graph}_{seed}_{source}.npz"
    assert len(group) == group.method.nunique() == 13
    assert set(group.split_sha256) == {hashlib.sha256(path.read_bytes()).hexdigest()}
