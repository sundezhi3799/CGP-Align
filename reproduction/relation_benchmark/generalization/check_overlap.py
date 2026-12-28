import pandas as pd, numpy as np, json
from pathlib import Path

p = Path(__file__).resolve().parent
r = p.parent
e = pd.read_csv(p / "encoder_membership.csv")
idx = np.arange(len(e))
conn = e.group.to_numpy()
rows = []
for seed in [31, 37, 41]:
    split = {
        name: set(np.flatnonzero(e[f"split_{seed}"] == name))
        for name in ["train", "val", "test"]
    }
    train = split["train"]
    trkeys = set(conn[e[f"train_group_{seed}"]])

    def calc(category, g, source, c):
        u = set(idx[list(c)].tolist())
        rows.append(
            dict(
                seed=seed,
                scope=category,
                graph=g,
                source=source,
                unique_compounds=len(u),
                encoder_train=len(u & train),
                encoder_train_pct=100 * len(u & train) / len(u),
                encoder_val=len(u & split["val"]),
                encoder_test=len(u & split["test"]),
                outside_train=len(u - train),
                outside_train_but_matching_connectivity=sum(
                    conn[i] in trkeys for i in u - train
                ),
            )
        )

    calc("feature_pool", "both", "all", set(range(len(idx))))
    alltest = set()
    allused = set()
    for g in ["broad", "strict"]:
        union = set()
        files = list((r / "matched_splits").glob(f"{g}_{seed}_*.npz"))
        assert len(files) == 5
        for f in sorted(files):
            z = np.load(f)
            test = z["test_pairs"]
            tr = z["train_pairs"]
            v = z["val_pairs"]
            assert not set(map(tuple, test)) & (
                set(map(tuple, tr)) | set(map(tuple, v))
            )
            c = set(test[:, 0])
            union |= c
            allused.update(np.concatenate([tr, v, test])[:, 0])
            calc("test", g, f.stem.split("_")[-1], c)
            rows[-1].update(
                shared_with_classifier_train=len(c & set(tr[:, 0])),
                distinct_test_genes=len(set(test[:, 1])),
                genes_shared_with_classifier_train=len(set(test[:, 1]) & set(tr[:, 1])),
                test_pairs=len(test),
                pairs_with_encoder_train_compounds=sum(
                    int(idx[i] in train) for i in test[:, 0]
                ),
            )
        calc("test_union", g, "all", union)
        alltest |= union
    calc("test_union", "both", "all", alltest)
    calc("all_used", "both", "all", allused)
out = pd.DataFrame(rows)
pd.testing.assert_frame_equal(
    out.reset_index(drop=True),
    pd.read_csv(p / "encoder_overlap.csv"),
    check_dtype=False,
)
print(out[(out.source == "all")].iloc[:, :11].round(2).to_string(index=False))
x = out[out.scope == "test"]
for key in [
    "encoder_train_pct",
    "shared_with_classifier_train",
    "genes_shared_with_classifier_train",
]:
    y = (
        x[key]
        if key == "encoder_train_pct"
        else 100
        * x[key]
        / x["unique_compounds" if key.startswith("shared") else "distinct_test_genes"]
    )
    print(key, y.min(), y.max())
