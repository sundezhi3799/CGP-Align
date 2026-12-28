import pandas as pd, numpy as np, glob

out = []
for f in sorted(glob.glob("audit_??_*.csv.gz")):
    d = pd.read_csv(f)
    d["chance"] = 10 / d.N
    d["chance1"] = 1 / d.N
    d["diff"] = d.cross - d.within
    for label, mask in [
        ("all", d.N > 10),
        ("matched", d.sameq == d.samew),
        ("different", ~d.sameq & ~d.samew),
        ("N100", d.N >= 100),
    ]:
        keys = ["seed", "modality", "contrast", "draw"]
        cols = [
            "cross",
            "within",
            "chance",
            "diff",
            "top1",
            "w1",
            "chance1",
            "sameq",
            "samew",
        ]
        g = d[mask].groupby(keys + ["entity"])[cols].mean()
        a = g.groupby(level=keys).mean() * 100
        a["entities"] = g.groupby(level=keys).size()
        a["subset"] = label
        out.append(a.reset_index())
df = pd.concat(out)
df.to_csv("draws.csv", index=False)
v = df.groupby(["subset", "modality", "contrast", "seed"])
r = v.mean(numeric_only=True)
r["draw_sd"] = v.cross.std()
r["minNent"] = v.entities.min()
r["maxNent"] = v.entities.max()
r["below_chance"] = (
    (df.cross <= df.chance)
    .groupby([df[t] for t in ["subset", "modality", "contrast", "seed"]])
    .sum()
)
r.to_csv("per_run.csv")
print(
    r.groupby(level=[0, 1, 2])
    .mean()
    .drop(columns=["draw", "diff", "minNent", "maxNent"])
    .round(2)
    .to_string()
)
print(r.loc["all"][["cross", "within", "draw_sd", "entities"]].round(2))
