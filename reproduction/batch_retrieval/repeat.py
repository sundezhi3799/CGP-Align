import numpy as np, pandas as pd, sys
from collections import defaultdict

seed = int(sys.argv[1])
R = 100
rng = np.random.default_rng(24000 + seed)
for kind in ["gene", "compound"]:
    x = pd.read_csv(f"x{seed}{kind}.csv", dtype=str)
    z = np.load(f"z{seed}{kind}.npy")
    assert np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
    E, S, B, P, W = [
        x[k].values
        for k in [
            "entity_index",
            "Metadata_Source",
            "Metadata_Batch",
            "Metadata_Plate",
            "Metadata_Well",
        ]
    ]
    assert x.groupby("entity_index").jcp2022_id.nunique().max() == 1
    assert x.groupby("jcp2022_id").entity_index.nunique().max() == 1
    data = []
    for m, t in x.groupby("perturbation_modality"):
        members = t.groupby("entity_index").groups
        for (s, b), g in t.groupby(["Metadata_Source", "Metadata_Batch"]):
            groups = g.groupby("entity_index").groups
            n = len(groups)
            if n <= 10:
                continue
            ix = g.index.to_numpy()
            eligible = {}
            for e, v in groups.items():
                if len(v) < 2 or len(set(P[v])) < 2:
                    continue
                for k in ["source", "batch"]:
                    other = [
                        i
                        for i in members[e]
                        if (S[i] != s if k == "source" else S[i] == s and B[i] != b)
                    ]
                    if other:
                        eligible[e, k] = other
            if not eligible:
                continue
            gallery = np.array([rng.choice(v, R) for v in groups.values()]).T
            assert (
                np.all(S[gallery] == s)
                and np.all(B[gallery] == b)
                and np.all(E[gallery] == np.array(list(groups)))
            )
            pairs = []
            for j, (e, v) in enumerate(groups.items()):
                for k in ["batch", "source"]:
                    if (e, k) not in eligible:
                        continue
                    pos = gallery[:, j]
                    q = rng.choice(eligible[e, k], R)
                    w = np.empty(R, int)
                    for p in np.unique(P[pos]):
                        mask = P[pos] == p
                        w[mask] = rng.choice(v[P[v] != p], mask.sum())
                    assert (
                        np.all(E[w] == E[pos])
                        and np.all(E[q] == E[pos])
                        and np.all(P[w] != P[pos])
                    )
                    assert (
                        np.all(S[q] != s)
                        if k == "source"
                        else np.all((S[q] == s) & (B[q] != b))
                    )
                    pairs.append((e, k, j, pos, q, w))
            a = np.stack([v[4] for v in pairs] + [v[5] for v in pairs], axis=1)
            pool, inv = np.unique(a, return_inverse=True)
            assert np.intersect1d(a, gallery).size == 0 or np.all(
                [not np.intersect1d(q, l).size for q, l in zip(a, gallery)]
            )
            v = z[pool] @ z[ix].T
            loc = pd.Index(ix).get_indexer(gallery.ravel()).reshape(gallery.shape)
            jj = np.array([v[2] for v in pairs] * 2)
            hits = []
            for qi, gi in zip(inv.reshape(a.shape), loc):
                vals = v[qi[:, None], gi]
                true = vals[np.arange(len(qi)), jj, None]
                above = (vals > true).sum(1)
                ties = (vals == true).sum(1)
                hits.append(
                    np.stack(
                        [np.clip((k - above) / ties, 0, 1) for k in [1, 10]], axis=1
                    )
                )
            hits = np.array(hits)
            for j, (e, k, _, pos, q, w) in enumerate(pairs):
                data.append(
                    pd.DataFrame(
                        dict(
                            seed=seed,
                            draw=np.arange(R),
                            modality=m,
                            contrast=k,
                            entity=e,
                            source=s,
                            batch=b,
                            N=n,
                            cross=hits[:, j, 1],
                            within=hits[:, j + len(pairs), 1],
                            top1=hits[:, j, 0],
                            w1=hits[:, j + len(pairs), 0],
                            sameq=W[q] == W[pos],
                            samew=W[w] == W[pos],
                            positive=pos,
                            query=q,
                            control=w,
                        )
                    )
                )
    print(seed, kind, len(data), flush=True)
    pd.concat(data, ignore_index=True).to_csv(
        f"audit_{seed}_{kind}.csv.gz",
        index=False,
        compression=dict(method="gzip", compresslevel=1),
    )
