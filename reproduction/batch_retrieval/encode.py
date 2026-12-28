"""Encode held-out profiles from the released models and prepared inputs."""

from pathlib import Path
import sys, json, torch, numpy as np, pandas as pd, hashlib, argparse, os

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "scripts"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--artifacts", type=Path, required=True)
parser.add_argument(
    "--plates", type=Path, default=Path(__file__).resolve().with_name("plates.csv")
)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
root = args.artifacts.resolve()
plate = pd.read_csv(
    args.plates,
    dtype=str,
    usecols=["Metadata_Plate", "Metadata_Source", "Metadata_Batch"],
)
manifest = json.loads(
    (repo / "configs/downloads/final_artifacts_20260920.json").read_text()
)
hashes = {v["path"]: v["sha256"] for g in manifest["groups"] for v in g["files"]}
args.output.mkdir(exist_ok=True, parents=True)
os.chdir(args.output)
import train_cgp_align_replicate as c

torch.set_num_threads(4)
for seed in [31, 37, 41]:
    base = root / f"models/seed{seed}/joint"
    path = base / "best_model.pt"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != hashes[path.relative_to(root).as_posix()]
    ):
        raise ValueError(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = json.loads((base / "configuration.json").read_text())
    assert a["profile_source_mode"] == "compound_gene_modality"
    state = {
        k[16:]: v
        for k, v in ck["model_state_dict"].items()
        if k.startswith("profile_encoder.")
    }
    for kind in ["gene", "compound"]:
        folder = root / f"data/seed{seed}" / kind
        x = pd.read_parquet(next(folder.glob("*replicates.parquet")))
        split = json.loads(next(folder.glob("splits*")).read_text())["cold_" + kind]
        x = x[x.entity_index.isin(split["test"])].copy()
        # The compact release renumbers test entities. Restore the original
        # indices before string grouping to preserve the seeded gallery order.
        original = np.load(repo / "reproduction/batch_retrieval/original_indices.npz")[
            f"{kind}_{seed}"
        ]
        if np.array_equal(np.sort(x.entity_index.unique()), np.arange(len(original))):
            x["entity_index"] = original[x.entity_index.to_numpy()]
        if not np.array_equal(np.sort(x.entity_index.unique()), original):
            raise ValueError(f"Unexpected held-out {kind} entities for seed {seed}")
        if "Metadata_Batch" in x:
            x = x.drop(columns=["Metadata_Batch"])
        x = x.merge(
            plate, on=["Metadata_Source", "Metadata_Plate"], how="left", validate="m:1"
        )
        assert (
            len(x) > 0 and x.Metadata_Batch.notna().all() and x.feature_index.is_unique
        )
        f = np.load(next(folder.glob("*replicate_features.npy")), mmap_mode="r")
        model = c.SharedProfileEncoder(
            f.shape[1],
            c.parse_hidden_dims(a["profile_hidden_dims"]),
            a["embed_dim"],
            a["dropout"],
            a["profile_source_adapters"],
            not a["disable_profile_source_embedding"],
            a["profile_source_dropout"],
            3,
            a["profile_input_layernorm"],
            a["profile_feature_dropout"],
            a["profile_mlp_norm"],
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        ids = x.perturbation_modality.map(dict(compound=0, orf=1, crispr=2)).to_numpy()
        with torch.no_grad():
            z = np.vstack(
                [
                    model(
                        torch.from_numpy(
                            c.transform_rows(
                                f,
                                x.feature_index.to_numpy()[i : i + 512],
                                ck[kind + "_profile_normalizer"],
                            )
                        ),
                        torch.tensor(ids[i : i + 512]),
                    ).numpy()
                    for i in range(0, len(x), 512)
                ]
            )
        assert np.isfinite(z).all() and (np.linalg.norm(z, axis=1) > 0).all()
        z = c.l2_normalize_np(z)
        np.save(f"z{seed}{kind}.npy", z)
        x.to_csv(f"x{seed}{kind}.csv", index=False)
        print(seed, kind, z.shape, flush=True)
