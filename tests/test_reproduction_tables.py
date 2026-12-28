from pathlib import Path
import hashlib
import csv
import unittest

ROOT = Path(__file__).resolve().parents[1] / "reproduction" / "figures"


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ReproductionTables(unittest.TestCase):
    def test_s5_draws(self):
        draws = {}
        for row in read("figureS5/draws.csv"):
            key = tuple(row[col] for col in ("seed", "subset", "modality", "contrast"))
            values = draws.setdefault(key, {})
            i = int(row["draw"])
            self.assertNotIn(i, values)
            values[i] = row
        means = read("figureS5/per_run.csv")
        self.assertEqual(len(means), 45)
        for row in means:
            key = tuple(row[col] for col in ("seed", "subset", "modality", "contrast"))
            self.assertEqual(set(draws[key]), set(range(100)))
            for metric in ("cross", "within", "chance", "top1", "w1", "chance1"):
                mean = sum(float(v[metric]) for v in draws[key].values()) / 100
                self.assertAlmostEqual(mean, float(row[metric]), places=9)

    def test_generalization_scores(self):
        base = ROOT.parent / "relation_benchmark" / "generalization"
        splits = {}
        for row in read("figure4/source_data/metrics.csv"):
            name = "{graph}_{seed}_{source}.npz".format(**row)
            path = base / row["scenario"] / "splits" / name
            if path not in splits:
                splits[path] = (hashlib.sha256(path.read_bytes()).hexdigest(), set())
            digest, methods = splits[path]
            self.assertEqual(row["split_sha256"], digest)
            self.assertNotIn(row["method"], methods)
            methods.add(row["method"])
        self.assertEqual(len(splits), 90)
        self.assertTrue(all(len(s[1]) == 13 for s in splits.values()))

    def test_toxicity_table(self):
        table = read("figure5/source_data/Supplementary_Table_6.csv")
        self.assertEqual(table, read("summary/tox30_all_endpoint_metrics.csv"))
        self.assertEqual(len({v["target"] for v in table}), 30)
        self.assertEqual(len({v["method"] for v in table}), 9)
        self.assertEqual(len({(v["target"], v["method"]) for v in table}), 270)
