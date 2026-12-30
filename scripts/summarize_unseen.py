"""Tables of the hoi_gen experiment (outputs/value): arms against each other, per fold, object and seed.

    python scripts/summarize_unseen.py            # prints the tables, writes outputs/value/results.json
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("outputs/value")
OURS = ("contact", "place", "upright", "joint", "success", "map_match")
STANDARD = ("Acc_top1", "FID", "IV", "ID", "CR")
ARMS = ("arctic", "tenth", "unrelated", "full", "refined", "refined_unrelated")


def per_object(scores, kind):
    return {name: row for name, row in scores[kind].items() if name != "all"}


def main():
    ours, held, standard, real, refit, refit_standard = (defaultdict(dict) for _ in range(6))
    for run in sorted((ROOT / "runs").glob("main_*")):
        fold, arm, seed = re.fullmatch(r"main_([ABC])_(\w+)_s(\d+)", run.name).groups()
        if not (run / "test_5x/scores.json").exists() or not (run / "heldout_test/scores.json").exists():
            continue
        scores = json.loads((run / "test_5x/scores.json").read_text())
        ours[fold, arm][int(seed)] = per_object(scores, "generated")
        real[fold] = per_object(scores, "real")
        scores = json.loads((run / "heldout_test/scores.json").read_text())
        held[fold, arm][int(seed)] = per_object(scores, "generated")
        real["heldout"] = per_object(scores, "real")
        if (run / "test_5x/metrics.json").exists():
            metrics = json.loads((run / "test_5x/metrics.json").read_text())
            standard[fold, arm][int(seed)] = {k: metrics["generated"][k]["mean"] for k in STANDARD}
            real["standard", fold] = {k: metrics["gt"].get(k, {}).get("mean") for k in STANDARD}
        if (run / "test_5x_refit/metrics.json").exists():  # scripts/refit_samples.py
            refit[fold, arm][int(seed)] = per_object(
                json.loads((run / "test_5x_refit/scores.json").read_text()), "generated"
            )
            metrics = json.loads((run / "test_5x_refit/metrics.json").read_text())
            refit_standard[fold, arm][int(seed)] = {k: metrics["generated"][k]["mean"] for k in STANDARD}

    def mean(objects, key):
        values = [row[key] for row in objects.values() if row[key] is not None]
        return float(np.mean(values)) if values else float("nan")

    def line(label, values, width=9):
        print(f"{label:34s}" + "".join(f"{v:>{width}.2f}" if np.isfinite(v) else f"{'-':>{width}}" for v in values))

    for title, table, keys in (("UNSEEN ARCTIC OBJECTS", ours, OURS), ("100 HELD-OUT HOI_GEN OBJECTS", held, OURS)):
        print(f"\n{title} (objects equally weighted)\n{'':34s}" + "".join(f"{k:>9s}" for k in keys))
        for fold in "ABC":
            for arm in ARMS:
                for seed, objects in sorted(table[fold, arm].items()):
                    line(f"{fold} {arm} seed {seed}", [mean(objects, k) for k in keys])
            if title.startswith("UNSEEN") and real[fold]:
                line(f"{fold} real motion", [mean(real[fold], k) for k in keys])
        if title.startswith("100"):
            line("real motion", [mean(real["heldout"], k) for k in keys])
    print(f"\nSTANDARD METRICS\n{'':34s}" + "".join(f"{k:>9s}" for k in STANDARD))
    for fold in "ABC":
        for arm in ARMS:
            for seed, values in sorted(standard[fold, arm].items()):
                line(f"{fold} {arm} seed {seed}", [values[k] for k in STANDARD])
        if real["standard", fold]:
            line(f"{fold} real motion", [v if v is not None else np.nan for v in real["standard", fold].values()])

    print(f"\nAFTER THE REFIT OF THE SAMPLES\n{'':34s}" + "".join(f"{k:>9s}" for k in OURS[:5] + STANDARD))
    for fold in "ABC":
        for arm in ARMS:
            for seed, objects in sorted(refit[fold, arm].items()):
                values = [mean(objects, k) for k in OURS[:5]]
                line(f"{fold} {arm} seed {seed}", values + [refit_standard[fold, arm][seed][k] for k in STANDARD])

    print("\nPER OBJECT, full - arctic (mean over seeds present in both arms)\n" + " " * 34 + "".join(f"{k:>9s}" for k in OURS))
    for fold in "ABC":
        both = sorted(set(ours[fold, "full"]) & set(ours[fold, "arctic"]))
        for name in real[fold] if both else ():
            difference = []
            for key in OURS:
                pairs = [(ours[fold, "full"][s][name][key], ours[fold, "arctic"][s][name][key]) for s in both]
                pairs = [a - b for a, b in pairs if a is not None and b is not None]
                difference.append(np.mean(pairs) if pairs else np.nan)
            line(f"{fold} {name} ({len(both)} seeds)", difference)

    rng = np.random.default_rng(0)
    print("\nHELD-OUT HOI_GEN, full - arctic, mean over runs [95% interval over objects]")
    keys = [(f, s) for f in "ABC" for s in set(held[f, "full"]) & set(held[f, "arctic"])]
    for key in OURS if keys else ():
        names = [n for n, row in real["heldout"].items() if row[key] is not None]
        gain = np.array([[held[f, "full"][s][n][key] - held[f, "arctic"][s][n][key] for n in names] for f, s in keys]).mean(0)
        boot = gain[rng.integers(0, len(gain), (10000, len(gain)))].mean(1)
        print(f"  {key:10s} {gain.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}] ({len(names)} objects)")

    plain = lambda table: {" ".join(map(str, k)) if isinstance(k, tuple) else k: v for k, v in table.items() if v}
    (ROOT / "results.json").write_text(json.dumps(
        {"unseen": plain(ours), "heldout": plain(held), "standard": plain(standard), "real": plain(real),
         "refit": plain(refit), "refit_standard": plain(refit_standard)}, indent=1
    ))


if __name__ == "__main__":
    main()
