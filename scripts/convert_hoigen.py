"""Convert hoi_gen clips to the ARCTIC archive format, with contact-aware MANO hands.

Runs Text2HOI's ``preprocess/hoigen/convert_hoigen.py`` (rows, prompts, features and
object points are its code) with two changes:

* the hands come from hoi_gen's contact-aware MANO refit instead of the older fit that
  BimArt's export used. The object motion must still match that export exactly. The
  hands may differ from it by the refit, so they are only checked loosely;
* everything is written to ``--out-dir``, with ``objects.json`` (each object's kind,
  hinge and stored "up"). Text2HOI's own data is not touched.

Run in the ``text2hoi`` environment on one GPU:

    python scripts/convert_hoigen.py --text2hoi-root /path/to/Text2HOI \
        --bimart-raw /path/to/BimArt/data/hoigen_raw_arctic_original \
        --mano-dir /path/to/hoi_gen_motion_data_mano_contact
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

MANO_DIR = None
HAND_TOLERANCE = 0.03  # meters, refit against the older fit
OBJECT_TOLERANCE = 1e-4  # meters
convert_clip = None


def process_clip(job):
    clip, catalog, raw = job
    source = Path(clip["source_npz"])
    result = convert_clip((
        dict(clip, source_npz=str(MANO_DIR / source.parent.name / source.name)), catalog, raw
    ))
    errors = result["meta"]["check_err"]
    for side in ("left", "right"):
        for part in ("rot", "pose", "trans"):
            errors.pop(f"{side}_{part}")
    return result


def main():
    global MANO_DIR, convert_clip
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text2hoi-root", required=True, type=Path)
    parser.add_argument("--bimart-raw", required=True, type=Path)
    parser.add_argument("--mano-dir", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("data/hoigen"), type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="First N clips only (testing)")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    args.bimart_raw = args.bimart_raw.resolve()  # the converter changes directory
    if (out_dir / "data.npz").exists():
        raise FileExistsError(out_dir / "data.npz")
    MANO_DIR = args.mano_dir.resolve()

    # Loaded by path, because it has this file's module name. It changes to Text2HOI's root.
    path = args.text2hoi_root.resolve() / "preprocess" / "hoigen" / "convert_hoigen.py"
    spec = importlib.util.spec_from_file_location("text2hoi_convert_hoigen", path)
    converter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = converter
    spec.loader.exec_module(converter)

    convert_clip = converter.process_clip
    converter.process_clip = process_clip
    converter.POSE_TOL = HAND_TOLERANCE
    sys.argv = [
        "convert_hoigen.py", "--bimart_raw", str(args.bimart_raw),
        "--out_dir", str(out_dir), "--workers", str(args.workers), "--limit", str(args.limit),
    ]
    converter.main()

    with (out_dir / "clips.jsonl").open() as handle:
        errors = [json.loads(line)["check_err"] for line in handle]
    worst = {key: max(error[key] for error in errors) for key in errors[0]}
    print("largest differences from BimArt's export:", worst)
    if worst["points_vs_bimart"] > OBJECT_TOLERANCE:
        raise ValueError("Object points differ from BimArt's export")

    with open(converter.CATALOG) as handle:
        catalog = {row["uid"].replace("/", "__"): row for row in map(json.loads, handle)}
    objects = {}
    with (args.bimart_raw / "clips.jsonl").open() as handle:
        for clip in map(json.loads, handle):
            frame, row = clip["template_frame"], catalog[clip["folder"]]
            objects[clip["key"]] = {
                "type": row["type"], "family": row["family"], "hinge": frame["hinge"],
                "up": frame["up_template"],
            }
    (out_dir / "objects.json").write_text(json.dumps(objects, indent=1))


if __name__ == "__main__":
    main()
