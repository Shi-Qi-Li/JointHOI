# Processed data contract

JointHOI uses the public [GRAB](https://github.com/otaheri/GRAB) and [ARCTIC](https://github.com/zc-alexfan/arctic) datasets. Data generation, preprocessing, and third-party dataset files are intentionally excluded. Training expects one NumPy archive per dataset plus the object/text metadata used by [Text2HOI](https://github.com/JunukCha/Text2HOI).

## `data.npz`

Required arrays for both datasets:

| Key | Description |
| --- | --- |
| `x_lhand` | Left MANO motion, `[N, T, 99]` or an object array of `[T, 99]` sequences |
| `x_rhand` | Right MANO motion, same layout |
| `x_obj` | Object translation and 6D rotation, `[N, T, 9]` |
| `is_lhand`, `is_rhand` | Per-sequence hand-presence flags |
| `action_name` | Per-sequence action labels |
| `nframes` | Original sequence lengths |
| `lhand_min_dist_raw` | Object-anchor-to-left-hand distances in meters, `[N, T, 1024]` |
| `rhand_min_dist_raw` | Object-anchor-to-right-hand distances in meters, `[N, T, 1024]` |
| `object_name` or `obj_name` | Object key used by `obj.pkl` |

ARCTIC additionally requires `x_obj_angle` with shape `[N, T, 1]`. GRAB may include `proc_obj_name`, which is used only to find text descriptions.

For ARCTIC, `scripts/compute_arctic_dmaps.py` builds this archive and `dmap_stats.npz` from the `data.npz` produced by Text2HOI's preprocessing:

```bash
python scripts/compute_arctic_dmaps.py --source /path/to/Text2HOI/data/arctic/data.npz
```

### Held-out object folds (unseen objects)

`scripts/split_arctic_folds.py` splits that archive into BimArt's three folds. A fold trains on the official training sequences of the other objects and tests on the held-out objects' official test sequences (per object, the first and the last three):

| Fold | Held out | Train clips | Test clips |
| --- | --- | --- | --- |
| A | laptop, notebook, phone, waffleiron | 2234 | 284 |
| B | box, capsulemachine, ketchup, mixer | 2308 | 270 |
| C | microwave, scissors | 3156 | 194 |

BimArt's fold C also holds out espressomachine, which Text2HOI's preprocessing leaves out. Distance-map statistics and sampling weights come from each fold's training clips only.

```bash
python scripts/split_arctic_folds.py --arctic-root /path/to/arctic  # has raw_seqs/ and description/
python train.py --config configs/arctic_fold.yaml fold=A
python scripts/sample_arctic_test.py --config configs/arctic_fold.yaml \
  --data data/arctic/folds/A/data_test.npz \
  --checkpoint outputs/arctic_foldA/last.pth --output-dir outputs/arctic_foldA/test fold=A
```

Text2HOI's released `pointfeat.pth` was trained together with its contact estimator on every object. For a strict unseen-object test, train it on the fold's training clips and set `pointnet_checkpoint`.

### Unseen objects: point order, object points and hoi_gen

A distance map has one value per object point, in the archive's point order. That order is arbitrary for each object and the default model cannot see it, so its maps are noise on objects it was not trained on. These options fix that. They are off by default and leave archives and object frames unchanged:

| Option | Effect |
| --- | --- |
| `dataset.point_order_path` | One shared point order for all objects, from `scripts/order_points.py` |
| `dataset.object_up_path` | Each object's resting "up", from `scripts/object_up.py` |
| `model.object_points=true` | Coordinates of all points, moving-part flags and "up" become model inputs |
| `model.pointwise_maps=true` | Alternative to the shared order: map weights computed from each point's position |
| `train.gpu_data=true` | Keeps the archive on the GPU (about 3x faster, uses TF32) |
| `train.arctic_only_from=N` | Leaves hoi_gen out from step N on (needs `train.gpu_data`) |
| `train.final_model_only=true` | With `train.only_final`, saves weights only; cannot be resumed |

`scripts/build_hoigen_folds.py --adapt --refine hoigen_data=arctic_hoigen_refined` improves the hoi_gen clips (`scripts/refine_hoigen.py`): open and close clips are stretched towards the object's joint limit, and hands are refitted on resized objects. This is the best hoi_gen data so far; write its sampling weights with `scripts/build_hoigen_arms.py --root data/arctic_hoigen_refined`. `scripts/refit_samples.py --run <run>` moves the hands of generated clips out of the object after sampling, using only the clip's own distance map. Apply it to every model you compare.

`scripts/build_hoigen_arms.py` sets aside 160 hoi_gen objects and writes the sampling weights of the arms `full`, `tenth` and `unrelated`. `scripts/score_unseen.py` measures contact, whether the right part is held, orientation and joint motion.

```bash
H=data/arctic_hoigen_adapted
python scripts/order_points.py $H/obj.pkl && python scripts/object_up.py && python scripts/build_hoigen_arms.py
python train.py --config configs/arctic_hoigen_fold.yaml fold=A arm=full hoigen_data=arctic_hoigen_adapted \
  dataset.point_order_path=$H/point_order.npz dataset.object_up_path=$H/object_up.npz model.object_points=true \
  train.gpu_data=true train.arctic_only_from=40000 output_dir=outputs/hoigen_foldA_full
python scripts/sample_arctic_test.py --config outputs/hoigen_foldA_full/config.yaml --data data/arctic/folds/A/data_test.npz \
  --checkpoint outputs/hoigen_foldA_full/step_60000.pth --output-dir outputs/hoigen_foldA_full/test_5x --repeats 5
python scripts/score_unseen.py --run outputs/hoigen_foldA_full --samples test_5x --data data/arctic/folds/A/data_test.npz
```

## `dmap_stats.npz`

The four scalar keys are `ldmap_min`, `ldmap_max`, `rdmap_min`, and `rdmap_max`. Training maps each hand's raw distances to `[-1, 1]` independently and clips outliers to that interval.

The public configurations use the front-aligned crop (`random_start: false`). If random cropping is enabled, provide statistics computed with the same protocol and change `stats_path` accordingly.

## `obj.pkl`

Expected keys are `object_name`, `obj_pcs`, `obj_pc_normals`, `point_sets`, and optionally `obj_path` and `obj_pc_top`. Each point cloud must contain the same 1024 anchors used to compute the distance maps. `obj_pc_top` is needed for articulated ARCTIC objects.

## `text.json`

Maps canonical prompt keys to lists of text descriptions. If a key is missing, the loader falls back to a deterministic template.
