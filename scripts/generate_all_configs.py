"""Generate per-(dataset, model) yaml configs from reference templates.

Templates live at ``config/_templates/{model_id}.yaml``. For each
combination of dataset (eicu / p12 / mimic3 / mimic4 / activity) and model
(8 entries), this script emits ``config/{dataset}/{model_id}.yaml`` with
the dataloader / shape / feature counts adjusted for that dataset.

Quantization rule (from spec):
    OURS  (final_conditional, final)  → no_quant if available, else quant
    BASELINE (tfm, timegan, timevae, timevqvae, diffusionts, flowts)
                                             → always quant

activity has no fine variant (native fine resolution), so OURS fall back
to quant for it. eicu adds tfm to the no_quant group (see
``NO_QUANT_MODELS_PER_DATASET``).

The hand-tuned yamls under config/<dataset>/ are the source of truth; this
generator is only a starting point for a new dataset/model and OVERWRITES
config/<dataset>/<model>.yaml when run.

Run with::

    python -m scripts.generate_all_configs

40 yamls (8 models × 5 datasets) get written under ``config/{dataset}/``.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
TEMPLATE_DIR = CONFIG_DIR / "_templates"

OURS = {"final_conditional", "final"}
# Per-dataset override of which models go to the no_quant variant. Defaults
# to OURS for new datasets. For eicu, tfm joins the no_quant group (uses
# the 1-min binning at data/datasets/eicu/min, F=11) per spec from user.
NO_QUANT_MODELS_PER_DATASET = {
    "eicu": OURS | {"tfm"},
}

# Templates live at config/_templates/{model_id}.yaml. Each generated config
# lands at config/{dataset_id}/{model_id}.yaml.
MODEL_IDS = (
    "tfm", "timegan", "timevae", "timevqvae", "diffusionts", "flowts",
    "final", "final_conditional",
)

# Per-dataset specs. Every clinical dataset lives at data/datasets/<ds>/{min,hour}
# in the same file layout and is read through EICUDataset(file_prefix=<prefix>):
#   quant    -> <ds>/hour  (T = 24 for eICU, 48 otherwise)   dense baselines
#   no_quant -> <ds>/min   (T = 1440 / 2880)                  OURS (+ tfm on eICU)
# Activity is 228 ticks of 10 ms with no hourly variant.
def _clinical(prefix, F, T_min, T_hour, max_events, max_epochs):
    def ds(root, window, split):
        params = {"data_root": root, "file_prefix": prefix, "window": window,
                  "save2npy": True, "neg_one_to_one": True, "period": split, "split": split}
        if split == "train":
            params["return_labels"] = True
        return params
    def variant(res, T, batch_size):
        root = f"./data/datasets/{prefix}/{res}"
        return {"seq_length": T, "feature_size": F, "max_events": max_events, "batch_size": batch_size,
                "dataloader": {"target": "data.eicu_dataset.EICUDataset",
                               "train_params": ds(root, T, "train"), "test_params": ds(root, T, "test")}}
    return {"num_classes": 2, "max_epochs": max_epochs,
            "quant": variant("hour", T_hour, 128), "no_quant": variant("min", T_min, 256)}


def _activity_params(split):
    params = {"data_root": "./data/datasets/activity", "window": 228, "save2npy": True,
              "neg_one_to_one": True, "period": split, "split": split, "quantize": "none"}
    if split == "train":
        params["return_labels"] = True
    return params


DATASETS = {
    "eicu": _clinical("eicu", 11, 1440, 24, 672, 10000),
    "mimic3": _clinical("mimic3", 28, 2880, 48, 1024, 10000),
    "mimic4": _clinical("mimic4", 28, 2880, 48, 1024, 10000),
    "p12": _clinical("physionet12", 35, 2880, 48, 1024, 10000),
    "activity": {
        "num_classes": 7, "max_epochs": 10000,
        "quant": {"seq_length": 228, "feature_size": 12, "max_events": 600, "batch_size": 256,
                  "dataloader": {"target": "data.activity.ActivityDataset",
                                 "train_params": _activity_params("train"), "test_params": _activity_params("test")}},
        "no_quant": None,  # native fine resolution; single variant
    },
}


def variant_for(model_id: str, dataset_id: str) -> tuple[str, dict]:
    """Pick quant choice based on the dataset's no_quant_models group + availability."""
    ds_spec = DATASETS[dataset_id]
    no_quant_models = NO_QUANT_MODELS_PER_DATASET.get(dataset_id, OURS)
    if model_id in no_quant_models and ds_spec.get("no_quant") is not None:
        return "no_quant", ds_spec["no_quant"]
    return "quant", ds_spec["quant"]


def generate_one(model_id: str, dataset_id: str) -> tuple[dict, str]:
    """Build a single (dataset, model) yaml dict."""
    ref_path = TEMPLATE_DIR / f"{model_id}.yaml"
    ref = yaml.safe_load(ref_path.read_text())
    ds_spec = DATASETS[dataset_id]
    tag, variant = variant_for(model_id, dataset_id)

    cfg = copy.deepcopy(ref)

    # ---- model.params overrides --------------------------------------------
    # Every model family uses seq_length / feature_size. Override only keys the
    # reference yaml actually has; don't insert new ones (would crash __init__).
    mp = cfg.setdefault("model", {}).setdefault("params", {})
    if "seq_length" in mp:
        mp["seq_length"] = variant["seq_length"]
    if "feature_size" in mp:
        mp["feature_size"] = variant["feature_size"]
    # max_events only exists on hierarchical flow models.
    if "max_events" in mp:
        mp["max_events"] = variant["max_events"]
    # num_classes only on conditional / class-aware models.
    if "num_classes" in mp:
        mp["num_classes"] = ds_spec["num_classes"]

    # ---- dataloader overrides ---------------------------------------------
    dl = cfg.setdefault("dataloader", {})
    dl["train_dataset"] = {
        "target": variant["dataloader"]["target"],
        "params": copy.deepcopy(variant["dataloader"]["train_params"]),
    }
    dl["test_dataset"] = {
        "target": variant["dataloader"]["target"],
        "params": copy.deepcopy(variant["dataloader"]["test_params"]),
    }
    dl["batch_size"] = variant["batch_size"]

    # ---- solver.max_epochs ------------------------------------------------
    cfg.setdefault("solver", {})["max_epochs"] = ds_spec["max_epochs"]

    return cfg, tag


def main() -> None:
    written = []
    for dataset_id in DATASETS:
        ds_dir = CONFIG_DIR / dataset_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        for model_id in MODEL_IDS:
            cfg, tag = generate_one(model_id, dataset_id)
            out_path = ds_dir / f"{model_id}.yaml"
            out_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            written.append((out_path, model_id, dataset_id, tag))
            print(f"wrote {out_path.relative_to(REPO_ROOT)}  [{model_id} × {dataset_id} ({tag})]")
    print(f"\n{len(written)} configs written under config/{{dataset}}/")


if __name__ == "__main__":
    main()
