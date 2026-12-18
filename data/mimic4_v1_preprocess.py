"""MIMIC-IV v1.0 preprocessing pipeline.

Variant of ``data/mimic4.py`` adapted for the MIMIC-IV v1.0 dump shipped under
``/nfs/thena/shared/MIMIC4/``. Two structural differences from PhysioNet's
canonical v3.1 release:

  * Files are uncompressed ``.csv`` (not ``.csv.gz``) in a single flat
    directory (no ``hosp/`` and ``icu/`` subdirectories).
  * Filenames are UPPERCASE (e.g. ``ADMISSIONS.csv``) and column names are
    UPPERCASE too (``SUBJECT_ID`` etc.).

Schema is otherwise identical for the columns this pipeline reads (verified
by header inspection) — the ``itemid`` codes hardcoded in the original
notebook (e.g. 225850 = Cefazolin, 221744 = Fentanyl, 225910 = Pantoprazole)
are MetaVision IDs unchanged between v1.0 and v3.1.

Notes (text features) are skipped: this v1.0 dump does not ship the
MIMIC-IV-Note radiology corpus (only ``CXR_RECORD.csv`` / ``CXR_STUDY.csv``,
which are CXR linkage tables, not text). The "patient must have radiology"
inclusion criterion from the v3.1 notebook is therefore dropped.

Inclusion criteria (kept):
  * Patients in the Metavision system
  * Patients with a single hospital admission
  * Admission duration > 50 days
  * Age > 15
  * Has chartevents data

Outputs
-------
``--raw_out`` (default ``raw``):
  * ``admissions_processed.csv`` ``inputs_processed.csv`` ``lab_processed.csv``
    ``prescriptions_processed.csv`` ``outputs_processed.csv`` ``label_dict.csv``
  * ``{hadm_id}/time_series.csv`` per included admission (no ``text.csv``)
``--processed_out`` (default ``processed``):
  * Top-N admissions (by ``time_series.csv`` row count) copied over with
    columns filtered to the 30 important features and renamed to
    ``date_time`` / ``record_id``.

Inputs
------
Single flat directory layout (matches /nfs/thena/shared/MIMIC4/)::

    {mimiciv_dir}/{ADMISSIONS,PATIENTS,CHARTEVENTS,INPUTEVENTS,LABEVENTS,
                   PRESCRIPTIONS,OUTPUTEVENTS,D_ITEMS,D_LABITEMS}.csv

Usage
-----
    python -m data.mimic4_v1 \\
        --mimiciv_dir /nfs/thena/shared/MIMIC4 \\
        --raw_out     ./raw \\
        --processed_out ./processed
"""

from __future__ import annotations

import argparse
import os
import shutil
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ---- Constants ported verbatim from the notebook -------------------------

# Top-K knobs used to whittle the long event tables down. The notebook chose
# these values empirically; preserving them keeps the output identical.
TOP_K_INPUT_ITEMS = 50
TOP_K_LAB_ITEMS = 150
TOP_K_OUTPUT_ITEMS = 15
DEFAULT_DURATION_SPLIT_HOURS = 0.5
DEFAULT_TOP_N_ENTITIES = 20

# Lab subset from the paper (38 labels — INR(PT) is missing in MIMIC-IV).
LAB_SUBSET = [
    "Albumin", "Alanine Aminotransferase (ALT)", "Alkaline Phosphatase",
    "Anion Gap", "Asparate Aminotransferase (AST)", "Base Excess", "Basophils",
    "Bicarbonate", "Bilirubin, Total", "Calcium, Total", "Calculated Total CO2",
    "Chloride", "Creatinine", "Eosinophils", "Glucose", "Hematocrit",
    "Hemoglobin", "Lactate", "Lymphocytes", "MCH", "MCV", "Magnesium",
    "Monocytes", "Neutrophils", "PT", "PTT", "Phosphate", "Platelet Count",
    "Potassium", "RDW", "Red Blood Cells", "Sodium", "Specific Gravity",
    "Urea Nitrogen", "White Blood Cells", "pCO2", "pH", "pO2",
]

# Prescription drug list from the paper.
DRUGS_LIST = [
    "Acetaminophen", "Aspirin", "Bisacodyl", "Insulin", "Heparin",
    "Docusate Sodium", "D5W", "Humulin-R Insulin", "Potassium Chloride",
    "Magnesium Sulfate", "Metoprolol Tartrate", "Sodium Chloride 0.9%  Flush",
    "Pantoprazole",
]

# Output items (overrides the top-15 frequency selection — paper-specific list).
OUTPUTS_LABEL_LIST = [
    "Foley", "Void", "OR Urine", "Chest Tube", "Oral Gastric", "Pre-Admission",
    "TF Residual", "OR EBL", "Emesis", "Nasogastric", "Stool", "Jackson Pratt",
    "TF Residual Output", "Fecal Bag", "Straight Cath",
]

# 30 features kept in the per-patient ``processed/`` dump.
IMPORTANT_FEATURE_NAMES = [
    "Dextrose 5%", "Sterile Water", "Fentanyl", "Heparin Sodium", "Solution",
    "Propofol", "Phenylephrine", "Foley", "Norepinephrine", "Midazolam (Versed)",
    "pH", "Base Excess", "Calculated Total CO2", "pCO2", "pO2", "Glucose",
    "Sodium", "Bicarbonate", "Chloride", "Urea Nitrogen", "Creatinine",
    "Potassium", "Vasopressin", "Anion Gap", "Magnesium", "Calcium, Total",
    "Phosphate", "Gastric Meds", "Insulin - Regular", "Piggyback",
]


# ---- Helpers for v1.0 layout --------------------------------------------

def _csv_path(mimiciv_dir: Path, name: str) -> Path:
    """v1.0 layout: ``{mimiciv_dir}/{NAME}.csv`` (flat, uppercase, uncompressed)."""
    return mimiciv_dir / f"{name.upper()}.csv"


def _read_table(mimiciv_dir: Path, name: str, **kwargs) -> pd.DataFrame:
    """Read a v1.0 CSV and lowercase the columns so the rest of the pipeline
    can use v3.1-style names (``subject_id`` etc.) unchanged.

    ``encoding='latin1'`` is used because the v1.0 dump under
    /nfs/thena/shared/MIMIC4 contains non-UTF-8 bytes in some text fields.
    latin1 maps every byte 1-1 so it never raises. ``on_bad_lines='skip'``
    tolerates the occasional malformed row (extra/missing comma in free-text
    columns) without aborting the whole scan.
    """
    kwargs.setdefault("encoding", "latin1")
    kwargs.setdefault("on_bad_lines", "skip")
    df = pd.read_csv(_csv_path(mimiciv_dir, name), **kwargs)
    df.columns = df.columns.str.lower()
    return df


def _read_table_chunks(
    mimiciv_dir: Path, name: str, chunksize: int, usecols=None
):
    """Stream a v1.0 CSV in chunks with lowercased columns. See ``_read_table``
    for the latin1 + bad-line rationale.

    ``usecols`` lets the caller restrict to a subset of columns at parse time —
    a big win for tables like CHARTEVENTS where we only need ``hadm_id``."""
    # usecols is matched against the file's actual (UPPERCASE) column names.
    upper_usecols = [c.upper() for c in usecols] if usecols else None
    for chunk in pd.read_csv(
        _csv_path(mimiciv_dir, name),
        chunksize=chunksize,
        encoding="latin1",
        on_bad_lines="skip",
        usecols=upper_usecols,
    ):
        chunk.columns = chunk.columns.str.lower()
        yield chunk


# ---- Stage 1: admissions filtering --------------------------------------

def filter_admissions(mimiciv_dir: Path, min_stay_days: int = 2) -> pd.DataFrame:
    """Apply the inclusion criteria and return the filtered admissions table.

    Reads ``ADMISSIONS.csv`` and ``PATIENTS.csv``, restricts to single-
    admission patients, requires elapsed_days > ``min_stay_days`` and
    anchor_age > 15, and finally drops admissions with no chartevents row.

    The notebook's original ``> 50`` value retained only ~0.8% of admissions
    (long-stay ICU outliers) which is far too restrictive for a 48h-window
    generative model — ``> 2`` aligns with the 48h horizon.
    """
    adm = _read_table(mimiciv_dir, "ADMISSIONS")
    patients_df = _read_table(mimiciv_dir, "PATIENTS")

    adm_dob = pd.merge(
        patients_df[["subject_id", "anchor_age"]], adm, on="subject_id"
    )

    counts = adm.groupby("subject_id")["hadm_id"].nunique()
    single_admission_ids = counts[counts == 1].index
    adm_1 = adm_dob.loc[adm_dob["subject_id"].isin(single_admission_ids)].copy()
    print(f"After single-admission filter: {len(adm_1)}")

    adm_1["admittime"] = pd.to_datetime(
        adm_1["admittime"], format="%Y-%m-%d %H:%M:%S"
    )
    adm_1["dischtime"] = pd.to_datetime(
        adm_1["dischtime"], format="%Y-%m-%d %H:%M:%S"
    )
    adm_1["elapsed_time"] = adm_1["dischtime"] - adm_1["admittime"]
    adm_1["elapsed_days"] = adm_1["elapsed_time"].dt.days

    adm_2 = adm_1.loc[adm_1["elapsed_days"] > min_stay_days]
    print(f"After elapsed_days > {min_stay_days} filter: {len(adm_2)}")

    adm_2_15 = adm_2.loc[adm_2["anchor_age"] > 15].copy()
    print(f"After age > 15 filter: {len(adm_2_15)}")

    # Stream chartevents in chunks to collect the set of hadm_ids that have any
    # chart events. CHARTEVENTS.csv in this dump is ~28 GB — slow but only
    # one pass.
    #
    # ``hadm_id`` is read as object/mixed across chunks (some rows lack values
    # → empty string → string dtype). Coerce to numeric per chunk and drop
    # nulls before union, otherwise np.unique fails with int↔str comparison.
    seen_ids: np.ndarray = np.array([], dtype=np.int64)
    for chunk in tqdm(
        _read_table_chunks(
            mimiciv_dir, "CHARTEVENTS",
            chunksize=2_000_000, usecols=["hadm_id"],
        ),
        desc="Scanning chartevents",
    ):
        ids = pd.to_numeric(chunk["hadm_id"], errors="coerce").dropna().astype(np.int64)
        seen_ids = np.unique(np.concatenate([seen_ids, ids.unique()]))

    adm_final = adm_2_15.loc[adm_2_15["hadm_id"].isin(seen_ids)].copy()
    print(f"After chartevents-presence filter: {len(adm_final)}")
    return adm_final


# ---- Stage 2: inputevents -----------------------------------------------

def _drop_unit(
    df: pd.DataFrame, label: str, col: str, keep_value: str,
    label_col: str = "label",
) -> pd.DataFrame:
    """Drop rows where ``df[label_col] == label`` but ``df[col] != keep_value``.

    The default ``label_col='label'`` works for inputevents / labevents (which
    have a ``label`` column merged from d_items / d_labitems). Prescriptions
    use ``label_col='drug'`` instead.
    """
    mask = (df[label_col] == label) & (df[col] != keep_value)
    return df.drop(df.loc[mask].index).copy()


def _drop_itemid_unit(df: pd.DataFrame, itemid: int, col: str, keep_value: str) -> pd.DataFrame:
    mask = (df["itemid"] == itemid) & (df[col] != keep_value)
    return df.drop(df.loc[mask].index).copy()


def process_inputevents(
    mimiciv_dir: Path,
    hadm_ids: list[int],
    duration_split_hours: float = DEFAULT_DURATION_SPLIT_HOURS,
) -> pd.DataFrame:
    """Filter, unit-clean, and time-bin the inputevents table.

    The notebook's logic exactly: take top-K input items by patient count,
    apply per-drug unit normalisations, then split entries whose duration
    exceeds ``duration_split_hours`` into discrete bins of that width.
    """
    inputs = _read_table(mimiciv_dir, "INPUTEVENTS")
    inputs = inputs.loc[inputs["hadm_id"].isin(hadm_ids)]

    inputs_small = inputs[[
        "subject_id", "hadm_id", "starttime", "endtime", "itemid",
        "amount", "amountuom", "rate", "rateuom", "patientweight",
        "ordercategorydescription",
    ]]

    item_id = _read_table(mimiciv_dir, "D_ITEMS")[["itemid", "label"]]
    inputs_small = pd.merge(inputs_small, item_id, on="itemid")

    pat_for_item = inputs_small.groupby("label")["subject_id"].nunique()
    frequent_labels = pat_for_item.sort_values(ascending=False)[:TOP_K_INPUT_ITEMS]
    df = inputs_small.loc[inputs_small["label"].isin(frequent_labels.index)].copy()

    # Per-drug "amountuom" cleanings (notebook cell 17-18).
    df = df.drop(df.loc[
        (df["itemid"] == 225850) & (df["amountuom"] != "dose")
    ].index).copy()
    for label in [
        "Cefepime", "Ceftriaxone", "Ciprofloxacin", "Famotidine (Pepcid)",
        "Heparin Sodium (Prophylaxis)", "Piperacillin/Tazobactam (Zosyn)",
        "Metronidazole", "Ranitidine (Prophylaxis)", "Vancomycin",
    ]:
        df = _drop_unit(df, label, "amountuom", "dose")

    # Fentanyl (Concentrate): drop non-mg, then convert mg → mcg.
    df = _drop_unit(df, "Fentanyl (Concentrate)", "amountuom", "mg")
    fent_mask = (df["label"] == "Fentanyl (Concentrate)") & (df["amountuom"] == "mg")
    df.loc[fent_mask, "amount"] *= 1000
    df.loc[fent_mask, "amountuom"] = "mcg"

    for label, unit in [
        ("Hydromorphone (Dilaudid)", "mg"),
        ("Magnesium Sulfate", "grams"),
        ("Propofol", "mg"),
        ("Metoprolol", "mg"),
        ("Acetaminophen-IV", "mg"),
        ("D5 1/2NS", "ml"),
        ("LR", "ml"),
        ("NaCl 0.9%", "ml"),
        ("OR Crystalloid Intake", "ml"),
        ("PO Intake", "ml"),
        ("Pre-Admission/Non-ICU Intake", "ml"),
    ]:
        df = _drop_unit(df, label, "amountuom", unit)

    # Fentanyl (itemid 221744): mg → mcg.
    df.loc[(df["itemid"] == 221744) & (df["amountuom"] == "mg"), "amount"] *= 1000
    df.loc[(df["itemid"] == 221744) & (df["amountuom"] == "mg"), "amountuom"] = "mcg"

    # Pantoprazole: split continuous from drug shot.
    cont_mask = (df["itemid"] == 225910) & (
        df["ordercategorydescription"] == "Continuous Med"
    )
    df.loc[cont_mask, "label"] = "Pantoprazole (Protonix) Continuous"
    df.loc[cont_mask, "itemid"] = 2217441
    df = _drop_unit(df, "Pantoprazole (Protonix)", "amountuom", "dose")

    # Dexmedetomidine (Precedex): cast all to mg.
    dex_mask = (df["label"] == "Dexmedetomidine (Precedex)") & (df["amountuom"] == "mcg")
    df.loc[dex_mask, "amount"] /= 1000
    df.loc[dex_mask, "amountuom"] = "mg"

    # Per-drug rateuom cleanings (cell 21).
    for label, unit in [
        ("Dextrose 5%", "mL/hour"),
        ("Magnesium Sulfate (Bolus)", "mL/hour"),
        ("NaCl 0.9%", "mL/hour"),
        ("Piggyback", "mL/hour"),
        ("Packed Red Blood Cells", "mL/hour"),
        ("Acetaminophen-IV", "mg/min"),
        ("Fentanyl (Concentrate)", "mcg/hour"),
        ("Phenylephrine", "mcg/kg/min"),
        ("Sterile Water", "mL/hour"),
    ]:
        df = _drop_unit(df, label, "rateuom", unit)

    # Time-bin entries spread over more than ``duration_split_hours``.
    return _split_long_duration(df, duration_split_hours)


def _split_long_duration(df: pd.DataFrame, duration_split_hours: float) -> pd.DataFrame:
    """Split long-duration entries into fixed-width bins; preserve short ones.

    Mirrors notebook cells 25-30: partition into 4 sub-frames (rate present /
    absent × duration > / <= bucket), repeat-and-shift the long ones into
    fixed-width injections, leave short ones at ``starttime``.
    """
    to_sec_fact = 3600 * duration_split_hours
    duration = pd.to_datetime(df["endtime"]) - pd.to_datetime(df["starttime"])
    long_mask = duration > timedelta(hours=duration_split_hours)
    rate_mask = df["rate"].notnull()

    df_long_norate = df.loc[long_mask & ~rate_mask].copy().reset_index(drop=True)
    df_short_norate = df.loc[~long_mask & ~rate_mask].copy().reset_index(drop=True)
    df_long_rate = df.loc[long_mask & rate_mask].copy().reset_index(drop=True)
    df_short_rate = df.loc[~long_mask & rate_mask].copy().reset_index(drop=True)
    assert len(df_long_norate) + len(df_short_norate) + len(df_long_rate) + len(df_short_rate) == len(df)

    def _expand(part: pd.DataFrame) -> pd.DataFrame:
        if part.empty:
            part = part.copy()
            part["charttime"] = part.get("starttime", pd.Series(dtype="object"))
            return part
        part = part.copy()
        seconds = (
            pd.to_datetime(part["endtime"]) - pd.to_datetime(part["starttime"])
        ).dt.total_seconds()
        part["Repeat"] = np.ceil(seconds / to_sec_fact).astype(int)
        expanded = part.reindex(part.index.repeat(part["Repeat"]))
        expanded["charttime"] = expanded.groupby(level=0)["starttime"].transform(
            lambda x: pd.date_range(
                start=x.iat[0],
                freq=str(60 * duration_split_hours) + "min",
                periods=len(x),
            )
        )
        expanded["amount"] = expanded["amount"] / expanded["Repeat"]
        return expanded

    df_new1 = _expand(df_long_norate)
    df_new3 = _expand(df_long_rate)
    df_short_norate["charttime"] = df_short_norate["starttime"]
    df_short_rate["charttime"] = df_short_rate["starttime"]
    return pd.concat([df_new1, df_short_norate, df_new3, df_short_rate])


# ---- Stage 3: labevents -------------------------------------------------

def process_labevents(mimiciv_dir: Path, hadm_ids: list[int]) -> pd.DataFrame:
    """Filter labevents to the paper's 38-feature subset (~4 min walltime)."""
    df = pd.DataFrame()
    hadm_set = set(hadm_ids)
    for chunk in tqdm(
        _read_table_chunks(mimiciv_dir, "LABEVENTS", chunksize=500_000),
        desc="Scanning labevents",
    ):
        chunk = chunk.loc[chunk["hadm_id"].isin(hadm_set)]
        df = pd.concat([
            df,
            chunk[["subject_id", "hadm_id", "charttime", "valuenum", "itemid"]],
        ])

    item_id = _read_table(mimiciv_dir, "D_LABITEMS")[["itemid", "label"]]
    lab2 = pd.merge(df, item_id, on="itemid")

    pat_for_item = lab2.groupby("label")["subject_id"].nunique()
    frequent_labels = pat_for_item.sort_values(ascending=False)[:TOP_K_LAB_ITEMS]
    lab3 = lab2.loc[lab2["label"].isin(frequent_labels.index)].copy()

    return lab3.loc[lab3["label"].isin(LAB_SUBSET)].copy()


# ---- Stage 4: prescriptions --------------------------------------------

def process_prescriptions(mimiciv_dir: Path, hadm_ids: list[int]) -> pd.DataFrame:
    """Filter prescriptions to the 13-drug list with unit cleanings."""
    presc = _read_table(mimiciv_dir, "PRESCRIPTIONS")
    presc = presc.loc[presc["hadm_id"].isin(hadm_ids)]
    presc = presc.loc[presc["drug"].isin(DRUGS_LIST)]

    presc = presc.drop(presc.loc[presc["dose_unit_rx"].isnull()].index).copy()

    # Per-drug "dose_unit_rx" cleanings (notebook cell 47). Prescriptions table
    # uses ``drug`` as the label column instead of the merged ``label``.
    for drug, unit in [
        ("Acetaminophen", "mg"),
        ("Heparin", "UNIT"),
        ("Insulin", "UNIT"),
        ("Magnesium Sulfate", "gm"),
        ("Potassium Chloride", "mEq"),
        ("Bisacodyl", "mg"),
        ("Pantoprazole", "mg"),
    ]:
        presc = _drop_unit(
            presc, drug, "dose_unit_rx", unit, label_col="drug"
        ).rename_axis(None)

    # D5W: ml → mL, then drop non-mL.
    presc.loc[
        (presc["drug"] == "D5W") & (presc["dose_unit_rx"] == "ml"), "dose_unit_rx"
    ] = "mL"
    presc = _drop_unit(presc, "D5W", "dose_unit_rx", "mL", label_col="drug")

    # Sodium Chloride 0.9% Flush: ml → mL.
    presc.loc[
        (presc["drug"] == "Sodium Chloride 0.9%  Flush")
        & (presc["dose_unit_rx"] == "ml"),
        "dose_unit_rx",
    ] = "mL"

    presc["charttime"] = pd.to_datetime(
        presc["starttime"], format="%Y-%m-%d %H:%M:%S"
    )
    # Tag drug names so they don't collide with lab/input labels.
    presc["drug"] = presc["drug"] + " Drug"
    return presc


# ---- Stage 5: outputevents ----------------------------------------------

def process_outputevents(mimiciv_dir: Path, hadm_ids: list[int]) -> pd.DataFrame:
    """Filter outputs to the paper's 15-label list."""
    outputs = _read_table(mimiciv_dir, "OUTPUTEVENTS")
    outputs = outputs.loc[outputs["hadm_id"].isin(hadm_ids)]

    item_id = _read_table(mimiciv_dir, "D_ITEMS")[["itemid", "label"]]
    outputs_2 = pd.merge(outputs, item_id, on="itemid")

    return outputs_2.loc[outputs_2["label"].isin(OUTPUTS_LABEL_LIST)].copy()


# ---- Stage 6: merge + pivot --------------------------------------------

def merge_and_pivot(
    inputs_df: pd.DataFrame,
    lab_df: pd.DataFrame,
    outputs_df: pd.DataFrame,
    presc_df: pd.DataFrame,
    raw_out: Path,
) -> tuple[pd.DataFrame, pd.Series]:
    """Concatenate the four event tables and pivot to wide ``Value_label_X``.

    Returns the wide DataFrame plus the per-admission ``ref_time`` Series.
    """
    inputs_df = inputs_df[["subject_id", "hadm_id", "charttime", "amount", "label"]].copy()
    lab_df = lab_df[["subject_id", "hadm_id", "charttime", "valuenum", "label"]].copy()
    outputs_df = outputs_df[["subject_id", "hadm_id", "charttime", "value", "label"]].copy()
    presc_df = presc_df[["subject_id", "hadm_id", "charttime", "dose_val_rx", "drug"]].copy()

    inputs_df["valuenum"] = inputs_df["amount"]
    inputs_df = inputs_df.drop(columns=["amount"])

    outputs_df["valuenum"] = outputs_df["value"]
    outputs_df = outputs_df.drop(columns=["value"])

    presc_df["valuenum"] = presc_df["dose_val_rx"]
    presc_df = presc_df.drop(columns=["dose_val_rx"])
    presc_df["label"] = presc_df["drug"]
    presc_df = presc_df.drop(columns=["drug"])
    # Drop ranges like "5-10" and strip thousand separators.
    presc_df = presc_df.drop(
        presc_df[presc_df["valuenum"].astype(str).str.contains("-", na=False)].index
    )
    presc_df["valuenum"] = (
        presc_df["valuenum"].astype(str).str.replace(",", "", regex=False)
    )

    inputs_df["Origin"] = "Inputs"
    lab_df["Origin"] = "Lab"
    outputs_df["Origin"] = "Outputs"
    presc_df["Origin"] = "Prescriptions"

    merged = pd.concat([inputs_df, lab_df, outputs_df, presc_df]).reset_index(drop=True)
    assert merged["label"].nunique() == (
        inputs_df["label"].nunique() + lab_df["label"].nunique()
        + outputs_df["label"].nunique() + presc_df["label"].nunique()
    )

    merged["charttime"] = pd.to_datetime(
        merged["charttime"], format="%Y-%m-%d %H:%M:%S"
    )

    # time_stamp = elapsed time from each admission's first charted event.
    # Drop rows whose charttime failed to parse (NaT) before computing ref_time
    # — otherwise ref_time would be later than some legitimate observations
    # and produce negative offsets downstream.
    n_pre = len(merged)
    merged = merged.dropna(subset=["charttime"]).reset_index(drop=True)
    if len(merged) != n_pre:
        print(f"merge_and_pivot: dropped {n_pre - len(merged)} rows with NaT charttime")

    ref_time = merged.groupby("hadm_id")["charttime"].min()
    merged = pd.merge(
        ref_time.to_frame(name="ref_time"),
        merged,
        left_index=True,
        right_on="hadm_id",
    )
    merged["time_stamp"] = merged["charttime"] - merged["ref_time"]
    # Keep only non-negative offsets. Defensive — by construction these
    # should all be >= 0, but bad inputs (NaT in subset of charttimes,
    # mis-merged hadm_id duplicates) can violate this in practice.
    n_pre = len(merged)
    merged = merged.loc[merged["time_stamp"] >= timedelta(hours=0)].reset_index(drop=True)
    if len(merged) != n_pre:
        print(f"merge_and_pivot: dropped {n_pre - len(merged)} rows with negative time_stamp")

    # Build a label_code mapping and persist it.
    unique_labels = list(merged["label"].unique())
    label_dict = {lbl: i for i, lbl in enumerate(unique_labels)}
    merged["label_code"] = merged["label"].map(label_dict)
    pd.DataFrame({
        "label": unique_labels,
        "label_code": [label_dict[l] for l in unique_labels],
    }).to_csv(raw_out / "label_dict.csv", index=False)

    short = merged[["hadm_id", "valuenum", "time_stamp", "label_code"]].copy()
    short["valuenum"] = short["valuenum"].astype(float)
    short = short.dropna()

    # Notebook cells 69-72 build Value_label_X / Mask_label_X via iterrows.
    # That's an O(N) loop in Python; pivot_table replicates the same result
    # vectorized: max-aggregate duplicate (hadm_id, time_stamp) pairs and
    # produce one column per label_code with NaN for missing — exactly what
    # the notebook ended up with after dropping the mask columns.
    wide = short.pivot_table(
        index=["hadm_id", "time_stamp"],
        columns="label_code",
        values="valuenum",
        aggfunc="max",
    ).reset_index()
    wide.columns = [
        f"Value_label_{c}" if isinstance(c, (int, np.integer)) else c
        for c in wide.columns
    ]
    return wide, ref_time, label_dict


# ---- Stage 7: per-patient saving ---------------------------------------
# (Stage 7 in the v3.1 script processed radiology notes; v1.0 does not ship
#  MIMIC-IV-Note, so we skip the text branch entirely.)

def save_per_patient(complete_df: pd.DataFrame, raw_out: Path) -> np.ndarray:
    """Write ``time_series.csv`` per kept admission.

    Time stamps are rebased onto ``2000-01-01`` (notebook cell 80) so they
    serialise as absolute datetimes rather than ``Timedelta`` strings.

    All admissions in ``complete_df`` are saved. The v3.1 pipeline gated this
    on radiology-notes presence (only kept hadm_ids that appeared in both),
    but v1.0 has no notes — so every admission with time-series data is kept.
    """
    save_hadm_ids = np.unique(complete_df["hadm_id"].values)

    base_datetime = pd.Timestamp("2000-01-01 00:00:00")
    complete_df = complete_df.copy()
    complete_df["time_stamp"] = pd.to_timedelta(complete_df["time_stamp"]) + base_datetime

    ts_grouped = complete_df.groupby("hadm_id")
    for hadm_id, group_df in ts_grouped:
        d = raw_out / str(int(hadm_id))
        d.mkdir(parents=True, exist_ok=True)
        group_df.to_csv(d / "time_series.csv", index=False)

    return save_hadm_ids


# ---- Stage 9: top-N + processed/ output ---------------------------------

def select_top_n(raw_out: Path, top_n: int = DEFAULT_TOP_N_ENTITIES) -> list[str]:
    """Return the top-N admission IDs by ``time_series.csv`` row count."""
    stats: dict[str, dict[str, float | int]] = {}
    for entity_id in os.listdir(raw_out):
        entity_path = raw_out / entity_id
        ts_path = entity_path / "time_series.csv"
        if entity_path.is_dir() and ts_path.exists():
            try:
                df_ts = pd.read_csv(ts_path)
                total_cells = df_ts.shape[0] * df_ts.shape[1]
                missing = df_ts.isna().sum().sum()
                stats[entity_id] = {
                    "time_series_rows": len(df_ts),
                    "missing_rate": missing / total_cells if total_cells else 0.0,
                }
            except Exception as exc:
                print(f"Error reading {ts_path}: {exc}")

    top = sorted(
        stats.items(), key=lambda kv: kv[1]["time_series_rows"], reverse=True
    )[:top_n]
    return [eid for eid, _ in top]


def extract_top_n(entity_list: list[str], raw_out: Path, processed_out: Path) -> None:
    processed_out.mkdir(parents=True, exist_ok=True)
    for entity_id in entity_list:
        src = raw_out / entity_id
        dst = processed_out / entity_id
        if src.is_dir():
            try:
                shutil.copytree(src, dst, dirs_exist_ok=True)
                print(f"Copied {entity_id} → {processed_out}")
            except Exception as exc:
                print(f"Failed to copy {entity_id}: {exc}")
        else:
            print(f"Source folder missing: {src}")


def process_csv_files(
    entity_list: list[str], processed_out: Path, label_dict: dict[str, int]
) -> None:
    """Rename columns and filter time_series.csv to the 30 important features."""
    important_features = [
        f"Value_label_{label_dict[name]}"
        for name in IMPORTANT_FEATURE_NAMES
        if name in label_dict
    ]

    for entity_id in entity_list:
        d = processed_out / entity_id

        # text.csv is never produced in v1.0 — skip its post-processing.
        ts_path = d / "time_series.csv"
        if ts_path.exists():
            df = pd.read_csv(ts_path)
            df = df.rename(columns={"time_stamp": "date_time", "hadm_id": "record_id"})
            keep = []
            if "date_time" in df.columns:
                keep.append("date_time")
            if "record_id" in df.columns:
                keep.append("record_id")
            keep += [c for c in important_features if c in df.columns]
            df = df[keep]
            if "date_time" in df.columns:
                df = df.sort_values(by="date_time")
            df.to_csv(ts_path, index=False)


# ---- Driver -------------------------------------------------------------

def _resume_or_run(
    out_path: Path, builder, save_csv: bool = True, **builder_kwargs
) -> pd.DataFrame:
    """Skip stage if ``out_path`` already exists; otherwise run ``builder`` and save."""
    if out_path.exists():
        print(f"resume: {out_path.name} already exists, loading instead of rebuilding")
        return pd.read_csv(out_path)
    df = builder(**builder_kwargs)
    if save_csv:
        df.to_csv(out_path, index=False)
    return df


def run(
    mimiciv_dir: Path,
    raw_out: Path,
    processed_out: Path,
    top_n: int = DEFAULT_TOP_N_ENTITIES,
    duration_split_hours: float = DEFAULT_DURATION_SPLIT_HOURS,
    min_stay_days: int = 2,
) -> None:
    raw_out.mkdir(parents=True, exist_ok=True)

    # Stage 1: admissions filtering — resume if admissions_processed.csv exists.
    # The chartevents scan is the slowest step, so resume saves a lot of time
    # if a downstream stage failed.
    adm_csv = raw_out / "admissions_processed.csv"
    adm = _resume_or_run(
        adm_csv, lambda: filter_admissions(mimiciv_dir, min_stay_days=min_stay_days)
    )
    hadm_ids = adm["hadm_id"].astype(int).tolist()

    inputs_df = _resume_or_run(
        raw_out / "inputs_processed.csv",
        lambda: process_inputevents(mimiciv_dir, hadm_ids, duration_split_hours),
    )
    print(f"Inputs: {inputs_df['hadm_id'].nunique()} admissions")

    lab_df = _resume_or_run(
        raw_out / "lab_processed.csv",
        lambda: process_labevents(mimiciv_dir, hadm_ids),
    )
    print(f"Labs: {lab_df['hadm_id'].nunique()} admissions")

    presc_df = _resume_or_run(
        raw_out / "prescriptions_processed.csv",
        lambda: process_prescriptions(mimiciv_dir, hadm_ids),
    )
    print(f"Prescriptions: {presc_df['hadm_id'].nunique()} admissions")

    outputs_df = _resume_or_run(
        raw_out / "outputs_processed.csv",
        lambda: process_outputevents(mimiciv_dir, hadm_ids),
    )
    print(f"Outputs: {outputs_df['hadm_id'].nunique()} admissions")

    wide, _ref_time, label_dict = merge_and_pivot(
        inputs_df, lab_df, outputs_df, presc_df, raw_out
    )
    print(f"Pivoted to wide: {wide.shape}")

    save_hadm_ids = save_per_patient(wide, raw_out)
    print(f"Saved per-patient files for {len(save_hadm_ids)} admissions")

    entity_list = select_top_n(raw_out, top_n=top_n)
    print(f"Top-{top_n} entities: {entity_list}")
    extract_top_n(entity_list, raw_out, processed_out)
    process_csv_files(entity_list, processed_out, label_dict)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mimiciv_dir", type=Path,
        default=Path("/nfs/thena/shared/MIMIC4"),
        help="Path to the v1.0 dump (flat dir with UPPERCASE *.csv files).",
    )
    parser.add_argument(
        "--raw_out", type=Path, default=Path("raw"),
        help="Where intermediate per-patient CSVs are written.",
    )
    parser.add_argument(
        "--processed_out", type=Path, default=Path("processed"),
        help="Where the top-N filtered admissions are written.",
    )
    parser.add_argument(
        "--top_n", type=int, default=DEFAULT_TOP_N_ENTITIES,
        help="Number of admissions to retain in --processed_out (sorted by row count).",
    )
    parser.add_argument(
        "--duration_split_hours", type=float, default=DEFAULT_DURATION_SPLIT_HOURS,
        help="Bin width for splitting long-duration drug administrations.",
    )
    parser.add_argument(
        "--min_stay_days", type=int, default=2,
        help="Inclusion criterion: keep admissions with elapsed_days strictly "
             "greater than this (default 2 — aligns with the 48h training "
             "window). The notebook used 50 which removes ~99%% of patients.",
    )
    args = parser.parse_args()
    run(
        mimiciv_dir=args.mimiciv_dir,
        raw_out=args.raw_out,
        processed_out=args.processed_out,
        top_n=args.top_n,
        duration_split_hours=args.duration_split_hours,
        min_stay_days=args.min_stay_days,
    )


if __name__ == "__main__":
    main()
