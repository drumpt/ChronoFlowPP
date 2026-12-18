"""Point every eICU / PhysioNet-12 config at the audited caches (2026-09-16).

Layout (2026-09-17): every dataset lives at data/datasets/<dataset>/{min,hour}
(eICU min = 1440 steps, the others 2880; hour = 24 / 48). The old forward-filled
eicu/min + eicu/hour were deleted and replaced in place by the audited caches.
eICU:  max_events 428 -> 672 (true per-patient max 670)
P12:   data.physionet12.PhysioNet12Dataset on physionet12/*_q*_w2880_* (SPAM .pt,
       41 features, 0.016 h-quantized, set-a only)
       -> data.eicu_dataset.EICUDataset(file_prefix=physionet12) on
          physionet12/min (window 2880) / physionet12/hour (window 48);
       feature_size 41 -> 35, max_events 768 -> 1024; the quantize /
       quantization / bin_size_hours loader params go away.
MIMIC-IV: data.mimic4.Mimic4Dataset on mimic4_v1/raw (*_q{min,hourly,none}_* caches;
       min/hourly are forward-filled, t=0 = first event of any label, no val
       qnone cache, no label files, raw units)
       -> EICUDataset(file_prefix=mimic4) on mimic4/min (window 2880) /
          mimic4/hour (window 48); bin_size_min / quantize / feature_set
          loader params go away. feature_size stays 29.
MIMIC-III: data.mimic3.Mimic3Dataset on mimic3_1min / mimic3_hourly (imputed .pkl
       source, 32 features incl. 4 demographics, mask 1 everywhere)
       -> EICUDataset(file_prefix=mimic3) on mimic3/min (window 2880) /
          mimic3/hour (window 48); task / quantize params go away;
       feature_size 32 -> 28, max_events 768 -> 1024.
Configs that already reference *_true paths, or the NFS copies, are untouched.

    python scripts/repoint_configs_true_data.py [--dry_run]
"""
import argparse
import glob
import re

EICU_SUBS = [
    (re.compile(r"^(\s+max_events:) 428$", re.M), r"\1 672"),
]
P12_BLOCK = re.compile(
    r"target: data\.physionet12\.PhysioNet12Dataset\n(\s+)params:\n\1  data_root: \./data/datasets/physionet12\n"
    r"((?:\1  .*\n)+?)(?=\s*(?:\w+_dataset:|batch_size:|sample_size:|shuffle:|\S))"
)
P12_DROP = re.compile(r"^\s+(quantize|quantization|bin_size_hours): .*\n", re.M)
M4_BLOCK = re.compile(
    r"target: data\.mimic4\.Mimic4Dataset\n(\s+)params:\n\1  data_root: \S*mimic4_v1/raw\n"
    r"((?:\1  .*\n)+?)(?=\s*(?:\w+_dataset:|batch_size:|sample_size:|shuffle:|\S))"
)
M3_BLOCK = re.compile(
    r"target: data\.mimic3\.Mimic3Dataset\n(\s+)params:\n\1  data_root: \S*mimic3_(?:1min|hourly)\n"
    r"((?:\1  .*\n)+?)(?=\s*(?:\w+_dataset:|batch_size:|sample_size:|shuffle:|\S))"
)
M3_DROP = re.compile(r"^\s+(quantize|task): .*\n", re.M)
M3_SUBS = [
    (re.compile(r"^(\s+feature_size:) 32$", re.M), r"\1 28"),
    (re.compile(r"^(\s+max_events:) 768$", re.M), r"\1 1024"),
]
M4_DROP = re.compile(r"^\s+(quantize|bin_size_min|feature_set|val_frac|test_frac|val_seed): .*\n", re.M)
P12_SUBS = [
    (re.compile(r"^(\s+feature_size:) 41$", re.M), r"\1 35"),
    (re.compile(r"^(\s+max_events:) 768$", re.M), r"\1 1024"),
]


def repoint_p12_block(m):
    indent, body = m.group(1), m.group(2)
    window = re.search(r"window: (\d+)", body)
    root = "physionet12/hour" if window and int(window.group(1)) <= 48 else "physionet12/min"
    body = P12_DROP.sub("", body)
    return (f"target: data.eicu_dataset.EICUDataset\n{indent}params:\n{indent}  data_root: ./data/datasets/{root}\n"
            f"{indent}  file_prefix: physionet12\n{body}")


def repoint_m4_block(m):
    indent, body = m.group(1), m.group(2)
    window = re.search(r"window: (\d+)", body)
    root = "mimic4/hour" if window and int(window.group(1)) <= 48 else "mimic4/min"
    return (f"target: data.eicu_dataset.EICUDataset\n{indent}params:\n{indent}  data_root: ./data/datasets/{root}\n"
            f"{indent}  file_prefix: mimic4\n{body}")


def repoint_m3_block(m):
    indent, body = m.group(1), m.group(2)
    window = re.search(r"window: (\d+)", body)
    root = "mimic3/hour" if window and int(window.group(1)) <= 48 else "mimic3/min"
    return (f"target: data.eicu_dataset.EICUDataset\n{indent}params:\n{indent}  data_root: ./data/datasets/{root}\n"
            f"{indent}  file_prefix: mimic3\n{body}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); args = ap.parse_args()
    changed = []
    for path in sorted(glob.glob("config/**/*.yaml", recursive=True)):
        src = open(path).read(); out = src
        for pat, rep in EICU_SUBS:
            if "eicu" in out:
                out = pat.sub(rep, out)
        if "PhysioNet12Dataset" in out:
            out = P12_BLOCK.sub(repoint_p12_block, out)
            out = P12_DROP.sub("", out)   # loader params only PhysioNet12Dataset understood
            for pat, rep in P12_SUBS:
                out = pat.sub(rep, out)
        if "Mimic4Dataset" in out:
            out = M4_BLOCK.sub(repoint_m4_block, out)
            out = M4_DROP.sub("", out)
        if "Mimic3Dataset" in out:
            out = M3_BLOCK.sub(repoint_m3_block, out)
            out = M3_DROP.sub("", out)
            for pat, rep in M3_SUBS:
                out = pat.sub(rep, out)
        if out != src:
            changed.append(path)
            if not args.dry_run:
                open(path, "w").write(out)
    print(("would change" if args.dry_run else "changed"), len(changed), "files:")
    for p in changed:
        print("  ", p)


if __name__ == "__main__":
    main()
