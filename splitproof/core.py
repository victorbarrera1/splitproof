"""Leakage-aware row-vs-subject evaluation for UCI HAR."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
SEEDS = [11, 23, 37, 51, 79]

def load_har(root: str | Path = "data/UCI HAR Dataset"):
    root = Path(root)
    if not (root / "train/X_train.txt").exists():
        raise FileNotFoundError(f"Missing UCI HAR files under {root}. See README for download steps.")
    x = pd.concat([pd.read_csv(root / f"{part}/X_{part}.txt", sep=r"\s+", header=None) for part in ("train", "test")], ignore_index=True)
    y = pd.concat([pd.read_csv(root / f"{part}/y_{part}.txt", header=None)[0] for part in ("train", "test")], ignore_index=True).to_numpy()
    groups = pd.concat([pd.read_csv(root / f"{part}/subject_{part}.txt", header=None)[0] for part in ("train", "test")], ignore_index=True).to_numpy()
    labels = np.array(["" ] + ACTIVITIES)
    return x.to_numpy(dtype=np.float32), y, groups, labels

def make_model():
    # All learned preprocessing lives inside the fold's training pipeline.
    return Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=0))])

def evaluate(x, y, groups, seeds=SEEDS):
    records, matrices, split_meta = [], {"row": np.zeros((6,6), dtype=int), "subject": np.zeros((6,6), dtype=int)}, {}
    for seed in seeds:
        idx = np.arange(len(y))
        row_tr, row_te = train_test_split(idx, test_size=.2, random_state=seed, stratify=y)
        unique_subjects = np.unique(groups)
        sub_tr, sub_te = train_test_split(unique_subjects, test_size=.2, random_state=seed)
        group_tr = np.flatnonzero(np.isin(groups, sub_tr)); group_te = np.flatnonzero(np.isin(groups, sub_te))
        for name, tr, te in (("row", row_tr, row_te), ("subject", group_tr, group_te)):
            model = make_model(); model.fit(x[tr], y[tr]); pred = model.predict(x[te])
            acc = accuracy_score(y[te], pred); bacc = balanced_accuracy_score(y[te], pred)
            records.append({"split":name,"seed":int(seed),"accuracy":float(acc),"balanced_accuracy":float(bacc),"train_rows":int(len(tr)),"test_rows":int(len(te)),"test_fraction":float(len(te)/len(y)),"shared_subjects":int(len(set(groups[tr]) & set(groups[te])))})
            matrices[name] += confusion_matrix(y[te], pred, labels=np.arange(1,7))
        split_meta[str(seed)] = {"row_test_subjects":sorted(map(int,np.unique(groups[row_te]))),"subject_test_subjects":sorted(map(int,sub_te))}
    frame = pd.DataFrame(records)
    summary = {}
    for kind in ("row","subject"):
        sub = frame[frame.split == kind]
        summary[kind] = {metric:{"mean":float(sub[metric].mean()),"std":float(sub[metric].std(ddof=0)),"variance":float(sub[metric].var(ddof=0))} for metric in ("accuracy","balanced_accuracy")}
        summary[kind].update({"mean_test_fraction":float(sub.test_fraction.mean()),"mean_shared_subjects":float(sub.shared_subjects.mean()),"runs":sub.to_dict(orient="records")})
    summary["metadata"] = {"rows":int(len(y)),"features":int(x.shape[1]),"subjects":int(len(np.unique(groups))),"seeds":list(map(int,seeds)),"activity_names":ACTIVITIES,"confusion_counts":{k:v.tolist() for k,v in matrices.items()},"split_subjects":split_meta,"model":"StandardScaler + LogisticRegression(C=1.0, max_iter=1000, solver=lbfgs)","test_size":0.2}
    return summary

def save_results(result, path):
    Path(path).write_text(json.dumps(result,indent=2),encoding="utf-8")
