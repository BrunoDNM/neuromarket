"""Validation and normalization of the publisher's behavioral files."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


DECKS = ("A", "B", "C", "D")
COLUMNS = ["iteration", "EEG sample", "decision", "win", "lose", "balance"]
REQUIRED = {"iteration", "decision", "win", "lose", "balance"}
START_BALANCE = 2000
EXPECTED_TRIALS = 200


def parse_trials(path: Path, participant: str):
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    missing = {col: int(raw[col].str.strip().eq("").sum()) for col in raw.columns}
    if set(raw.columns) != set(COLUMNS):
        return None, missing, ["unexpected source columns"]
    errors = []
    fields = {}
    for col in REQUIRED - {"decision"}:
        value = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        fields[col] = value
        if not np.isfinite(value).all() or not np.equal(value, np.trunc(value)).all():
            errors.append(f"invalid integer in {col}")
    if not np.array_equal(fields["iteration"], np.arange(1, EXPECTED_TRIALS + 1)):
        errors.append("trial numbers must be 1–200 in file order")
    choice = raw["decision"].str.strip()
    if not choice.isin(DECKS).all():
        errors.append("unknown or missing deck choice")
    if (fields["win"] < 0).any() or (fields["lose"] > 0).any():
        errors.append("gain or loss has the wrong sign")
    net = fields["win"] + fields["lose"]
    if not np.array_equal(fields["balance"], START_BALANCE + np.cumsum(net)):
        errors.append("balance does not reconcile with 2000 initial credits and signed feedback")
    if errors:
        return None, missing, sorted(errors)
    trial = fields["iteration"].astype(int)
    return pd.DataFrame({
        "participant": participant,
        "trial": trial,
        "session": 1 + (trial > 100).astype(int),
        "block": (trial - 1) // 20 + 1,
        "deck": choice,
        "gain": fields["win"].astype(int),
        "loss": -fields["lose"].astype(int),
        "net": net.astype(int),
        "balance": fields["balance"].astype(int),
    }), missing, []


def ingest(raw: Path, manifest: Path, out: Path):
    source = json.loads(manifest.read_text())
    entries = source["files"]
    expected = {name for name in entries if name.endswith("/IGT.csv")}
    actual = {p.relative_to(raw).as_posix() for p in raw.glob("s-*/IGT.csv")}
    if expected != actual:
        raise ValueError(f"Behavioral file inventory mismatch, missing={sorted(expected - actual)}, "
                         f"unexpected={sorted(actual - expected)}")
    tables, exclusions = [], []
    missing_counts = dict.fromkeys(COLUMNS, 0)
    for name, entry in sorted(entries.items()):
        path = raw / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Publisher SHA-256 mismatch: {path}")
        if name not in expected:
            continue
        participant = name.split("/")[0]
        try:
            frame, missing, errors = parse_trials(path, participant)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as error:
            exclusions.append({"participant": participant, "reasons": [str(error)]})
            continue
        for col in missing_counts:
            missing_counts[col] += missing.get(col, 0)
        if errors:
            exclusions.append({"participant": participant, "reasons": errors})
        else:
            tables.append(frame)
    if not tables:
        raise ValueError("No valid participant sequences")
    trials = pd.concat(tables, ignore_index=True)
    audit = {
        "dataset": "Mendeley Data 2pw2m39yct v2",
        "doi": source["doi"],
        "license": source["license"],
        "behavior_files": len(expected),
        "verified_files": len(entries),
        "participants_included": len(tables),
        "trials_included": len(trials),
        "trials_per_session": {str(k): int(n) for k, n in trials["session"].value_counts().sort_index().items()},
        "missing_by_source_column": missing_counts,
        "exclusions": exclusions,
        "initial_balance": START_BALANCE,
        "source_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "trials.csv", index=False)
    audit["processed_sha256"] = hashlib.sha256((out / "trials.csv").read_bytes()).hexdigest()
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit
