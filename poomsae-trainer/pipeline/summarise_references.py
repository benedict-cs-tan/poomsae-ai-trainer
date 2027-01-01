# Summarise the elite reference kicks: how many, lowest, median and highest of each measurement.
# Kicks marked in references/review.yaml are left out.
# Usage: python pipeline/summarise_references.py [my_kicks.csv]
# With my_kicks.csv (made by measure_reference.py on my own clip), my kicks are shown next to the range.
import csv
import sys
import numpy as np
import yaml

HIGH_KICK = ["knee_deg", "height", "hold_s"]
TIMING = ["gap_s", "rechamber_deg", "rechamber_pause_s", "extend_s", "extend_speed_dps", "retract_s"]


def kick_name(row):
    return f"{row['clip']}_athlete{row['athlete']}_{row['leg']}"


def usable(row, measurement, review):
    """False if review.yaml says to leave this measurement of this kick out."""
    skip = review.get(kick_name(row), {}).get("skip")
    return not (skip == "all" or (skip == "timing" and measurement in TIMING))


def summarise(refs, review):
    """For each measurement: (number of kicks, lowest, median, highest)."""
    summary = {}
    for m in HIGH_KICK + TIMING:
        values = [float(r[m]) for r in refs if usable(r, m, review)]
        summary[m] = (len(values), min(values), float(np.median(values)), max(values))
    return summary


if __name__ == "__main__":
    review = yaml.safe_load(open("references/review.yaml")) or {}
    refs = list(csv.DictReader(open("references/references.csv")))
    mine = list(csv.DictReader(open(sys.argv[1]))) if len(sys.argv) > 1 else []

    header = f"{'measurement':20s} {'kicks':>5s} {'lowest':>8s} {'median':>8s} {'highest':>8s}"
    for row in mine:
        header += f"  {'my ' + row['leg']:>13s}"
    print(header)
    for m, (n, low, med, high) in summarise(refs, review).items():
        line = f"{m:20s} {n:5d} {low:8.2f} {med:8.2f} {high:8.2f}"
        for row in mine:
            v = float(row[m])
            flag = "below" if v < low else "above" if v > high else ""
            line += f"  {v:7.2f} {flag:5s}"
        print(line)
