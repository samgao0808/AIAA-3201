"""Extract scheduler wait and execution time from saved jjobs -l output."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import re

EVENT = re.compile(r"^(\w{3} \w{3} \d{1,2} \d\d:\d\d:\d\d): (Submitted from|Started on|Done successfully|Exited with)")
HEADER = re.compile(r"^Job <(\d+)>, Job Name <([^>]+)>,")
EVENT_KEYS = {"Submitted from": "submitted", "Started on": "started",
              "Done successfully": "ended", "Exited with": "ended"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()
    rows = []
    for line in args.raw.read_text().splitlines():
        if match := HEADER.match(line):
            rows.append({"job_id": match[1], "job_name": match[2]})
        elif match := EVENT.match(line):
            moment = datetime.strptime(f"{args.year} {match[1]}", "%Y %a %b %d %H:%M:%S")
            rows[-1][EVENT_KEYS[match[2]]] = moment
            if EVENT_KEYS[match[2]] == "ended":
                rows[-1]["status"] = "DONE" if match[2] == "Done successfully" else "EXIT"
    for row in rows:
        if "started" in row:
            row["queue_minutes"] = round((row["started"] - row["submitted"]).total_seconds() / 60, 3)
        if "ended" in row and "started" in row:
            row["scheduler_run_seconds"] = (row["ended"] - row["started"]).total_seconds()
        for key in ("submitted", "started", "ended"):
            if key in row:
                row[key] = row[key].isoformat() + "+08:00"
    with args.output.open("x", newline="") as handle:
        fields = ["job_id", "job_name", "status", "submitted", "started", "ended",
                  "queue_minutes", "scheduler_run_seconds"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: int(row["job_id"])))


if __name__ == "__main__":
    main()
