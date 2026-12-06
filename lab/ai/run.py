"""python -m lab.ai.run <job>[,<job>...] [--dry-run]   jobs: postmortem literature ingredients diagnose report weekly"""
from __future__ import annotations

import argparse
import sys
import traceback

from lab.ai import common, diagnose, ingredients, literature, postmortem, report

JOBS = {"postmortem": postmortem.run, "literature": literature.run, "ingredients": ingredients.run,
        "diagnose": diagnose.run, "report": report.run}
WEEKLY = ("postmortem", "literature", "ingredients", "report")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    names = WEEKLY if a.jobs == "weekly" else tuple(a.jobs.split(","))
    rc = 0
    for n in names:
        try:
            print(n, "->", JOBS[n](dry=a.dry_run), flush=True)
        except Exception as e:  # noqa: BLE001  one failing job must not stop the others
            rc = 1
            print(n, "FAILED", traceback.format_exc(limit=4), flush=True)
            # diagnose counts an attempt before calling the model, so a failure here is rare and
            # must not be silent (advisor review, leftover P2)
            common.post("note", f"연구실 AI 작업 실패: {n}: {type(e).__name__}: {str(e)[:200]}", a.dry_run)
    return rc


if __name__ == "__main__":
    sys.exit(main())
