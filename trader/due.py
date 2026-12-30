"""Is the evening run due? GitHub starts scheduled jobs hours late, so the workflow
asks for one every hour from the morning on. This decides what each start should do:
run now, wait for tonight's closing prices, or stop because tonight's run is done.

    python -m trader.due        # writes go=true/false for the workflow, waiting if need be
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
LONDON = ZoneInfo("Europe/London")
READY = (17, 45)  # UK time. Closing prices taken at 17:52 on 17 Dec 2026 matched the final ones.
MAX_WAIT = timedelta(minutes=90)


def decide(now: datetime, last_run: datetime | None) -> tuple[bool, float]:
    """(should this start do the run?, seconds to wait first)"""
    now = now.astimezone(LONDON)
    ready = now.replace(hour=READY[0], minute=READY[1], second=0, microsecond=0)
    if now.weekday() < 5 and now < ready and ready - now <= MAX_WAIT:
        return True, (ready - now).total_seconds()
    # the latest weekday evening that has already come round
    while ready > now or ready.weekday() >= 5:
        ready -= timedelta(days=1)
    return last_run is None or last_run < ready, 0.0


def last_run(root: Path) -> datetime | None:
    f = root / "data" / "status.json"
    if not f.exists():
        return None
    at = json.loads(f.read_text()).get("run_at")
    return datetime.fromisoformat(at) if at else None


def main() -> int:
    go, wait = decide(datetime.now(timezone.utc), last_run(ROOT))
    if wait:
        print(f"Waiting {wait / 60:.0f} minutes for tonight's closing prices.", flush=True)
        time.sleep(wait)
    print("Running." if go else "Nothing to do: the latest evening's run is already done.")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            out.write(f"go={'true' if go else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
