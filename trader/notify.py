"""Send a short summary to your phone through ntfy (https://ntfy.sh).

The channel name comes from the NTFY_TOPIC secret, so it never appears in the code.
    python -m trader.notify            # evening summary
    python -m trader.notify --test     # test message
    python -m trader.notify --failed   # alert that the run had a problem
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = "https://bozgithub.github.io/ftse-paper-trader/"


def send(title: str, body: str, priority: str = "default", tags: str = "chart_with_upwards_trend") -> None:
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        print("NTFY_TOPIC secret not set; no notification sent.")
        return
    r = requests.post(
        f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), timeout=20,
        headers={"Title": title.encode("utf-8"), "Priority": priority, "Tags": tags, "Click": DASHBOARD},
    )
    print("ntfy:", r.status_code)


def summary(root: Path) -> tuple[str, str, bool]:
    listing_path = root / "docs" / "portfolios.json"
    listing = json.loads(listing_path.read_text()) if listing_path.exists() else [{"name": "A", "file": "data.json"}]
    lines, problem, day = [], False, ""
    for p in listing:
        f = root / "docs" / p["file"]
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        s, st = d["summary"], d.get("status", {})
        day = st.get("last_date") or day
        short = p["name"].split("·")[0].strip()
        lines.append(f"{short}: £{s['value']:,.0f} ({s['return_pct']:+.1f}%)"
                     + (f" vs avg share {s['avg_share_return_pct']:+.1f}%" if s.get("avg_share_return_pct") is not None else ""))
        todays = [t for t in d.get("trades", []) if t.get("date") == st.get("last_date")]
        for t in todays:
            lines.append(f"  {'Bought' if t['side'] == 'BUY' else 'Sold'} {t['symbol'].replace('.L', '')} £{t['value_gbp']:,.0f}")
        queued = [o["symbol"].replace(".L", "") for o in d.get("pending", [])]
        buys = [o["symbol"].replace(".L", "") for o in d.get("pending", []) if o["side"] == "BUY"]
        sells = [o["symbol"].replace(".L", "") for o in d.get("pending", []) if o["side"] == "SELL"]
        if queued:
            lines.append("  Tomorrow: " + "; ".join(x for x in (
                f"buy {', '.join(buys)}" if buys else "", f"sell {', '.join(sells)}" if sells else "") if x))
        if st.get("ok") is False:
            problem = True
            lines.append(f"  Problem: {(st.get('problems') or ['see dashboard'])[0]}")
    return f"Paper trader {day}" + (" (problem)" if problem else ""), "\n".join(lines) or "No data yet.", problem


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--failed", action="store_true")
    a = ap.parse_args(argv)
    if a.test:
        send("Paper trader test", "Notifications are working. You'll get a summary each weekday evening.", tags="white_check_mark")
        return 0
    title, body, problem = summary(ROOT)
    if a.failed or problem:
        send(title if problem else "Paper trader: run failed", body + "\nThe run hit a problem; no new trades were decided.",
             priority="high", tags="warning")
    else:
        send(title, body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
