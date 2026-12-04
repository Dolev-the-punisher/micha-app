"""The nightly scan on GitHub's servers: runs the app's scan and publishes it for the phone app."""
import json
import os
import shutil
import sys

import micha_app

micha_app.run_scan(os.environ.get("UNIVERSE", "all"))
if micha_app.JOB["error"]:
    sys.exit(1)
os.makedirs("docs/data", exist_ok=True)
for name in ("scan_latest.json", "all_latest.json"):
    shutil.copy(os.path.join(micha_app.DATA, name), os.path.join("docs/data", name))
s = json.load(open("docs/data/scan_latest.json", encoding="utf-8"))
print(f"scanned {s['scanned']}, passed {len(s['good'])}, candles {s['candle_date']}")
