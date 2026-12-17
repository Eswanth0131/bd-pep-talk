## Report the bundled commit and build age to detect stale Colab code.

from __future__ import annotations

import json
import os
import time
from typing import Dict, Optional

BUILD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "BUILD.json")
## Warn when the packaged code is more than 24 hours old.
STALE_AFTER_HOURS = 24.0


def read() -> Optional[Dict]:
    try:
        with open(BUILD_FILE) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def describe() -> str:
    info = read()
    if info is None:
        return ("code: a git checkout (no BUILD.json), so it is whatever this "
                "working tree holds")
    age_h = (time.time() - float(info.get("built_at_unix", 0))) / 3600.0
    line = (f"code: {info.get('commit', '?')} on {info.get('ref', '?')}, "
            f"packaged {info.get('built_at', '?')} ({age_h:.1f} h ago)")
    if age_h > STALE_AFTER_HOURS:
        line += ("\n  WARNING: this build is over "
                 f"{STALE_AFTER_HOURS:.0f} h old. If anything has been fixed "
                 "since, rebuild pep-talk-code.zip and replace it in Drive "
                 "before trusting these results.")
    return line


def announce() -> None:
    print(describe(), flush=True)
