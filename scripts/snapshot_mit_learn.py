"""Refresh the offline MIT Learn snapshot used when the API is unreachable.

Run:  python scripts/snapshot_mit_learn.py
Sends only the fixed topic queries in integrations/mit/learn_catalog.py.
"""
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from integrations.mit.learn_catalog import (SNAPSHOT_PATH,  # noqa: E402
                                            TOPIC_QUERIES, MITLearnClient)


def main():
    client = MITLearnClient()
    topics = {}
    for cid in TOPIC_QUERIES:
        topics[cid] = client.topic_resources(cid)
        print(f"\n## {cid}")
        for kind in ("courses", "videos"):
            for r in topics[cid][kind]:
                origin = f" — {r['course']}" if r["course"] else ""
                print(f"  {kind[:-1]:6} {r['title'][:60]}{origin[:50]}")
    SNAPSHOT_PATH.write_text(json.dumps(
        {"date": date.today().isoformat(), "source": "api.learn.mit.edu",
         "topics": topics}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nWrote {SNAPSHOT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
