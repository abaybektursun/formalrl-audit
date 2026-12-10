#!/usr/bin/env python3
"""
Atomic lock-safe registry controller for concurrent multi-coordinator mathematical swarms.
Usage:
  python scripts/registry_ctl.py status
  python scripts/registry_ctl.py claim --id A1 --worker coord-1
  python scripts/registry_ctl.py complete --id A1 --worker coord-1 --theorem theorems/THM-A1.md --test verify/test_thm_a1.py --summary "..."
  python scripts/registry_ctl.py kill --id A1-conj1 --worker coord-1 --doc kills/KILL-A1-conj1.md --summary "..."
  python scripts/registry_ctl.py add --id A5 --track A --title "..." --description "..." --priority 1
"""
from __future__ import annotations
import argparse
import datetime as dt
import fcntl
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REG_PATH = ROOT / "REGISTRY.json"
LOCK_PATH = ROOT / ".registry.lock"


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def with_registry(mutator):
    LOCK_PATH.touch(exist_ok=True)
    with open(LOCK_PATH, "r+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            data = json.loads(REG_PATH.read_text(encoding="utf-8"))
            res = mutator(data)
            data["updated_at"] = now_iso()
            tmp = REG_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            tmp.replace(REG_PATH)
            return res
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")

    p_claim = sub.add_parser("claim")
    p_claim.add_argument("--id", required=True)
    p_claim.add_argument("--worker", required=True)

    p_comp = sub.add_parser("complete")
    p_comp.add_argument("--id", required=True)
    p_comp.add_argument("--worker", required=True)
    p_comp.add_argument("--theorem", required=True)
    p_comp.add_argument("--test", required=True)
    p_comp.add_argument("--summary", required=True)

    p_kill = sub.add_parser("kill")
    p_kill.add_argument("--id", required=True)
    p_kill.add_argument("--worker", required=True)
    p_kill.add_argument("--doc", required=True)
    p_kill.add_argument("--summary", required=True)

    p_add = sub.add_parser("add")
    p_add.add_argument("--id", required=True)
    p_add.add_argument("--track", required=True)
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--description", required=True)
    p_add.add_argument("--priority", type=int, default=2)

    args = ap.parse_args()

    if args.cmd == "status":
        data = json.loads(REG_PATH.read_text(encoding="utf-8"))
        probs = data.get("problems", [])
        counts = {}
        for p in probs:
            counts[p["status"]] = counts.get(p["status"], 0) + 1
        print(json.dumps({
            "counts": counts,
            "theorems_verified": len(data.get("theorems", [])),
            "conjectures_killed": len(data.get("kills", [])),
            "open_problems": [
                {"id": p["id"], "track": p["track"], "priority": p.get("priority", 2), "title": p["title"]}
                for p in sorted(probs, key=lambda x: (x.get("priority", 2), x["id"]))
                if p["status"] == "open"
            ][:20],
        }, indent=2))
        return

    if args.cmd == "claim":
        def _do(data):
            for p in data["problems"]:
                if p["id"] == args.id:
                    if p["status"] not in ("open", "stale"):
                        return {"ok": False, "reason": f"already {p['status']} by {p.get('claimed_by')}"}
                    p["status"] = "in_progress"
                    p["claimed_by"] = args.worker
                    p["claimed_at"] = now_iso()
                    return {"ok": True, "problem": p}
            return {"ok": False, "reason": "not_found"}
        print(json.dumps(with_registry(_do), indent=2))

    elif args.cmd == "complete":
        def _do(data):
            for p in data["problems"]:
                if p["id"] == args.id:
                    p["status"] = "verified"
                    p["completed_by"] = args.worker
                    p["completed_at"] = now_iso()
                    p["theorem_path"] = args.theorem
                    p["test_path"] = args.test
                    p["summary"] = args.summary
            data.setdefault("theorems", []).append({
                "id": args.id,
                "worker": args.worker,
                "theorem_path": args.theorem,
                "test_path": args.test,
                "summary": args.summary,
                "timestamp": now_iso(),
            })
            return {"ok": True}
        print(json.dumps(with_registry(_do), indent=2))

    elif args.cmd == "kill":
        def _do(data):
            for p in data["problems"]:
                if p["id"] == args.id:
                    p["status"] = "killed"
                    p["completed_by"] = args.worker
                    p["completed_at"] = now_iso()
            data.setdefault("kills", []).append({
                "id": args.id,
                "worker": args.worker,
                "doc_path": args.doc,
                "summary": args.summary,
                "timestamp": now_iso(),
            })
            return {"ok": True}
        print(json.dumps(with_registry(_do), indent=2))

    elif args.cmd == "add":
        def _do(data):
            existing = {p["id"] for p in data["problems"]}
            if args.id in existing:
                return {"ok": False, "reason": "duplicate_id"}
            item = {
                "id": args.id,
                "track": args.track,
                "priority": args.priority,
                "title": args.title,
                "description": args.description,
                "status": "open",
                "created_at": now_iso(),
            }
            data["problems"].append(item)
            return {"ok": True, "added": item}
        print(json.dumps(with_registry(_do), indent=2))


if __name__ == "__main__":
    main()
