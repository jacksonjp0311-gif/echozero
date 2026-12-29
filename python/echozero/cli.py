"""EchoZero v1.0.0 Pure-Python CLI & Cross-Language SHA-256 Receipt Verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def compute_canonical_sha256(obj: dict) -> str:
    payload = {k: v for k, v in obj.items() if k != "sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_receipt(path: str | Path) -> tuple[bool, str, str, str]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = str(raw.get("schema_version", "unknown"))
    recorded = str(raw.get("sha256", ""))
    computed = compute_canonical_sha256(raw)
    return (bool(recorded) and recorded == computed, schema, recorded, computed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="echozero-py", description="EchoZero v1.0.0 Python SDK & Receipt Verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)
    vr = sub.add_parser("verify-receipt", help="Verify canonical SHA-256 hardware benchmark receipt")
    vr.add_argument("receipt_path", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "verify-receipt":
        ok, schema, rec, comp = verify_receipt(args.receipt_path)
        st = "VALID" if ok else "INVALID"
        print(f"echozero-py verify-receipt | {st} | {schema} | {rec[:16]}...")
        if not ok:
            print(f"  recorded: {rec}\n  computed: {comp}", file=sys.stderr)
            return 1
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
