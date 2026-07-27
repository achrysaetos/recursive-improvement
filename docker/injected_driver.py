"""Trusted JSON-in/JSON-out task driver. Inject read-only for one case."""

import json
import sys


def main():
    if len(sys.argv) != 2:
        raise SystemExit("candidate source root is required")
    sys.path.insert(0, sys.argv[1])
    line = sys.stdin.readline()
    if not line or sys.stdin.read():
        raise SystemExit("exactly one JSON input is required")
    request = json.loads(line)
    if not isinstance(request, dict) or set(request) != {"id", "input"}:
        raise SystemExit("invalid request envelope")
    from challenge.solution import solve

    output = solve(request["input"])
    result = {"id": request["id"], "output": output}
    sys.stdout.write(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
