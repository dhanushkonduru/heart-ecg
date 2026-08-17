"""Launch the console.

    python -m service.run [--port 8000]

Boot loads the cached recordings, the provenance store and the trained
checkpoint, so the first start after a fresh clone takes as long as the
adapter's cache build. Subsequent starts are seconds.
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()

    print(f"\n  console:  http://{args.host}:{args.port}/console")
    print(f"  api:      http://{args.host}:{args.port}/api")
    print(f"  docs:     http://{args.host}:{args.port}/docs\n")

    uvicorn.run("service.api:app", host=args.host, port=args.port,
                reload=args.reload)


if __name__ == "__main__":
    main()
