"""Unified CLI entrypoint for Oath Ward (`oathward <command>`).

Subcommands:
  - sanitize   Run the two-pass multilingual privacy firewall on a directory.
  - verify     Run the standalone offline cryptographic bundle/OMOP/C2PA verifier.
  - benchmark  Reproduce the IndicMedPriv-3L evaluation suite.
  - serve      Start the HTTP API server (respects BACKEND_HOST / BACKEND_PORT / PORT).
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

_SUBCOMMANDS = ("sanitize", "verify", "benchmark", "serve")


def _build_top_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oathward",
        description="Oath Ward — sovereign clinical privacy firewall, offline verifier, and benchmark CLI.",
        epilog="Run `oathward <command> --help` for subcommand-specific options.",
    )
    parser.add_argument(
        "command",
        choices=_SUBCOMMANDS,
        help="Subcommand to execute.",
    )
    return parser


def _dispatch_sanitize(rest: list[str]) -> int:
    import main as sanitize_main  # noqa: PLC0415

    prev_argv = sys.argv
    try:
        sys.argv = ["oathward sanitize", *rest]
        return int(sanitize_main.main())
    finally:
        sys.argv = prev_argv


def _dispatch_verify(rest: list[str]) -> int:
    import oathward_verify  # noqa: PLC0415

    prev_argv = sys.argv
    try:
        sys.argv = ["oathward verify", *rest]
        return int(oathward_verify.main(rest))
    finally:
        sys.argv = prev_argv


def _dispatch_benchmark(rest: list[str]) -> int:
    from benchmarks.indicmedpriv_3l import leaderboard  # noqa: PLC0415

    prev_argv = sys.argv
    try:
        sys.argv = ["oathward benchmark", *rest]
        return int(leaderboard.main(rest))
    finally:
        sys.argv = prev_argv


def _dispatch_serve(rest: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="oathward serve",
        description="Start the Oath Ward HTTP API server.",
    )
    ap.add_argument("--host", default=None, help="Bind host (overrides BACKEND_HOST).")
    ap.add_argument("--port", type=int, default=None, help="Bind port (overrides BACKEND_PORT/PORT).")
    ap.add_argument(
        "--warmup",
        action="store_true",
        help="Enable background warm-up of optional local neural models.",
    )
    args = ap.parse_args(rest)
    if args.host:
        os.environ["BACKEND_HOST"] = args.host
    if args.port is not None:
        if args.port < 1 or args.port > 65535:
            ap.error("--port must be between 1 and 65535")
        os.environ["BACKEND_PORT"] = str(args.port)
    if args.warmup:
        os.environ["OATHWARD_WARMUP"] = "1"

    import api_server  # noqa: PLC0415

    if args.host:
        api_server.DEFAULT_HOST = args.host
    if args.port is not None:
        api_server.DEFAULT_PORT = args.port
    return int(api_server.main())


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in ("-h", "--help"):
        _build_top_parser().print_help()
        return 0

    cmd, rest = args_list[0], args_list[1:]
    if cmd == "sanitize":
        return _dispatch_sanitize(rest)
    if cmd == "verify":
        return _dispatch_verify(rest)
    if cmd == "benchmark":
        return _dispatch_benchmark(rest)
    if cmd == "serve":
        return _dispatch_serve(rest)

    _build_top_parser().error(f"invalid choice: {cmd!r} (choose from {', '.join(_SUBCOMMANDS)})")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
