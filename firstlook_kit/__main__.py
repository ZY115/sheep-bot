"""Only build or inspect the local library. No game or benchmark imports."""
import argparse

from . import OneFlex, __version__, prepare, library


def main() -> None:
    parser = argparse.ArgumentParser(prog="python3 -m firstlook_kit")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare", help="compile OneFlex for this machine")
    build.add_argument("--zig", help="Windows only, path to Zig 0.15.2")
    build.add_argument("--rebuild", action="store_true")
    commands.add_parser("info", help="verify local sources, parameters and binary")
    args = parser.parse_args()
    path = prepare(zig=args.zig, rebuild=args.rebuild) if args.command == "prepare" else library()
    OneFlex()  # Resolve the four native entry points and verify the model, no inference.
    print(f"OneFlex {__version__} ready", path)


if __name__ == "__main__":
    main()
