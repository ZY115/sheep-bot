"""Local build and load checks only. Never starts a solver or an episode."""
from argparse import ArgumentParser

from . import Resume, __version__, prepare, verify


def main():
    parser = ArgumentParser(prog="python3 -m resume_kit")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check packaged inputs without compiling")
    commands.add_parser("info", help="Check the local library without playing a game")
    build = commands.add_parser("prepare", help="Build for this computer and check symbols")
    build.add_argument("--zig", help="Windows only, path to zig.exe 0.15.2")
    build.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        print(f"Resume {__version__} sources OK ({len(verify())} files)")
        return
    if args.command == "prepare":
        prepare(zig=args.zig, rebuild=args.rebuild)
    Resume()
    print(f"Resume {__version__} ready")


if __name__ == "__main__":
    main()
