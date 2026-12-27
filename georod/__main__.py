"""GeoRoD V1.7. The training commands use the adjacent Swift source tree."""
import argparse
from importlib import import_module
import sys


def main():
    commands = {"data": "data", "check": "protocol", "infer": "predict", "eval": "evaluate"}
    parser = argparse.ArgumentParser(prog="python -m georod", description=__doc__)
    parser.add_argument("command", choices=["sft", "rlhf", *commands])
    command = parser.parse_args(sys.argv[1:2]).command
    if command in ("sft", "rlhf"):
        from .pipelines.train.training import run
        run(command, sys.argv[2:])
    else:
        entry = import_module("georod." + commands[command])
        entry.main(sys.argv[2:])


if __name__ == "__main__":
    main()
