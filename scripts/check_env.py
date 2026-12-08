"""Report the Isaac Sim version, GPU, asset root, and conveyor extension. Exit 1 if a check fails."""

import argparse
import json
import os
import sys

REPORT_TAG = "ENV_REPORT "


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--headless", dest="headless", action="store_true", default=None)
    view.add_argument("--gui", dest="headless", action="store_false")
    parser.add_argument("--asset-root", help="asset root URL or local mirror path")
    args = parser.parse_args()
    headless = args.headless if args.headless is not None else not os.environ.get("DISPLAY")

    from isaac_cells.sim import close, launch

    launch(headless=headless)
    from isaac_cells.sim.env_check import check

    report = check(asset_root=args.asset_root)
    # One tagged line, so callers can find it among Kit's log output.
    print(REPORT_TAG + json.dumps(report.as_dict()), flush=True)
    close()
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
