"""Batch data generation CLI (see ``isaac_cells.batch``).

python scripts/gen.py --layouts examples/layouts/*.yaml --seeds 0:100 --workers 4 --out data/
"""

import sys

from isaac_cells.batch import main

if __name__ == "__main__":
    sys.exit(main())
