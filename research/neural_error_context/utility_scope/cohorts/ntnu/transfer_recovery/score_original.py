"""Run the registered NTNU scorer, serving exact verified coordinate ranges from local storage."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NTNU = HERE.parent
SCOPE = NTNU.parent.parent
sys.path[:0] = [str(NTNU), str(SCOPE / 'reverse_observer'), str(SCOPE)]

from new_panel import verified
from recover import inventory
from coordinate_transport import local_ranges
import range_zip
import velocity_sources


def main():
    identity = verified('ntnu')
    records = json.loads((NTNU / 'reservation.json').read_text())['records']
    components = inventory()
    if len(components) != 16 or not all(row['complete_crc'] for row in components):
        raise RuntimeError('The 16 original U/V members have not all passed publisher CRC')
    offline = local_ranges(records)
    # Original coordinate() and data_start() resolve bounded in range_zip.
    # All U/V members are present; an unexpected range is an error.
    range_zip.bounded = offline
    velocity_sources.bounded = offline
    from fresh_score import run
    print('validated dataset binding', identity, '16 original velocity members and 24 coordinate hashes', flush=True)
    run('ntnu')


if __name__ == '__main__':
    main()
