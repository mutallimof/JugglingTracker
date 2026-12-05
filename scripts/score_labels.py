"""Score touch tables against your hand labels.
  python scripts/score_labels.py labels/IMG_9790.txt out/IMG_9790_touches.csv [more.csv ...]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from football_tracker.scoring import print_score

if len(sys.argv) < 3:
    sys.exit(__doc__)
print_score(sys.argv[1], sys.argv[2:])
