import sys
from pathlib import Path

# Add the directory containing this file to sys.path to support imports in sem_scan.py
current_dir = str(Path(__file__).parent)
if sys.path[0] != current_dir:
    sys.path.insert(0, current_dir)
