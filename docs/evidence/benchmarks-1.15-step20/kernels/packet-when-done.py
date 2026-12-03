from pathlib import Path
import time
from packet import packet
r=Path(__file__).resolve().parent
while not all(p.is_file() for p in [r/'results/isolated/summary.json',r/'results/replay/summary.json',r/'qualification/exact/profile-exits.json']):
    time.sleep(10)
packet()
