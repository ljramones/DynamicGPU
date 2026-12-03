Analysis scripts for step 5 (Python 3, standard library only). Each reads the `raw-*` records from a Surefire XML or a
Maven log in the run directories:

- `stack.py <suite.xml>`: the whole-stack arm table and paired ratios
- `decode.py <suite.xml>`: decode span medians and the 4K → 32K delta
- `soak.py <suite.xml>`: soak windows, per-minute table and memory
- `route.py <logs...> --out=route.json`: per-case paired routing ratios and verdicts (the predeclared rule); `matrix.py route.json <section>` prints the matrices
- `selector.py <perf.csv>`: selector regret per observation
- `heldout.py <logs...>`: the held-out selector cases
- `export.py <out> <baseline> <routing> <phase2b>`: the raw CSVs in this folder
