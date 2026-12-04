import subprocess
import sys
import time
from pathlib import Path

import config

# Each student should add their Python file steps here
STEPS = [
    ("Data Cleaning", "src/clean.py"),
    ("Features and leakage checks", "src/features.py"),
    ("Trends and hospital analysis", "src/trends.py"),
]

#runs each of the steps (files) listed above
def main():
    t0 = time.time()
    rows = []
    for name, script in STEPS:
        print(f"\n===== {name} ({script}) =====", flush=True)
        t = time.time()
        subprocess.run([sys.executable, str(config.ROOT / script)], check=True, cwd=config.ROOT)
        rows.append((name, time.time() - t))
        print(f"----- {name}: {rows[-1][1]:.0f} s", flush=True)
    total = time.time() - t0
    with open(config.TAB_DIR / "runtime.csv", "w") as f:
        f.write("step,seconds\n")
        for n, s in rows:
            f.write(f"{n},{s:.0f}\n")
        f.write(f"total,{total:.0f}\n")
    print(f"\nall steps finished in {total / 60:.1f} minutes")

if __name__ == "__main__":
    main()
