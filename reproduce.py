"""Compute plot data and the manuscript table from scratch in a temporary directory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
OUT = ROOT / "output"

def run(root, cmd, log):
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    env.pop("PYTHONOPTIMIZE", None)
    task = subprocess.run(cmd, cwd=root, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    (root / log).write_text(task.stdout)
    if task.returncode:
        print(task.stdout[-2400:], file=sys.stderr)
        task.check_returncode()
    print(f"  passed  {log}", flush=True)

def compare(root):
    import numpy as np
    checks = sorted(REF.glob("*.dat"))
    assert len(checks) == 14 and {f.name for f in checks} == {f.name for f in root.glob("*.dat")}
    for path in checks:
        actual = root / path.name
        assert actual.read_text().splitlines()[0] == path.read_text().splitlines()[0]
        new, ref = (np.loadtxt(f, skiprows=1) for f in (actual, path))
        tol = 1.01e-3 if "sweep" in path.name else 1.01e-6
        np.testing.assert_allclose(new, ref, rtol=0., atol=tol, equal_nan=False, err_msg=path.name)
    assert (root / "table_rows.tex").read_text() == (REF / "table_rows.tex").read_text()
    print("  passed  14 data files and every displayed table entry", flush=True)

def main():
    if not __debug__:
        raise SystemExit("Run without -O so that numerical assertions are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also compile the plots and table using pdfLaTeX")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(ROOT / "checks", root / "checks", ignore=shutil.ignore_patterns("__pycache__"))
        print("Running all calculations with no saved schedules as input.", flush=True)
        for name in ("optimize", "transfer", "linkage", "endpoint_tests", "grid"):
            run(root, [sys.executable, "checks/"+name+".py"], name+".txt")
        with ZipFile(root / "generated.zip", "w") as z:
            for f in root.glob("*.dat"):
                z.write(f, f.name)
        run(root, [sys.executable, "checks/check_strands.py", "generated.zip"], "audit.txt")
        compare(root)
        keep = ["*.dat", "*.txt", "*.csv", "table_rows.tex", "checks/comparison.csv"]
        if args.pdf:
            shutil.copy2(ROOT / "plots.tex", root)
            for _ in range(2):
                run(root, ["pdflatex", "-no-shell-escape", "-halt-on-error",
                           "-interaction=nonstopmode", "plots.tex"], "plots-build.log")
            keep.append("plots.pdf")
        OUT.mkdir(exist_ok=True)
        for pattern in keep:
            for source in root.glob(pattern):
                shutil.copy2(source, OUT / source.name)
        print("Results written to output/")

if __name__ == "__main__":
    main()
