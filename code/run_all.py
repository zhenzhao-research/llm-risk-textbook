"""一键运行全部实验脚本（18 个编号实验 + lab09 扩展）与测试。

用法: python run_all.py            # 跑全部实验 + pytest
      python run_all.py --no-tests # 只跑实验
"""
from __future__ import annotations
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    args = sys.argv[1:]
    labs = sorted((ROOT / "labs").glob("lab*.py"))
    t0 = time.time()
    failed = []
    for p in labs:
        t = time.time()
        r = subprocess.run([sys.executable, str(p)], cwd=ROOT, capture_output=True, text=True)
        status = "OK" if r.returncode == 0 else "FAIL"
        print(f"[{status}] {p.name} ({time.time()-t:.1f}s)")
        if r.returncode != 0:
            failed.append((p.name, r.stderr[-800:]))
    print(f"实验: {len(labs)-len(failed)}/{len(labs)} 通过，耗时 {time.time()-t0:.1f}s")
    if failed:
        for n, e in failed:
            print("---", n, "\n", e)
        sys.exit(1)
    if "--no-tests" not in args:
        rc = subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests" / "test_labs.py")], cwd=ROOT)
        sys.exit(rc)


if __name__ == "__main__":
    main()
