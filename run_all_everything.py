import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def which(exe):
    return shutil.which(exe)


def run_step(name, cmd, cwd=None):
    start = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    duration = time.time() - start
    ok = proc.returncode == 0
    return {
        "name": name,
        "cmd": " ".join(cmd),
        "cwd": str(cwd) if cwd is not None else "",
        "ok": ok,
        "skipped": False,
        "duration": duration,
        "output": proc.stdout,
        "returncode": proc.returncode,
    }


def _progress_bar(done, total, width=28):
    done = int(done)
    total = int(total) if int(total) > 0 else 1
    frac = min(max(done / total, 0.0), 1.0)
    filled = int(round(frac * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _print_step(i, n, name):
    bar = _progress_bar(i - 1, n)
    print(f"{bar} ({i}/{n}) {name}", flush=True)


def _skipped(name, message, cwd=""):
    return {
        "name": name,
        "cmd": "",
        "cwd": cwd,
        "ok": True,
        "skipped": True,
        "duration": 0.0,
        "output": message,
        "returncode": 0,
    }


def main():
    results = []
    steps = []

    steps.append(("python_demos", [sys.executable, "run_all_demos.py"], ROOT))
    steps.append(("deep_ews_fig_eco_models", [sys.executable, "-c", "import cgdnb; print(cgdnb.run_deep_ews_eco_figure())"], ROOT))
    steps.append(("deep_ews_fig_seirx_model", [sys.executable, "-c", "import cgdnb; print(cgdnb.run_deep_ews_seir_figure())"], ROOT))
    steps.append(("deep_ews_fig_roc", [sys.executable, "-c", "import cgdnb; print(cgdnb.run_deep_ews_roc_figure())"], ROOT))

    tectonic = ROOT / "paper" / "tools" / "tectonic" / "tectonic.exe"
    if tectonic.exists():
        steps.append(("paper_pdf", [str(tectonic), "cgdnb-jss.tex"], ROOT / "paper"))
    else:
        results.append(_skipped("paper_pdf", f"tectonic not found at {tectonic}", cwd=str(ROOT / "paper")))

    total = len(steps)
    for i, (name, cmd, cwd) in enumerate(steps, start=1):
        _print_step(i, total, name)
        results.append(run_step(name, cmd, cwd=cwd))

    widest_name = max(len(r["name"]) for r in results)
    print("Full regression summary")
    print("-" * (widest_name + 22))
    for r in results:
        status = "SKIP" if r.get("skipped") else ("OK" if r["ok"] else "FAIL")
        print(f"{r['name']:<{widest_name}}  {status:>4}  {r['duration']:.2f}s")

    failed = [r for r in results if (not r["ok"]) and (not r.get("skipped"))]
    if failed:
        print("\nFailures:")
        for r in failed:
            print(f"\n== {r['name']} ==")
            if r.get("cmd"):
                print(r["cmd"])
            if r.get("cwd"):
                print(f"cwd={r['cwd']}")
            out = (r.get("output") or "").strip()
            print(out if out else "(no output)")
        sys.exit(1)


if __name__ == "__main__":
    main()
