import os
import sys
import subprocess
import time
from glob import glob


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def run_demo(name, cmd, cwd, expected_patterns):
    start = time.time()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    duration = time.time() - start
    ok = proc.returncode == 0
    messages = []

    if not ok:
        messages.append(f"exit code {proc.returncode}")

    for pattern in expected_patterns:
        full_pattern = os.path.join(PROJECT_ROOT, pattern)
        matches = glob(full_pattern)
        if not matches:
            ok = False
            messages.append(f"missing outputs for pattern '{pattern}'")

    return {
        "name": name,
        "cmd": " ".join(cmd),
        "cwd": cwd,
        "ok": ok,
        "duration": duration,
        "detail": "; ".join(messages),
        "output": proc.stdout,
    }


def main():
    demos = [
        {
            "name": "paper_demo_timeseries_may",
            "cmd": [sys.executable, "demo_timeseries_may.py"],
            "cwd": os.path.join(PROJECT_ROOT, "paper"),
            "patterns": [
                os.path.join("paper", "output", "may_simulation.csv"),
                os.path.join("paper", "output", "may_ews.csv"),
                os.path.join("paper", "output", "may_kendall_tau.csv"),
                os.path.join("paper", "output", "fig_may_timeseries_ews.png"),
                os.path.join("paper", "output", "fig_may_diagnostics.png"),
            ],
        },
        {
            "name": "paper_demo_spatial_moran",
            "cmd": [sys.executable, "demo_spatial_moran.py"],
            "cwd": os.path.join(PROJECT_ROOT, "paper"),
            "patterns": [
                os.path.join("paper", "output", "spatial_moran_demo.csv"),
                os.path.join("paper", "output", "fig_spatial_moran.png"),
                os.path.join("paper", "output", "fig_spatial_moran_extra.png"),
            ],
        },
        {
            "name": "paper_demo_advanced_timeseries_methods",
            "cmd": [sys.executable, "demo_advanced_timeseries_methods.py"],
            "cwd": os.path.join(PROJECT_ROOT, "paper"),
            "patterns": [
                os.path.join("paper", "output", "saddle_node_ews.csv"),
                os.path.join("paper", "output", "saddle_node_rqa.csv"),
                os.path.join("paper", "output", "saddle_node_dmd.csv"),
                os.path.join("paper", "output", "saddle_node_ml_prob.csv"),
                os.path.join("paper", "output", "fig_saddle_node_advanced_methods.png"),
                os.path.join("paper", "output", "fig_saddle_node_recurrence_dmd.png"),
                os.path.join("paper", "output", "fig_saddle_node_ml_weights.png"),
            ],
        },
        {
            "name": "paper_demo_pde_allen_cahn",
            "cmd": [sys.executable, "demo_pde_allen_cahn.py"],
            "cwd": os.path.join(PROJECT_ROOT, "paper"),
            "patterns": [
                os.path.join("paper", "output", "allen_cahn_spatial_ews.csv"),
                os.path.join("paper", "output", "fig_allen_cahn_spatial_ews.png"),
                os.path.join("paper", "output", "fig_allen_cahn_snapshots.png"),
            ],
        },
        {
            "name": "paper_demo_cgdnb_teleconnection",
            "cmd": [sys.executable, "demo_cgdnb_teleconnection.py"],
            "cwd": os.path.join(PROJECT_ROOT, "paper"),
            "patterns": [
                os.path.join("paper", "output", "fig_cgdnb_teleconnection_validation.png"),
                os.path.join("paper", "output", "fig_cgdnb_teleconnection_validation.pdf"),
                os.path.join("paper", "output", "cgdnb_teleconnection_recovery.csv"),
            ],
        },
        {
            "name": "paper_demo_graph_dmd_recovery",
            "cmd": [sys.executable, "demo_graph_dmd_recovery.py"],
            "cwd": os.path.join(PROJECT_ROOT, "paper"),
            "patterns": [
                os.path.join("paper", "output", "fig_graph_dmd_recovery_validation.png"),
                os.path.join("paper", "output", "fig_graph_dmd_recovery_validation.pdf"),
                os.path.join("paper", "output", "graph_dmd_recovery_metrics.csv"),
            ],
        },
        {
            "name": "paper_demo_cgdnb_null_calibration",
            "cmd": [sys.executable, "demo_cgdnb_null_calibration.py"],
            "cwd": os.path.join(PROJECT_ROOT, "paper"),
            "patterns": [
                os.path.join("paper", "output", "fig_cgdnb_null_calibration.png"),
                os.path.join("paper", "output", "fig_cgdnb_null_calibration.pdf"),
                os.path.join("paper", "output", "cgdnb_null_calibration_summary.csv"),
            ],
        },
        {
            "name": "examples_demo_timeseries",
            "cmd": [sys.executable, "demo_timeseries.py"],
            "cwd": os.path.join(PROJECT_ROOT, "examples"),
            "patterns": [
                os.path.join("paper", "output", "fig_example_timeseries.png"),
                os.path.join("paper", "output", "example_timeseries_may_simulation.csv"),
                os.path.join("paper", "output", "example_timeseries_may_ews.csv"),
            ],
        },
        {
            "name": "examples_demo_critical_types",
            "cmd": [sys.executable, "demo_critical_types.py"],
            "cwd": os.path.join(PROJECT_ROOT, "examples"),
            "patterns": [
                os.path.join("paper", "output", "fig_example_critical_types.png"),
            ],
        },
        {
            "name": "examples_demo_dynamics_stability",
            "cmd": [sys.executable, "demo_dynamics_stability.py"],
            "cwd": os.path.join(PROJECT_ROOT, "examples"),
            "patterns": [
                os.path.join("paper", "output", "fig_example_dynamics_stability.png"),
            ],
        },
        {
            "name": "examples_demo_phasespace_rqa",
            "cmd": [sys.executable, "demo_phasespace_rqa.py"],
            "cwd": os.path.join(PROJECT_ROOT, "examples"),
            "patterns": [
                os.path.join("paper", "output", "fig_example_rqa_metrics.png"),
                os.path.join("paper", "output", "fig_example_rqa_recurrence.png"),
            ],
        },
        {
            "name": "examples_demo_ml_window_classifier",
            "cmd": [sys.executable, "demo_ml_window_classifier.py"],
            "cwd": os.path.join(PROJECT_ROOT, "examples"),
            "patterns": [
                os.path.join("paper", "output", "fig_example_ml_probability.png"),
                os.path.join("paper", "output", "fig_example_ml_weights.png"),
                os.path.join("paper", "output", "example_ml_prob.csv"),
            ],
        },
    ]

    results = []
    for spec in demos:
        res = run_demo(spec["name"], spec["cmd"], spec["cwd"], spec["patterns"])
        results.append(res)

    widest_name = max(len(r["name"]) for r in results)
    print("Demo regression summary")
    print("-" * (widest_name + 20))
    for r in results:
        status = "OK" if r["ok"] else "FAIL"
        line = f"{r['name']:<{widest_name}}  {status:>4}  {r['duration']:.2f}s"
        if r["detail"]:
            line += f"  ({r['detail']})"
        print(line)

    failed = [r for r in results if not r["ok"]]
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
