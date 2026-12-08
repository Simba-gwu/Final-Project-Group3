"""Run the dashboard snapshot with the team's separately attributed dependencies.

No model inference, audio downloads, or changes to the team checkout occur here.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-root", required=True, type=Path,
                        help="Team checkout containing asr_evaluation/, results/, reports/, and optionally data/.")
    parser.add_argument("--test", action="store_true", help="Run the five dashboard smoke checks instead of the UI.")
    args = parser.parse_args()
    group = args.group_root.expanduser().resolve()
    own_code = Path(__file__).resolve().parent
    support = [
        "asr_evaluation/__init__.py",
        "asr_evaluation/analyze_results.py",
        "asr_evaluation/evaluate_asr.py",
        "asr_evaluation/denoised_clean_control.py",
    ]
    data_folders = ["results/asr", "reports/asr", "reports/denoising_strength"]
    required = support + data_folders + [
        f"results/asr/test/predictions_{model}_denoised_clean.csv"
        for model in ["whisper-small", "wav2vec2-base-960h"]
    ]
    missing = [name for name in required if not (group / name).exists()]
    if missing:
        parser.error("The team checkout is incomplete for this snapshot. Obtain the test-control results "
                     "from the team first. Missing: " + ", ".join(missing))

    with tempfile.TemporaryDirectory(prefix="srujitha-dashboard-") as tmp:
        stage = Path(tmp)
        for name in support:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(group / name, target)
        for name in data_folders:
            shutil.copytree(group / name, stage / name,
                            ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
        shutil.copy2(own_code / "app.py", stage / "app.py")
        env = os.environ.copy()
        env.setdefault("ASR_AUDIO_ROOT", str(group))
        if args.test:
            (stage / "tests").mkdir()
            shutil.copy2(own_code / "tests/test_streamlit_smoke.py",
                         stage / "tests/test_streamlit_smoke.py")
            command = [sys.executable, "-m", "pytest", "tests/test_streamlit_smoke.py",
                       "-q", "-p", "no:cacheprovider"]
        else:
            command = [sys.executable, "-m", "streamlit", "run", str(stage / "app.py")]
        print("Using this contribution's dashboard with support files from:", group, flush=True)
        print("Temporary support copies are removed when the command exits.", flush=True)
        try:
            return subprocess.call(command, cwd=stage, env=env)
        except KeyboardInterrupt:
            return 130


if __name__ == "__main__":
    raise SystemExit(main())
