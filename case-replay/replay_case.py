"""Replay the saved Werkzeug-derived candidates and their original tests."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "original": (True, True, True),
    "DeepSeek V4.1 Flash, Ordinary": (True, False, False),
    "DeepSeek V4.1 Flash, RefactorSeal": (True, True, False),
    "Qwen 3.8 Flash Next, Ordinary": (True, False, False),
    "Qwen 3.8 Flash Next, RefactorSeal": (True, True, True),
}


def run_variant(files):
    with tempfile.TemporaryDirectory(prefix="refactorseal-replay-") as directory:
        checkout = Path(directory)
        (checkout / "src").mkdir()
        for name, contents in files.items():
            relative = Path(name)
            if relative.parent != Path("src"):
                raise ValueError(f"Unexpected snapshot path {relative}")
            (checkout / relative).write_text(contents, encoding="utf-8")
        shutil.copytree(ROOT / "test", checkout / "test")

        def passes(script):
            result = subprocess.run(
                [sys.executable, str(checkout / "test" / script)],
                cwd=checkout,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.returncode == 0

        return passes("public.py"), passes("differential.py"), (checkout / "src" / "bits.py").exists()


def main():
    snapshots = json.loads((ROOT / "snapshots.json").read_text(encoding="utf-8"))
    if snapshots.keys() != EXPECTED.keys():
        raise ValueError("The saved candidate list differs from the case.")
    print(f"{'Candidate':34} {'Public tests':13} {'Extra checks':13} Old file present")
    for label, files in snapshots.items():
        outcome = run_variant(files)
        if outcome != EXPECTED[label]:
            raise ValueError(f"{label}: expected {EXPECTED[label]}, observed {outcome}")
        public, extra, original = outcome
        print(f"{label:34} {('pass' if public else 'fail'):13} {('pass' if extra else 'fail'):13} {'yes' if original else 'no'}")


if __name__ == "__main__":
    main()
