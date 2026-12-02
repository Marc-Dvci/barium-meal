# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Worker processes after the parent has trained a model, in the order the rebuild uses.

The rebuild trains the realism model in the main process and then forges decoys in worker processes that score with
it. A worker forked from a process that has already run LightGBM's OpenMP threads waits forever at its first
multithreaded call, so the workers start as fresh interpreters on every system."""

import os
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "person.json.gz"

SCRIPT = """
import sys
from pathlib import Path
from barium.adversaries.gbdt import fit, labelled_copies
person, model = Path(sys.argv[1]), sys.argv[2]
fit(labelled_copies([person] * 4, "workers-guide", 0.2)).model.booster_.save_model(model)
scored = labelled_copies([person] * 4, "workers-scored", 0.2, scorer_path=model)
print(len(scored), int(scored["label"].sum()))
"""


def test_workers_forge_with_a_model_the_main_process_trained(tmp_path):
    env = {**os.environ, "BARIUM_WORKERS": "2"}
    done = subprocess.run([sys.executable, "-c", SCRIPT, str(FIXTURE), str(tmp_path / "realism.txt")], env=env,
                          capture_output=True, text=True, timeout=240, check=False)
    assert done.returncode == 0, done.stderr
    visits, decoys = map(int, done.stdout.split())
    assert visits > decoys > 0
