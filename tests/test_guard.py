"""The PreToolUse guard blocks changes to the pre-registration and lets ordinary work through."""
import json, os, subprocess, sys

import pytest

BLOCK = [
    {"tool_name": "Edit", "tool_input": {"file_path": "src/confirm.py"}},
    {"tool_name": "Write", "tool_input": {"file_path": "results/real/confirmatory/attempt_0/gates.json"}},
    {"tool_name": "Edit", "tool_input": {"file_path": "manuscript/submission/main.tex"}},
    {"tool_name": "Bash", "tool_input": {"command": "python scripts/run_confirmatory.py evaluate --run real"}},
    {"tool_name": "Bash", "tool_input": {"command": "python scripts/run_confirmatory.py lock"}},
    {"tool_name": "Bash", "tool_input": {"command": "CBIS_RERUN_REASON=retry python scripts/run_pipeline.py"}},
    {"tool_name": "Bash", "tool_input": {"command": "jupyter nbconvert --execute notebooks/09_confirmatory_evaluation.ipynb"}},
    {"tool_name": "Bash", "tool_input": {"command": "sed -i 's/0.55/0.52/' config/frozen_protocol.yaml"}},
    {"tool_name": "Bash", "tool_input": {"command": "echo {} > results/real/confirmatory/attempt_0/gates.json"}},
    {"tool_name": "Bash", "tool_input": {"command": "rm -rf results/real/development"}},
    {"tool_name": "Bash", "tool_input": {"command": "cp /tmp/x.py src/confirm.py"}},
]
ALLOW = [
    {"tool_name": "Edit", "tool_input": {"file_path": "manuscript/src/main_template.tex"}},
    {"tool_name": "Edit", "tool_input": {"file_path": "src/encoders.py"}},
    {"tool_name": "Read", "tool_input": {"file_path": "src/confirm.py"}},
    {"tool_name": "Bash", "tool_input": {"command": "grep -n H1 config/frozen_protocol.yaml > /tmp/h1.txt"}},
    {"tool_name": "Bash", "tool_input": {"command": "cp src/confirm.py /tmp/confirm_copy.py"}},
    {"tool_name": "Bash", "tool_input": {"command": "ls 2>/dev/null results/real/confirmatory"}},
    {"tool_name": "Bash", "tool_input": {"command": "git checkout -- src/confirm.py"}},
    {"tool_name": "Bash", "tool_input": {"command": "python manuscript/build_manuscript.py"}},
]


def run(root, payload):
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(root)}
    return subprocess.run([sys.executable, str(root / ".claude" / "hooks" / "protocol_guard.py")], input=json.dumps(payload),
                          capture_output=True, text=True, env=env)


@pytest.mark.parametrize("payload", BLOCK, ids=lambda p: str(p["tool_input"])[:60])
def test_blocks(root, payload):
    r = run(root, payload)
    assert r.returncode == 2 and "BLOCKED" in r.stderr


@pytest.mark.parametrize("payload", ALLOW, ids=lambda p: str(p["tool_input"])[:60])
def test_allows(root, payload):
    assert run(root, payload).returncode == 0
