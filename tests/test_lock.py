"""The pre-registration is intact: locked code unchanged, one evaluation recorded."""
import json, sys

import confirm as cf


def test_code_lock_verifies(root):
    ok, bad, combined, lock = cf.verify_lock(root, root / "config" / "confirmatory_lock.json")
    assert ok, f"locked files changed: {bad}"


def test_gate_hashing_matches_locked_implementation(root):
    """The Stop hook re-implements the lock hash with the standard library; both must agree."""
    sys.path.insert(0, str(root / ".claude" / "hooks"))
    import defensibility_gate as g
    assert g.check_lock() is None


def test_single_unblinding(root, attempt):
    rec = json.load(open(root / "results" / "real" / "confirmatory" / "UNBLINDING_RECORD.json"))
    assert len(rec["attempts"]) == 1
    assert rec["first_unblinding"]["code_lock_sha256"] == json.load(open(root / "config" / "confirmatory_lock.json"))["lock_sha256"]
