"""
Legacy-mode output under harmonic_profile="v1_historical" must be byte-identical to the
committed (HEAD) backend; the v2 default's differences from HEAD are reported, not hidden.

Exports HEAD's backend/*.py to a temporary directory, then runs run_backend
(legacy, report stubbed) and the report prompt under both the HEAD code and the
working-tree code, in separate subprocesses, on the same synthetic stems
(backend/tests/synthetic.py: only Demucs and CREPE are replaced). Compares the
serialized outputs byte for byte. Also checks the API response in legacy mode.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TESTS = REPO / "backend" / "tests"

PROBE = r"""
import json, sys, inspect
sys.path[:0] = [sys.argv[1], sys.argv[2]]
profile = sys.argv[3]
import main, synthetic as SYN
kw = {"harmonic_profile": profile} if "harmonic_profile" in inspect.signature(main.run_backend).parameters else {}
out = {}
for acc in (True, False):
    saved = SYN.patch_backend(main, accompaniment=acc)
    g, m, r = main.run_backend("synthetic.wav", with_report=True, **kw)
    out[f"acc={acc}"] = {"graph_points": main._to_jsonable(g), "metrics": main._to_jsonable(m), "report": r,
                         "prompt": main.build_gemini_prompt(m)}
    SYN.unpatch(saved)
try:
    import io
    from fastapi.testclient import TestClient
    import api
    saved = SYN.patch_backend(main, accompaniment=True)
    c = TestClient(api.app)
    resp = c.post("/analyze", files={"file": ("song.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")})
    out["api"] = {"status": resp.status_code, "body": resp.text}
    SYN.unpatch(saved)
except Exception as e:
    out["api"] = {"error": repr(e)}
sys.stdout.write(json.dumps(out, sort_keys=True))
"""


def run(backend_dir: Path, profile: str = "v1_historical") -> str:
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", PROBE, str(backend_dir), str(TESTS), profile],
                       capture_output=True, text=True, cwd=str(REPO))
    if r.returncode != 0:
        raise SystemExit(r.stderr[-3000:])
    return r.stdout


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        head = Path(td) / "backend"
        head.mkdir()
        files = subprocess.run(["git", "ls-tree", "--name-only", "HEAD", "backend/"], capture_output=True, text=True,
                               cwd=str(REPO), check=True).stdout.split()
        for f in files:
            if f.endswith(".py"):
                blob = subprocess.run(["git", "show", f"HEAD:{f}"], capture_output=True, cwd=str(REPO), check=True).stdout
                (head / Path(f).name).write_bytes(blob)
        a = run(head)
        b = run(REPO / "backend", "v1_historical")
        c = run(REPO / "backend", "v2")
    A, B, Cv = json.loads(a), json.loads(b), json.loads(c)
    # run_backend outputs (metrics, graph, report, prompt) under v1_historical: byte-identical to HEAD.
    # The API has no profile switch and always runs the v2 default, so it is compared by legacy values below.
    same = json.dumps({k: A[k] for k in ("acc=True", "acc=False")}, sort_keys=True) == json.dumps({k: B[k] for k in ("acc=True", "acc=False")}, sort_keys=True)
    diffs = {}
    for case in ("acc=True", "acc=False"):
        ma, mc = A[case]["metrics"], Cv[case]["metrics"]
        diffs[case] = {"added_keys": sorted(set(mc) - set(ma)), "removed_keys": sorted(set(ma) - set(mc)),
                       "changed_values": {k: [ma[k], mc[k]] for k in ma if k in mc and ma[k] != mc[k]},
                       "graph_identical": A[case]["graph_points"] == Cv[case]["graph_points"]}
    api_a, api_c = json.loads(A["api"]["body"]), json.loads(Cv["api"]["body"])
    diffs["api"] = {"status": [A["api"]["status"], Cv["api"]["status"]], "added_metric_keys": sorted(set(api_c["metrics"]) - set(api_a["metrics"])),
                    "legacy_metric_values_identical": {k: api_a["metrics"][k] for k in api_a["metrics"]} == {k: api_c["metrics"][k] for k in api_a["metrics"]}}
    res = {"head_sha256": hashlib.sha256(a.encode()).hexdigest(), "working_tree_v1_historical_sha256": hashlib.sha256(b.encode()).hexdigest(),
           "run_backend_byte_identical_v1_historical": same, "bytes": len(a), "cases": sorted(A), "v2_default_vs_head": diffs}
    print(json.dumps(res, indent=1))
    return 0 if same and diffs["api"]["legacy_metric_values_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
