"""Temporary playback stems (playback.py) and the API's opt-in `stems` / `report` switches."""

from __future__ import annotations

import io
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import main  # noqa: E402
import playback  # noqa: E402
import synthetic as SYN  # noqa: E402
from axis2_model import Axis2ModelUnavailable, model_dir  # noqa: E402

HAVE_MODEL = all((model_dir() / f).is_file() for f in ("selected_rf_model.joblib", "natural_offset_model.joblib",
                                                         "selected_dynamic_gate.pt"))


def _untimed(x):
    """Drop wall-clock timing fields (e.g. bass extraction_seconds), which differ between any two runs."""
    if isinstance(x, dict):
        return {k: _untimed(v) for k, v in x.items() if not k.endswith("seconds")}
    if isinstance(x, list):
        return [_untimed(v) for v in x]
    return x


class TempStore(unittest.TestCase):
    def setUp(self):
        self._old = playback.STORE_DIR
        self.dir = Path(tempfile.mkdtemp(prefix="paa-playback-test-"))
        playback.STORE_DIR = self.dir

    def tearDown(self):
        playback.STORE_DIR = self._old
        shutil.rmtree(self.dir, ignore_errors=True)


class TestPlaybackStore(TempStore):
    def stems(self, n=4410):
        t = np.arange(n) / 44100.0
        s = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        return SYN.Stems(vocals=s, other=s, bass=s, percussive=s, sample_rate=44100)

    def test_write_read_delete(self):
        from scipy.io import wavfile
        d = playback.write_stems(self.stems())
        self.assertEqual(d["stems"], ["vocals", "instrumental"])
        self.assertTrue(playback.valid_id(d["stems_id"]))
        sr, v = wavfile.read(playback.stem_path(d["stems_id"], "vocals"))
        self.assertEqual((sr, v.dtype, v.shape), (44100, np.int16, (4410,)))
        _, inst = wavfile.read(playback.stem_path(d["stems_id"], "instrumental"))
        # instrumental = other + bass + drums = 1.5 x full-scale-0.5 tone -> exceeds 1, clipped to [-1, 1]
        self.assertEqual(int(np.abs(inst).max()), 32767)
        self.assertTrue(playback.delete(d["stems_id"]))
        self.assertIsNone(playback.stem_path(d["stems_id"], "vocals"))
        self.assertFalse(playback.delete(d["stems_id"]))

    def test_rejects_bad_ids_and_names(self):
        d = playback.write_stems(self.stems())
        for sid, name in (("../etc", "vocals"), ("short", "vocals"), (d["stems_id"], "other"),
                          (d["stems_id"], "../vocals"), (d["stems_id"] + "/..", "vocals")):
            self.assertIsNone(playback.stem_path(sid, name), (sid, name))
        self.assertFalse(playback.delete("../" + d["stems_id"]))

    def test_ttl_and_capacity_sweep(self):
        a = playback.write_stems(self.stems())
        old = time.time() - playback.TTL_S - 5
        os.utime(self.dir / a["stems_id"], (old, old))
        self.assertIsNone(playback.stem_path(a["stems_id"], "vocals"))       # expired on read
        self.assertFalse((self.dir / a["stems_id"]).exists())
        ids = [playback.write_stems(self.stems())["stems_id"] for _ in range(playback.MAX_STORED + 2)]
        playback.sweep()
        left = sorted(p.name for p in self.dir.iterdir())
        self.assertEqual(len(left), playback.MAX_STORED)
        self.assertTrue(set(left) <= set(ids))

    def test_failed_write_leaves_nothing(self):
        bad = SYN.Stems(vocals=np.zeros(10, np.float32), other=np.zeros(10, np.float32), bass=np.zeros(10, np.float32),
                        percussive=np.zeros(10, np.float32), sample_rate=-1)
        with self.assertRaises(Exception):
            playback.write_stems(bad)
        self.assertEqual(list(self.dir.iterdir()), [])


@unittest.skipUnless(HAVE_MODEL, "frozen Axis 2 model not present")
class TestPlaybackAPI(TempStore):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import api
        cls.api = api
        cls._saved = SYN.patch_backend(main, accompaniment=True, report="REPORT")
        cls.client_cm = TestClient(api.app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)
        SYN.unpatch(cls._saved)

    def post(self, **data):
        return self.client.post("/analyze", files={"file": ("song.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")}, data=data)

    def test_default_keeps_nothing(self):
        r = self.post()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIsNone(r.json()["playback"])
        self.assertEqual(r.json()["report"], "REPORT")
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_stems_round_trip(self):
        r = self.post(stems="true", report="false")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertIsNone(body["report"])                       # report switched off
        pb = body["playback"]
        self.assertEqual(pb["stems"], ["vocals", "instrumental"])
        for name in pb["stems"]:
            g = self.client.get(f"/playback/{pb['stems_id']}/{name}")
            self.assertEqual(g.status_code, 200)
            self.assertEqual(g.headers["content-type"], "audio/wav")
            self.assertEqual(g.content[:4], b"RIFF")
        self.assertEqual(self.client.get(f"/playback/{pb['stems_id']}/other").status_code, 404)
        self.assertEqual(self.client.delete(f"/playback/{pb['stems_id']}").status_code, 204)
        self.assertEqual(self.client.get(f"/playback/{pb['stems_id']}/vocals").status_code, 404)
        self.assertEqual(self.client.delete(f"/playback/{pb['stems_id']}").status_code, 204)   # idempotent

    def test_analysis_unchanged_by_stems(self):
        a, b = self.post(report="false").json(), self.post(stems="true", report="false").json()
        self.client.delete(f"/playback/{b['playback']['stems_id']}")
        for k in ("axis1", "axis2", "notes", "visualizations"):
            self.assertEqual(_untimed(a[k]), _untimed(b[k]), k)

    def test_failure_after_separation_discards_stems(self):
        saved = [(main, "detect_pitch", main.detect_pitch)]
        main.detect_pitch = lambda y, sr: SYN.make_pitch_track(melody=())     # no sung notes -> 422
        try:
            r = self.post(stems="true")
        finally:
            SYN.unpatch(saved)
        self.assertEqual(r.status_code, 422)
        self.assertEqual(list(self.dir.iterdir()), [])
        saved = [(main, "load_model", main.load_model)]

        def missing():
            raise Axis2ModelUnavailable("gone")

        main.load_model = missing
        try:
            self.assertEqual(self.post(stems="true").status_code, 503)
        finally:
            SYN.unpatch(saved)
        self.assertEqual(list(self.dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
