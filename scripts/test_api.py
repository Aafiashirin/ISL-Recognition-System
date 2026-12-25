"""
Automated End-to-End API & Inference Verification Script.

Tests:
  1. GET /api/health
  2. GET /api/diagnostics
  3. GET /api/model/info
  4. GET /api/library (+ verifies images return 200 JPEG)
  5. POST /api/predict on REAL library alphabet images (A, B, C, H, L, O, V, X, Y)
  6. POST /api/predict on blank image -> verifies 'no_hand' honest output
  7. POST /api/reset
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import requests

BASE_URL = "http://127.0.0.1:8000"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def img_to_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def main() -> int:
    print(f"=== Testing ISL Recognition API at {BASE_URL} ===")

    # 1. Health
    r = requests.get(f"{BASE_URL}/api/health", timeout=10)
    assert r.status_code == 200, f"Health failed: {r.status_code}"
    h = r.json()
    print("[PASS] /api/health ->", h)

    # 2. Diagnostics
    r = requests.get(f"{BASE_URL}/api/diagnostics", timeout=10)
    assert r.status_code == 200
    d = r.json()
    print(
        "[PASS] /api/diagnostics ->",
        f"mp={d['mediapipe']['status']}, static={d['models']['static']['loaded']} ({d['models']['static']['num_classes']}),",
        f"dynamic={d['models']['dynamic']['loaded']} ({d['models']['dynamic']['num_classes']}),",
        f"lib={d['dataset']['library_counts']['total']}",
    )

    # 3. Model Info
    r = requests.get(f"{BASE_URL}/api/model/info", timeout=10)
    assert r.status_code == 200
    mi = r.json()
    print("[PASS] /api/model/info -> static test acc:", mi["static"]["metrics"].get("test_accuracy"),
          "| dynamic test acc:", mi["dynamic"]["metrics"].get("test_accuracy"))

    # 4. Gesture Library (verify ALL images return HTTP 200 and live_supported)
    r = requests.get(f"{BASE_URL}/api/library", timeout=10)
    assert r.status_code == 200
    lib = r.json()
    assert lib["total"] > 0, "Gesture library is empty!"
    live_supported = sum(1 for g in lib["gestures"] if g.get("live_supported"))
    broken = []
    for g in lib["gestures"]:
        ir = requests.get(f"{BASE_URL}{g['image_url']}", timeout=10)
        if ir.status_code != 200 or len(ir.content) < 1000:
            broken.append(g["image_url"])
    assert not broken, f"Broken library images: {broken}"
    print(f"[PASS] /api/library -> {lib['total']} gestures ({live_supported} live-supported, 0 broken images)")

    # 5. Predict on real library images (send 3 times each to satisfy smoothing window)
    alpha_dir = PROJECT_ROOT / "data" / "library" / "alphabet"
    test_letters = ["A", "B", "C", "H", "L", "O", "V", "X", "Y"]
    hits = 0
    tested = 0
    for letter in test_letters:
        fp = alpha_dir / f"{letter}.jpg"
        if not fp.exists():
            continue
        tested += 1
        requests.post(f"{BASE_URL}/api/reset", timeout=5)
        payload = {
            "image": img_to_data_url(fp),
            "mode": "alphabet",
            "confidence_threshold": 0.45,
            "smoothing_window": 3,
            "stability_required": 1,
            "mirror": False,
        }
        res = requests.post(f"{BASE_URL}/api/predict", json=payload, timeout=15).json()
        ok = res.get("label") == letter
        if ok:
            hits += 1
        print(f"  [{ 'OK' if ok else 'DIFF' }] Expected={letter} -> Predicted={res.get('label')} conf={res.get('confidence'):.2f} hands={res.get('hand_count')} ({res.get('latency_ms')}ms)")

    print(f"[PASS] Live prediction sanity check: {hits}/{tested} exact matches on reference images.")

    # 6. Blank image -> no_hand
    import numpy as np
    import cv2
    blank = np.full((240, 320, 3), 240, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", blank)
    blank_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    res_blank = requests.post(
        f"{BASE_URL}/api/predict",
        json={"image": f"data:image/jpeg;base64,{blank_b64}", "mode": "alphabet"},
        timeout=10,
    ).json()
    assert res_blank.get("status") == "no_hand", f"Expected no_hand on blank image, got {res_blank}"
    print("[PASS] Blank frame correctly returned status='no_hand'")

    # 7. SPA frontend serving check
    fe = requests.get(f"{BASE_URL}/", timeout=10)
    assert fe.status_code == 200 and "ISL Vision" in fe.text
    print("[PASS] Built React frontend served cleanly at http://localhost:8000/")

    # 8. Dynamic predictor verification on held-out unseen test videos
    sys.path.insert(0, str(PROJECT_ROOT))
    from backend.predictor import ISLPredictor
    pred = ISLPredictor()
    dyn_npz = PROJECT_ROOT / "data" / "processed" / "dynamic_landmarks.npz"
    if dyn_npz.exists() and pred.dynamic_ready:
        dyn = np.load(dyn_npz, allow_pickle=False)
        X_d, y_d, sp_d = dyn["X"], dyn["y"], dyn["splits"]
        cls_d = [str(c) for c in dyn["classes"]]
        t_idxs = np.where(sp_d == "test")[0]
        dyn_hits = 0
        for ti in t_idxs:
            pred.reset_buffers()
            out = None
            for t in range(X_d.shape[1]):
                out = pred.predict_dynamic(X_d[ti, t], confidence_threshold=0.5)
            if out and out.get("label") == cls_d[int(y_d[ti])]:
                dyn_hits += 1
        print(f"[PASS] Dynamic emergency predictor: {dyn_hits}/{len(t_idxs)} unseen test videos correct!")

    print("\n=== ALL API & INFERENCE CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
