"""Web app. Run:  python app/app.py   then open http://127.0.0.1:5000"""
from functools import lru_cache
from pathlib import Path

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request

from core import System

HERE = Path(__file__).resolve().parent
PACK = HERE / "cache" / "demo.npz"
if not PACK.exists():
    raise SystemExit("Data pack missing. Run:  python app/precompute.py")

app = Flask(__name__)
system = System(PACK)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify(system.status())


@app.get("/api/probes")
def probes():
    return jsonify(system.probes())


@app.post("/api/identify")
def identify():
    body = request.get_json(force=True)
    try:
        return jsonify(system.identify(body.get("iris"), body.get("finger")))
    except (RuntimeError, ValueError) as e:
        return jsonify({"error": str(e)}), 409


@app.post("/api/steal/<int:x>")
def steal(x):
    return jsonify(system.steal(x))


@app.post("/api/combine/<int:y>")
def combine(y):
    try:
        return jsonify(system.attacker_combine(y))
    except ValueError as e:
        return jsonify({"error": str(e)}), 409


@app.post("/api/refresh")
def refresh():
    return jsonify(system.refresh())


@app.post("/api/server/<int:x>/<state>")
def server(x, state):
    system.set_online(x, state == "on")
    return jsonify(system.status())


@lru_cache(maxsize=512)
def _png(path: str, size: int) -> bytes:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        abort(404)
    h, w = img.shape
    s = size / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@app.get("/img/iris/<int:j>")
def iris_img(j):
    return Response(_png(str(system.iris_image_path(j)), 420), mimetype="image/png")


@app.get("/img/finger/<int:j>")
def finger_img(j):
    return Response(_png(str(system.finger_image_path(j)), 420), mimetype="image/png")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
