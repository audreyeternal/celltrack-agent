"""SAM2 as a local HTTP service for the run_sam tool. Start it from a PyTorch/SAM2 environment:

  CUDA_VISIBLE_DEVICES=0 python -m harness.agentic.sam serve --port 8771

One request = one prompt on one frame of a crop (image predictor), optionally followed through the frames after and
before it (video predictor on the same crop of those frames). Masks come back filled, largest piece only.

The server runs every request in one worker thread that lives as long as the service (2026-12-12). With a new thread
a request, cuDNN's fused attention (bfloat16) builds its plans again in every thread and never frees them: 0.4 s and
17 MB of host memory a request (a service at 30 GB after 40 minutes of a 44-movie run, 3 to 4 times slower). It also
keeps to HARNESS_SAM_THREADS CPU threads (default 8): torch and OpenCV otherwise take one a core, and eight services
on a 256-core host then spend their time in the kernel.
"""
import argparse, base64, json, os, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, tifffile
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
CONFIG, CKPT = "configs/sam2.1/sam2.1_hiera_l.yaml", ROOT / "models" / "sam2.1_hiera_large.pt"
VIDEO_SIDE = 768          # crops are written this large for the video predictor (JPEG frames)
URL = os.environ.get("HARNESS_SAM_URL", "http://127.0.0.1:8771")   # several services: comma-separated, one picked per request


# ---- client (no torch needed)

def request(images_dir, frame, crop, box=None, pos=(), neg=(), forward=0, backward=0, n_frames=None, timeout=300):
    """crop = (y0, x0, y1, x1); box = (x0, y0, x1, y1) and points (x, y) in image pixels.
    -> {frame: (bool mask of the crop, score or None)}"""
    import random, urllib.request
    url = random.choice([u.strip() for u in URL.split(",") if u.strip()])
    body = json.dumps({"images_dir": str(images_dir), "frame": int(frame), "crop": [int(v) for v in crop],
                       "box": [float(v) for v in box] if box is not None else None,
                       "pos": [[float(a), float(b)] for a, b in pos], "neg": [[float(a), float(b)] for a, b in neg],
                       "forward": int(forward), "backward": int(backward), "n_frames": n_frames}).encode()
    req = urllib.request.Request(url + "/segment", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    if out.get("error"):
        raise RuntimeError(out["error"])
    res = {}
    for f, v in out["masks"].items():
        m = cv2.imdecode(np.frombuffer(base64.b64decode(v["png"]), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        res[int(f)] = (m, v.get("score"))
    return res


# ---- server

_worker, _models, _frames = ThreadPoolExecutor(1), {}, {}      # one thread for all inference (see the top)


def _path(images_dir, f):
    if images_dir not in _frames:
        _frames[images_dir] = {int(p.stem[1:]): str(p) for p in Path(images_dir).glob("t*.tif") if p.stem[1:].isdigit()}
    return _frames[images_dir][f]


def _u8(im):
    if im.dtype == np.uint8:
        return im
    im = im.astype(np.float32)
    lo, hi = np.percentile(im, (0.5, 99.5))
    return (np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def _crop(images_dir, f, crop):
    y0, x0, y1, x1 = crop
    im = tifffile.imread(_path(images_dir, f))
    while im.ndim > 2:
        im = im[0]
    return _u8(im)[y0:y1, x0:x1]


def _clean(m):
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    return m


def _image_model():
    import torch
    if "image" not in _models:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _models["image"] = SAM2ImagePredictor(build_sam2(CONFIG, str(CKPT), device="cuda" if torch.cuda.is_available() else "cpu"))
    return _models["image"]


def _video_model():
    import torch
    if "video" not in _models:
        from sam2.build_sam import build_sam2_video_predictor
        _models["video"] = build_sam2_video_predictor(CONFIG, str(CKPT), device="cuda" if torch.cuda.is_available() else "cpu")
    return _models["video"]


def _run(q):
    import torch
    y0, x0, y1, x1 = q["crop"]
    f = q["frame"]
    pts = [(x - x0, y - y0) for x, y in q["pos"]] + [(x - x0, y - y0) for x, y in q["neg"]]
    lbl = [1] * len(q["pos"]) + [0] * len(q["neg"])
    box = [q["box"][0] - x0, q["box"][1] - y0, q["box"][2] - x0, q["box"][3] - y0] if q.get("box") else None
    if not pts and box is None:
        raise ValueError("no prompt")
    cast = torch.autocast("cuda", dtype=torch.bfloat16) if torch.cuda.is_available() else torch.autocast("cpu", enabled=False)
    out = {}
    if not q.get("forward") and not q.get("backward"):
        pred = _image_model()
        with torch.inference_mode(), cast:
            pred.set_image(np.stack([_crop(q["images_dir"], f, q["crop"])] * 3, -1))
            multi = box is None and len(pts) == 1      # one point alone is ambiguous (part / cell / group): take SAM2's best of three
            masks, scores, _ = pred.predict(point_coords=np.array(pts, np.float32) if pts else None,
                                            point_labels=np.array(lbl, np.int32) if pts else None,
                                            box=np.array(box, np.float32) if box else None, multimask_output=multi)
        k = int(np.argmax(scores))
        out[f] = (_clean(masks[k] > 0), float(scores[k]))
        return out
    _path(q["images_dir"], f)
    n = max(_frames[q["images_dir"]]) + 1
    fr = list(range(max(0, f - int(q.get("backward") or 0)), min(n - 1, f + int(q.get("forward") or 0)) + 1))
    k0 = fr.index(f)
    h, w = y1 - y0, x1 - x0
    s = VIDEO_SIDE / max(h, w)
    size = (round(w * s), round(h * s))
    pred = _video_model()
    with tempfile.TemporaryDirectory() as d:
        for k, g in enumerate(fr):
            im = cv2.resize(_crop(q["images_dir"], g, q["crop"]), size, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(f"{d}/{k:05d}.jpg", np.stack([im] * 3, -1), [cv2.IMWRITE_JPEG_QUALITY, 97])
        with torch.inference_mode(), cast:
            st = pred.init_state(video_path=d)
            pred.add_new_points_or_box(st, frame_idx=k0, obj_id=1,
                                       points=np.array(pts, np.float32) * s if pts else None,
                                       labels=np.array(lbl, np.int32) if pts else None,
                                       box=np.array(box, np.float32) * s if box else None)
            got = {}
            for rev in (False, True):
                span = (len(fr) - 1 - k0) if not rev else k0
                if rev and not span:
                    continue
                for k, _, logits in pred.propagate_in_video(st, start_frame_idx=k0, max_frame_num_to_track=span, reverse=rev):
                    got.setdefault(k, (logits[0, 0] > 0).float().cpu().numpy() > 0)
    for k, m in got.items():
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        out[fr[k]] = (_clean(m), None)
    return out


def serve(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

        def do_POST(self):
            try:
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                res = _worker.submit(_run, q).result()
                body = {"masks": {str(f): {"png": base64.b64encode(cv2.imencode(".png", m.astype(np.uint8) * 255)[1].tobytes()).decode(),
                                           "score": sc} for f, (m, sc) in res.items()}}
            except Exception as ex:
                import traceback; traceback.print_exc()
                body = {"error": f"{type(ex).__name__}: {ex}"}
            data = json.dumps(body).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    import torch
    n = int(os.environ.get("HARNESS_SAM_THREADS", 8))
    torch.set_num_threads(n)
    cv2.setNumThreads(n)
    _worker.submit(_image_model).result()
    print(f"SAM2 service on 127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve"])
    ap.add_argument("--port", type=int, default=8771)
    a = ap.parse_args()
    serve(a.port)
