import os
import cv2
import pickle
import warnings
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401  (creates the CUDA context)
#import insightface
#app = insightface.app.FaceAnalysis(name='buffalo_l')
#app.prepare(ctx_id=0)
#3aysh?

warnings.filterwarnings("ignore", category=FutureWarning, module="insightface.*")
from dataclasses import dataclass
from typing import List, Optional, Tuple

ENROLL_DIR = "C:\\Users\\MSI\\Downloads\\friends_dataset\\friends_dataset"
INPUT_VIDEO ="C:\\Users\\MSI\\Downloads\\WhatsApp Video 2026-07-13 at 10.10.46 PM.mp4"
OUTPUT_VIDEO = "C:\\Users\\MSI\\Downloads\\friends_video.mp4"
DB_SAVE_PATH ="C:\\Users\\MSI\\Downloads\\face_db.pkl"


ENGINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engines")
DET_ENGINE = os.path.join(ENGINE_DIR, "det_10g.engine")
REC_ENGINE = os.path.join(ENGINE_DIR, "w600k_r50.engine")

RECOGNITION_THRESHOLD = 0.35

DET_SIZE = (320, 320)

VIDEO_FRAME_STRIDE = 6

DETECTION_SCALE = 0.5

SHOW_LIVE_PREVIEW = False
AUTO_OPEN_RESULT = True


# TENSORRT SESSION WRAPPER
# Mimics onnxruntime.InferenceSession so insightface's SCRFD/ArcFaceONNX classes
# (which accept a pre-built `session` and skip their own onnxruntime init) run
# their anchor-decode/NMS/alignment logic unmodified on top of TensorRT.
# Assumes static input/output shapes -- true for det_10g/w600k_r50 at fixed res.

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class _IOMeta:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class TRTSession:
    def __init__(self, engine_path: str):
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self._input_names = []
        self._output_names = []
        self._shapes = {}
        self._dtypes = {}
        self._host = {}
        self._device = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.context.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise RuntimeError(
                    f"Tensor '{name}' has a dynamic dim {shape}; this wrapper only "
                    f"supports static-shape engines. Build with a fixed input size."
                )
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))

            size = int(np.prod(shape))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self._shapes[name] = shape
            self._dtypes[name] = dtype
            self._host[name] = host_mem
            self._device[name] = device_mem
            self.context.set_tensor_address(name, int(device_mem))

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._input_names.append(name)
            else:
                self._output_names.append(name)

    def get_inputs(self):
        return [_IOMeta(n, list(self._shapes[n])) for n in self._input_names]

    def get_outputs(self):
        return [_IOMeta(n, list(self._shapes[n])) for n in self._output_names]

    def run(self, output_names, input_feed):
        for name, arr in input_feed.items():
            arr = np.ascontiguousarray(arr, dtype=self._dtypes[name])
            if arr.size != self._host[name].size:
                raise ValueError(
                    f"Input '{name}' size mismatch: got {arr.shape}, "
                    f"engine expects {self._shapes[name]}"
                )
            np.copyto(self._host[name], arr.ravel())
            cuda.memcpy_htod_async(self._device[name], self._host[name], self.stream)

        self.context.execute_async_v3(stream_handle=self.stream.handle)

        for name in self._output_names:
            cuda.memcpy_dtoh_async(self._host[name], self._device[name], self.stream)
        self.stream.synchronize()

        results = {n: self._host[n].reshape(self._shapes[n]).copy() for n in self._output_names}
        names = output_names if output_names else self._output_names
        return [results[n] for n in names]


# DATA STRUCTURES
@dataclass
class Face:
    bbox: np.ndarray                        # [x1, y1, x2, y2]
    score: float                            # detector confidence
    landmarks: Optional[np.ndarray] = None  # 5x2 keypoints (eyes, nose, mouth corners)
    embedding: Optional[np.ndarray] = None  # 512-d ArcFace embedding, L2-normalized


class SCRFDDetector:
    dim = 512

    def __init__(self, det_size=DET_SIZE, det_engine=DET_ENGINE, rec_engine=REC_ENGINE):
        from insightface.model_zoo.scrfd import SCRFD
        from insightface.model_zoo.arcface_onnx import ArcFaceONNX

        if not os.path.exists(det_engine) or not os.path.exists(rec_engine):
            raise FileNotFoundError(
                f"TensorRT engines not found ({det_engine}, {rec_engine}). "
                f"Run build_engines.py first."
            )

        det_session = TRTSession(det_engine)
        rec_session = TRTSession(rec_engine)

        # model_file is only used by insightface for bookkeeping here -- the
        # session we pass in is used for actual inference, so no onnx/onnxruntime
        # is ever loaded.
        model_dir = os.path.join(os.path.expanduser("~"), ".insightface", "models", "buffalo_l")
        self.det_model = SCRFD(
            model_file=os.path.join(model_dir, "det_10g.onnx"),
            session=det_session,
        )
        self.rec_model = ArcFaceONNX(
            model_file=os.path.join(model_dir, "w600k_r50.onnx"),
            session=rec_session,
        )    
        
        self.det_model.prepare(ctx_id=0, input_size=det_size, det_thresh=0.5)
        self.rec_model.prepare(ctx_id=0)

    def detect(self, image_bgr: np.ndarray) -> List[Face]:
        from insightface.utils import face_align

        bboxes, kpss = self.det_model.detect(image_bgr, max_num=0, metric="default")
        out = []
        for i in range(bboxes.shape[0]):
            box = bboxes[i, :4]
            score = float(bboxes[i, 4])
            kps = kpss[i] if kpss is not None else None

            embedding = None
            if kps is not None:
                aligned = face_align.norm_crop(image_bgr, landmark=kps, image_size=112)
                emb = np.asarray(self.rec_model.get_feat(aligned)).flatten()
                norm = np.linalg.norm(emb)
                if norm > 0 and np.all(np.isfinite(emb)):
                    embedding = emb / norm

            out.append(
                Face(
                    bbox=np.array(box, dtype=float),
                    score=score,
                    landmarks=np.array(kps, dtype=float) if kps is not None else None,
                    embedding=embedding,
                )
            )
        return out


# DATABASE: naive brute-force cosine similarity (numpy)


class NumpyFaceDB:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.matrix = np.zeros((0, dim), dtype=np.float32)
        self.labels: List[str] = []

    def add(self, embedding: np.ndarray, label: str):
        if not np.all(np.isfinite(embedding)):
            print(f"  [WARN] rejected non-finite embedding for '{label}', not added to database")
            return
        self.matrix = np.vstack([self.matrix, embedding.reshape(1, -1)])
        self.labels.append(label)

    def search(self, query: np.ndarray, k: int = 1) -> List[Tuple[str, float]]:
        if self.matrix.shape[0] == 0 or not np.all(np.isfinite(query)):
            return []
        sims = self.matrix @ query  # vectors are L2-normalized -> dot product = cosine similarity
        top_idx = np.argsort(-sims)[:k]
        return [(self.labels[i], float(sims[i])) for i in top_idx]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"matrix": self.matrix, "labels": self.labels}, f)

    @classmethod
    def load(cls, path: str, dim: int = 512) -> "NumpyFaceDB":
        db = cls(dim=dim)
        with open(path, "rb") as f:
            data = pickle.load(f)
        db.matrix = data["matrix"]
        db.labels = data["labels"]
        return db


# ENROLLMENT: auto-discover images by filename, build the database

IMAGE_EXTS = (".jpg")


def discover_enrollment_images(enroll_dir: str) -> dict:
    import re

    if not os.path.isdir(enroll_dir):
        raise FileNotFoundError(
            f"Enrollment directory not found: {enroll_dir}\n"
            f"Create it and drop in images named like Ross.jpg, Ross1.jpg, Rachel.jpg, ..."
        )

    groups: dict = {}
    for fname in sorted(os.listdir(enroll_dir)):
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in IMAGE_EXTS:
            continue

        match = re.match(r"[A-Za-z]+", stem)
        if not match:
            print(f"  [WARN] couldn't infer identity from filename, skipping: {fname}")
            continue

        identity = match.group(0).capitalize()
        groups.setdefault(identity, []).append(os.path.join(enroll_dir, fname))

    if not groups:
        raise ValueError(f"No usable images found in {enroll_dir}")

    return groups


def build_database(enrollment_images: dict, detector: SCRFDDetector) -> NumpyFaceDB:
    db = NumpyFaceDB(dim=detector.dim)

    for identity, paths in enrollment_images.items():
        added = 0
        for path in paths:
            if not os.path.exists(path):
                print(f"  [WARN] file not found, skipping: {path}")
                continue

            img = cv2.imread(path)
            if img is None:
                print(f"  [WARN] could not read image: {path}")
                continue

            faces = detector.detect(img)
            if not faces:
                print(f"  [WARN] no face detected in {path}, skipping")
                continue

            face = max(faces, key=lambda f: f.score)  # best face if multiple detected
            if face.embedding is None:
                print(f"  [WARN] no embedding produced for {path}, skipping")
                continue

            db.add(face.embedding, identity)
            added += 1

        print(f"Enrolled '{identity}': {added}/{len(paths)} images used")

    print(f"\nDatabase built: {len(db.labels)} total embeddings across {len(enrollment_images)} identities")
    return db


# RECOGNITION: run detector -> embedder -> DB search on a frame, draw results

def recognize_frame(
    frame_bgr: np.ndarray,
    detector: SCRFDDetector,
    db: NumpyFaceDB,
    threshold: float = RECOGNITION_THRESHOLD,
    detection_scale: float = DETECTION_SCALE,
) -> np.ndarray:
    """Runs full pipeline on one frame and returns an annotated copy."""
    annotated = frame_bgr.copy()

    if detection_scale != 1.0:
        small = cv2.resize(frame_bgr, None, fx=detection_scale, fy=detection_scale)
        faces = detector.detect(small)
        inv_scale = 1.0 / detection_scale
    else:
        faces = detector.detect(frame_bgr)
        inv_scale = 1.0

    for face in faces:
        if face.embedding is None:
            continue
        matches = db.search(face.embedding, k=1)

        if matches and matches[0][1] >= threshold:
            label, score = matches[0]
        else:
            label, score = "unknown", matches[0][1] if matches else 0.0

        x1, y1, x2, y2 = (face.bbox * inv_scale).astype(int)
        color = (0, 200, 0) if label != "unknown" else (0, 0, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} ({score:.2f})"
        cv2.putText(
            annotated, text, (x1, max(0, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )

    return annotated


def recognize_video(
    video_path: str,
    output_path: str,
    detector: SCRFDDetector,
    db: NumpyFaceDB,
    threshold: float = RECOGNITION_THRESHOLD,
    frame_stride: int = VIDEO_FRAME_STRIDE,
    show_preview: bool = SHOW_LIVE_PREVIEW,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    delay_ms = 1

    frame_idx = 0
    last_annotated = None
    stopped_early = False

    if show_preview:
        window_name = "Face Recognition (press 'q' to quit)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_stride == 0:
                last_annotated = recognize_frame(frame, detector, db, threshold)
                writer.write(last_annotated)
            else:
                writer.write(last_annotated if last_annotated is not None else frame)

            if show_preview:
                cv2.imshow(window_name, last_annotated if last_annotated is not None else frame)
                key = cv2.waitKey(delay_ms) & 0xFF
                if key == ord("q"):
                    print("\n[INFO] Preview stopped by user ('q' pressed).")
                    stopped_early = True
                    break

            frame_idx += 1
            if total_frames and frame_idx % 100 == 0:
                print(f"  Processed {frame_idx}/{total_frames} frames...")
    finally:
        cap.release()
        writer.release()
        if show_preview:
            cv2.destroyAllWindows()

    status = "(stopped early)" if stopped_early else ""
    print(f"\nSaved annotated video: {output_path} ({frame_idx} frames processed) {status}")
    return output_path


# MAIN

def main():
    import time
    import subprocess
    import platform

    print("Loading SCRFD detector + ArcFace recognition (TensorRT engines)...")
    detector = SCRFDDetector(det_size=DET_SIZE)
    print(f"Detection engine: {DET_ENGINE}")
    print(f"Recognition engine: {REC_ENGINE}")

    if os.path.isdir(DB_SAVE_PATH):
        raise IsADirectoryError(
            f"DB_SAVE_PATH points at a folder, not a file: {DB_SAVE_PATH}\n"
            f"Delete or rename that folder (e.g. `rm -rf \"{DB_SAVE_PATH}\"`), then rerun."
        )

    if os.path.exists(DB_SAVE_PATH):
        print(f"Loading existing database from {DB_SAVE_PATH}")
        db = NumpyFaceDB.load(DB_SAVE_PATH, dim=detector.dim)
    else:
        print(f"Scanning {ENROLL_DIR} for enrollment images...")
        enrollment_images = discover_enrollment_images(ENROLL_DIR)
        print(f"Found identities: {', '.join(sorted(enrollment_images.keys()))}")
        db = build_database(enrollment_images, detector)
        db.save(DB_SAVE_PATH)
        print(f"Database saved to {DB_SAVE_PATH}")

    if not os.path.exists(INPUT_VIDEO):
        print(f"\n[ERROR] Input video not found: {INPUT_VIDEO}")
        return

    print(f"\nProcessing video (no live window -- this runs faster): {INPUT_VIDEO}")
    start = time.perf_counter()
    recognize_video(
        INPUT_VIDEO, OUTPUT_VIDEO, detector, db,
        RECOGNITION_THRESHOLD, VIDEO_FRAME_STRIDE, SHOW_LIVE_PREVIEW,
    )
    elapsed = time.perf_counter() - start
    print(f"Total processing time: {elapsed:.1f}s")

    if AUTO_OPEN_RESULT and os.path.exists(OUTPUT_VIDEO):
        print(f"Opening result: {OUTPUT_VIDEO}")
        if platform.system() == "Darwin":
            subprocess.run(["open", OUTPUT_VIDEO])
        elif platform.system() == "Windows":
            os.startfile(OUTPUT_VIDEO)  # noqa
        else:
            subprocess.run(["xdg-open", OUTPUT_VIDEO])


if __name__ == "__main__":
    main()