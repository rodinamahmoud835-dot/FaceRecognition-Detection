import os
import cv2
import pickle
import warnings
import numpy as np

import onnxruntime as _ort
_ort.set_default_logger_severity(3)
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface.*")
from dataclasses import dataclass
from typing import List, Optional, Tuple

ENROLL_DIR = "C:\\Users\\MSI\\Downloads\\friends_dataset\\friends_dataset"
INPUT_VIDEO = "C:\\Users\\MSI\\Downloads\\WhatsApp Video 2026-07-13 at 10.10.46 PM.mp4"
OUTPUT_VIDEO = "C:\\Users\\MSI\\Downloads\\friends_video.mp4"
DB_SAVE_PATH = "C:\\Users\\MSI\\Downloads\\face_db.pkl"

RECOGNITION_THRESHOLD = 0.35
USE_GPU = True

DET_SIZE = (320, 320)

VIDEO_FRAME_STRIDE = 6

DETECTION_SCALE = 0.5

SHOW_LIVE_PREVIEW = False
AUTO_OPEN_RESULT = True


# DATA STRUCTURES
@dataclass
class Face:
    bbox: np.ndarray                        # [x1, y1, x2, y2]
    score: float                            # detector confidence
    landmarks: Optional[np.ndarray] = None  # 5x2 keypoints (eyes, nose, mouth corners)
    embedding: Optional[np.ndarray] = None  # 512-d ArcFace embedding, L2-normalized


class SCRFDDetector:
    dim = 512

    def __init__(self, det_size=DET_SIZE, use_gpu: bool = USE_GPU):
        import glob
        from insightface.model_zoo import model_zoo
        from insightface.utils.storage import ensure_available

        det_providers = ["CPUExecutionProvider"]
        rec_providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]

        model_dir = ensure_available("models", "buffalo_l", root="~/.insightface")
        onnx_files = sorted(glob.glob(model_dir + "/*.onnx"))

        self.det_model = None
        self.rec_model = None
        for onnx_file in onnx_files:
            if "det_10g" in onnx_file:
                self.det_model = model_zoo.get_model(onnx_file, providers=det_providers)
            elif "w600k_r50" in onnx_file:
                self.rec_model = model_zoo.get_model(onnx_file, providers=rec_providers)


        if self.det_model is None or self.rec_model is None:
            raise RuntimeError(f"Could not find det_10g.onnx and w600k_r50.onnx in {model_dir}")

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

    print("Loading SCRFD detector + ArcFace recognition (bundled in insightface's buffalo_l pack)...")
    detector = SCRFDDetector(det_size=DET_SIZE, use_gpu=USE_GPU)
    print(f"Detection running on: {detector.det_model.session.get_providers()}")
    print(f"Recognition running on: {detector.rec_model.session.get_providers()}")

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