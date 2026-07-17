# Face Recognition (SCRFD + ArcFace) on TensorRT

Real-time face detection and recognition pipeline. SCRFD handles detection,
ArcFace produces 512-d embeddings, and identity matching is done with plain
NumPy cosine similarity — no vector DB, no extra services. Inference runs on
TensorRT engines instead of onnxruntime/CPU.

## How it works

- **Detection + recognition**: `insightface`'s `SCRFD` and `ArcFaceONNX` classes
  do all the anchor decoding, NMS, and face alignment. Normally they run on an
  onnxruntime session; here they're handed a `TRTSession` object instead — a
  small wrapper that implements the same `get_inputs()` / `get_outputs()` /
  `run()` interface but executes on a TensorRT engine. Same decode/NMS/alignment
  logic, TensorRT execution.
- **Enrollment**: drop images into a folder named `Name.jpg`, `Name1.jpg`,
  `Rachel.jpg`, etc. Identity is inferred from the filename. Best face per image
  is embedded and stored.
- **Matching**: brute-force cosine similarity (`NumpyFaceDB`) against the
  enrolled embeddings, thresholded to decide known vs. `unknown`.
- **Video**: runs detection every Nth frame (`VIDEO_FRAME_STRIDE`) and reuses
  the last annotation on skipped frames, trading a bit of accuracy for speed.

## Requirements

- NVIDIA GPU + driver, CUDA toolkit
- TensorRT installed and importable as `tensorrt`
- Python packages: `pip install -r requirements.txt`

## Setup

**1. Build the TensorRT engines** (one-time, per GPU/driver/TensorRT version —
engines aren't portable across those):

```bash
python build_engines.py
```

This pulls `det_10g.onnx` and `w600k_r50.onnx` from the `buffalo_l` model pack
(`insightface` downloads it automatically on first use) and writes
`engines/det_10g.engine` and `engines/w600k_r50.engine`.

**2. Set your paths** at the top of `face_recognition_tensorrt.py`:

```python
ENROLL_DIR   = "path/to/enrollment/images"
INPUT_VIDEO  = "path/to/input.mp4"
OUTPUT_VIDEO = "path/to/output.mp4"
DB_SAVE_PATH = "path/to/face_db.pkl"
```

**3. Run:**

```bash
python face_recognition_tensorrt.py
```

First run builds the embedding database from `ENROLL_DIR` and saves it to
`DB_SAVE_PATH`. Later runs load the saved database directly — delete the `.pkl`
to force a rebuild after changing enrollment images.

## Config

All at the top of `face_recognition_tensorrt.py`:

| Constant | Meaning |
|---|---|
| `RECOGNITION_THRESHOLD` | Min cosine similarity to count as a match (default `0.35`) |
| `DET_SIZE` | SCRFD input resolution (default `320x320`) |
| `VIDEO_FRAME_STRIDE` | Run detection every Nth frame (default `6`) |
| `DETECTION_SCALE` | Downscale factor applied before detection (default `0.5`) |
| `SHOW_LIVE_PREVIEW` | Show an OpenCV preview window while processing |
| `AUTO_OPEN_RESULT` | Auto-open the output video when done |

## Notes / limitations

- TensorRT engines are static-shape only — rebuild if you change `DET_SIZE`.
- Engines are tied to the GPU architecture and TensorRT version they were built
  with; rebuild after a driver or card change.
- `NumpyFaceDB` is brute-force — fine at hundreds of identities, not built for
  large-scale retrieval.
