# Face Detection & Recognition — Library & Architecture Comparison

This document benchmarks candidate libraries/models for each stage of the face
recognition pipeline, and justifies the final stack chosen before porting to
TensorRT for deployment.

> **Why this doc exists:** "face recognition" is not one model — it's four
> independently swappable stages. Benchmarking them separately (rather than
> only end-to-end) makes it possible to tell *which* stage is actually the
> accuracy or latency bottleneck before optimizing anything.

---

## 1. Pipeline overview

```
Input (video/image)
      │
      ▼
 [1] Detector          →  face bounding boxes + landmarks
      │
      ▼
 [2] Alignment          →  normalized face crop (112x112)
      │
      ▼
 [3] Embedder           →  embedding vector (128-d / 512-d)
      │
      ▼
 [4] Vector DB / Search →  similarity search or classification
      │
      ▼
 Output: identity + confidence + bbox
```

Each stage below is evaluated independently.

---

## 2. Face detectors

| Detector | Speed | Accuracy | Landmarks | Notes |
|---|---|---|---|---|
| RetinaFace | Medium | Very high (esp. small/angled faces) | 5-point | Accuracy ceiling / baseline reference |
| YOLOv8-face | Fast | High | Optional (needs extra head) | Good fit for edge/Jetson deployment |
| MTCNN | Slow (3-stage cascade) | Good | 5-point | Legacy baseline only |
| SCRFD | Very fast | High | 5-point | InsightFace's own detector, designed to pair with ArcFace; strong on Jetson-class hardware |
| MediaPipe Face Detection | Very fast | Medium | 6-point | Lightweight baseline, weak on occlusion/angle |

**Shortlist for edge deployment:** SCRFD or YOLOv8-face as the real candidate,
RetinaFace kept only as the accuracy ceiling to measure against.

---

## 3. Embedding models

| Model | Embedding dim | Loss function | Notes |
|---|---|---|---|
| ArcFace (ResNet100/50) | 512 | Additive angular margin | Current de-facto standard, best accuracy |
| FaceNet | 128 | Triplet loss | Older, still a solid baseline |
| CosFace / SphereFace | 512 | Margin variants | Same family as ArcFace |
| MobileFaceNet | 128/256 | ArcFace loss, mobile backbone | Best fit for edge/real-time inference |

`insightface`'s model zoo provides SCRFD, ArcFace, and MobileFaceNet under one
framework, so the same eval harness can swap `model_name` and re-run.

---

## 4. Vector database / embedding store

| Option | Type | Best for |
|---|---|---|
| FAISS | Local library | Fast, no server, ideal for <1M faces, easy to benchmark locally |
| Milvus | Vector DB server | Production scale, filtering + metadata |
| Chroma | Local/embedded | Simple prototyping, Python-native |
| Naive NumPy cosine-sim | In-memory loop | Ground-truth baseline to prove the above are worth using |

For a prototype/competition scope: **FAISS flat index** (or IVF/HNSW if the
enrollment set grows), benchmarked against the naive NumPy loop to produce a
concrete speedup number.

---

## 5. Data requirements

- **Enrollment set** — 3–10 images per identity, varied angle/lighting, used to build the embedding database.
- **Test/query set** — static images or sampled video frames (every Nth frame or on scene-change), run through the same per-frame pipeline.
- **Ground truth labels** — identity label for every enrollment and test sample, for accuracy metrics.
- **(Optional) bbox ground truth** — needed only if detector accuracy (mAP) is benchmarked separately from end-to-end recognition accuracy.

---

## 6. Metrics to report per stage

| Stage | Metrics |
|---|---|
| Detector | mAP@0.5, recall on small/angled faces, FPS |
| Embedder | Verification accuracy (LFW-style pairs), 1:N rank-1 accuracy, embedding time/face |
| Vector DB | Query latency @ N enrolled identities, recall@1/@5, memory footprint |
| End-to-end | FPS, end-to-end identification accuracy, false accept/reject rate |

---

## 7. Why TensorRT next

Once the detector + embedder + DB combo is fixed from the benchmarks above,
TensorRT conversion targets the two GPU-bound stages (detector, embedder) to
cut per-frame latency for real-time/edge use. The vector DB stage stays as-is
since it's typically CPU-bound and already fast at this scale (FAISS).

**Suggested benchmark table to fill in before/after TensorRT:**

| Stage | Framework (baseline) | FPS (baseline) | TensorRT FPS | Accuracy delta |
|---|---|---|---|---|
| Detector (SCRFD/YOLOv8-face) | ONNX/PyTorch | | | |
| Embedder (ArcFace/MobileFaceNet) | ONNX/PyTorch | | | |
| End-to-end | — | | | |


