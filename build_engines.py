"""
One-time conversion: buffalo_l ONNX models -> TensorRT engines (static shapes, x86 + dGPU).

Run once per GPU/driver/TensorRT version -- engines are not portable across GPU
architectures or TRT versions.
"""

import glob
import os
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def build_engine(onnx_path: str, engine_path: str, fp16: bool = True, workspace_gb: int = 4):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError(f"Failed to parse {onnx_path}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        raise RuntimeError(f"Engine build failed for {onnx_path}")

    with open(engine_path, "wb") as f:
        f.write(engine_bytes)
    print(f"Saved: {engine_path}")


if __name__ == "__main__":
    from insightface.utils.storage import ensure_available

    model_dir = ensure_available("models", "buffalo_l", root="~/.insightface")
    onnx_files = {os.path.basename(p): p for p in glob.glob(model_dir + "/*.onnx")}

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engines")
    os.makedirs(out_dir, exist_ok=True)

    build_engine(onnx_files["det_10g.onnx"], os.path.join(out_dir, "det_10g.engine"))
    build_engine(onnx_files["w600k_r50.onnx"], os.path.join(out_dir, "w600k_r50.engine"))
