from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from detector_mainline_common import assert_project_venv


def main() -> int:
    assert_project_venv()

    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--providers", default="CPUExecutionProvider")
    ap.add_argument("--preload-dlls", action="store_true")
    args = ap.parse_args()

    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "python": sys.version,
        "platform": platform.platform(),
        "onnx_path": str(Path(args.onnx).resolve()),
        "smoke_only": True,
        "purpose": "Checks that ONNX and ONNX Runtime can load the export. This is not an accuracy or latency benchmark.",
    }

    import onnx

    model = onnx.load(args.onnx)
    onnx.checker.check_model(model)
    report["onnx"] = {
        "version": onnx.__version__,
        "ir_version": int(model.ir_version),
        "opset_imports": [
            {"domain": item.domain or "ai.onnx", "version": int(item.version)}
            for item in model.opset_import
        ],
        "check_model": "ok",
    }

    try:
        import onnxruntime as ort

        report["onnxruntime"] = {
            "version": ort.__version__,
            "available_providers": ort.get_available_providers(),
        }

        if args.preload_dlls and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
            report["onnxruntime"]["preload_dlls"] = "called"

        requested = [p.strip() for p in args.providers.split(",") if p.strip()]
        sess = ort.InferenceSession(args.onnx, providers=requested)
        report["onnxruntime"]["session_providers"] = sess.get_providers()
        report["onnxruntime"]["inputs"] = [
            {"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()
        ]
        report["onnxruntime"]["outputs"] = [
            {"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()
        ]
    except Exception as e:
        report["onnxruntime"] = {
            "status": "unavailable_or_failed",
            "error": repr(e),
        }

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
