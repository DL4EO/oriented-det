# artifacts

Generated files. This directory is not a Python package.

| Path | Purpose |
|------|---------|
| [onnx/](onnx/README.md) | ONNX graph and the copied consumer runtime from [`export/`](../export/README.md) |

`onnx/` keeps its README. The graph, runtime copies, demo output, and predictions are gitignored. `make export-zip` writes `onnx.zip` here; the archive root is `onnx/`.
