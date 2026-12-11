# Run the full Phone v4 desktop pipeline

Use Python 3.11 and the compiler setup described in the [Phone v3 desktop guide](desktop.md). From a checkout at tag `v1.1.0-beta.1`, build the native detector and install the pinned Python dependencies:

```sh
cmake -S reference -B reference/build
cmake --build reference/build --config Release
python -m pip install -r reference/requirements.txt
```

Extract the v3 PyTorch archive into `weights`, producing `weights/phone-v3/model.safetensors`. Extract the v4 PyTorch archive into `weights/phone-v4`, producing `weights/phone-v4/model.safetensors` and `weights/phone-v4/selection.json`. Check the downloads against the SHA-256 files attached to the respective releases. [Phone v3 weights](https://github.com/Candorada/speaker-attribution/releases/download/v1.0.0/phone-v3-pytorch.zip) · [Phone v4 weights](https://github.com/Candorada/speaker-attribution/releases/download/v1.1.0-beta.1/phone-v4-pytorch.zip)

```sh
python -m reference.phone_v4.scan examples/sample.txt --book harbor-watch --chapter 1 --resources weights/phone-v4 --output chapter.json
```

For a continuous reading, pass the previous chapter’s full result via `--previous chapter.json`, use the same book identifier and increment the chapter number. An isolated chapter starts with empty state. Use `--device cuda` with a CUDA-enabled PyTorch build. Use `--library` to point to a native library in a different build directory.

To use the weight-only INT8 ONNX ranker, extract `phone-v4-onnx.zip` into a separate directory and install ONNX Runtime. Pass that directory to `--resources` with `--backend onnx`. The v3 stage still uses PyTorch. The quantized ranker reproduced 184/185 PyTorch candidate selections on the validation rows. [ONNX ranker download](https://github.com/Candorada/speaker-attribution/releases/download/v1.1.0-beta.1/phone-v4-onnx.zip)
