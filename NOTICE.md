# Attribution

FitRoute modifies the last encoder block of [sentence-transformers/paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc) and uses its original vocabulary. The web export adds mean pooling, normalization, six class centroids and dynamic quantization. The base checkpoint and derived model are distributed under [Apache 2.0](LICENSE).

The files in `docs/runtime/` come from [Microsoft ONNX Runtime Web 1.23.2](https://www.npmjs.com/package/onnxruntime-web/v/1.23.2). They are distributed under the accompanying [MIT license](docs/runtime/LICENSE) and [third-party notices](docs/runtime/ThirdPartyNotices.txt). Source files are available in the [v1.23.2 repository](https://github.com/microsoft/onnxruntime/tree/v1.23.2/js/web).

These projects do not endorse FitRoute.
