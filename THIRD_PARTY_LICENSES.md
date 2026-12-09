# Third-party notices

This file is a compliance checklist for the readrs 2.0.0 release. It is not legal advice.
A compliance review is required before a public tag.

## License scope

The MIT license in `LICENSE` covers the readrs code only: the Rust crate, the Python
bindings and the packaging glue in this repository.

Bundled runtimes and downloaded model weights have their own terms. They are not
relicensed under the MIT license by this project. Each component below lists its
confirmed upstream term, the full upstream license text under `licenses/`, and the
upstream source URL used to obtain that text.

The SBOM shipped in each wheel (`*.dist-info/sboms/readrs.cyclonedx.json`) is an
inventory of build dependencies. It is not a substitute for the license texts
listed here.

## Inventory

| Component | Where it ships | License term | Full text | Source URL | Retrieved |
|---|---|---|---|---|---|
| readrs code | extension module, Python package | MIT | `LICENSE` | https://github.com/phruut/readrs/blob/main/LICENSE | 2026-12-10 |
| ONNX Runtime | statically linked into the ORT extension | MIT | `licenses/ONNXRuntime-LICENSE.txt` | https://raw.githubusercontent.com/microsoft/onnxruntime/main/LICENSE | 2026-12-10 |
| OpenVINO | OV wheel native libraries and CPU plugin | Apache-2.0 | `licenses/OpenVINO-LICENSE.txt` | https://raw.githubusercontent.com/openvinotoolkit/openvino/master/LICENSE | 2026-12-10 |
| oneTBB (`tbb12`, `tbbbind_2_5`) | OV wheel native libraries | Apache-2.0 | `licenses/TBB-LICENSE.txt` | https://raw.githubusercontent.com/oneapi-src/oneTBB/master/LICENSE.txt | 2026-12-10 |
| hwloc (`libhwloc` on Linux/macOS) | OV wheel native library | BSD-3-Clause (confirmed) | `licenses/hwloc-LICENSE.txt` | https://raw.githubusercontent.com/open-mpi/hwloc/master/COPYING | 2026-12-10 |
| PaddleOCR pipeline and PP-OCRv6 weights | downloaded `models-v1` assets, not in the wheels | Apache-2.0 (confirmed) | `licenses/PaddleOCR-LICENSE.txt` | https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/LICENSE | 2026-12-10 |

OpenVINO and oneTBB are Apache-2.0 components.

ONNX Runtime is MIT. hwloc is BSD-3-Clause. The PaddleOCR pipeline and the
PP-OCRv6 weights are Apache-2.0.

## Confirmation notes

- **hwloc.** The upstream `COPYING` file declares `SPDX-License-Identifier:
  BSD-3-Clause` and reproduces the BSD-3-Clause terms. That file also notes that
  `hwloc/base64.c` is ISC and an Android demo helper is MIT; neither is part of
  the vendored native library shipped in the OV wheel.
- **PaddleOCR and PP-OCRv6 weights.** The PaddleOCR repository is Apache-2.0. The
  PP-OCRv6 model cards on Hugging Face declare `license:apache-2.0`; examples are
  https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx and
  https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors. The readrs
  weights are converted from those models. Confirm with the maintainers whether a
  separate model notice or a compliance review is required before a public release;
  this checklist does not make that decision.
- **Published model release.** The `models-v1` GitHub release is published and is
  treated as immutable. These notices are added to the repository and to the wheels,
  not to the published release. For any future `models-v2`, upload a `NOTICE` asset
  with the weights and record its SHA-256 in the model manifest.
- **Microsoft Visual C++ runtime (C36).** No MSVC redistributable DLLs are bundled
  today. If one is vendored later, its redistribution terms must be added to this
  inventory before that wheel ships. This is the remaining unconfirmed term.
- **Unconfirmed terms.** All components currently bundled in the wheels or shipped
  as weights are listed above with confirmed terms. Any runtime added by a future
  build change must be added here before release.

## Verification

`scripts/check_wheel_licenses.py` checks the built artifacts:

```text
python scripts/check_wheel_licenses.py dist/*.whl dist/*.tar.gz
```

It fails if a wheel is missing the readrs `LICENSE` or this index, if the OV wheel
is missing the OpenVINO or oneTBB texts, if those two texts are labeled MIT, or if
the sdist is missing any notice.
