# Licences and credits

EdgeVLN is released under **CC BY-NC-SA 4.0** (see [LICENSE](LICENSE)): you may use, share and adapt it for
non-commercial purposes, with credit, under the same licence. EdgeVLN contains and modifies StreamVLN code,
whose licence requires this.

| Project | Used for | Licence |
|---|---|---|
| [StreamVLN](https://github.com/InternRobotics/StreamVLN) | base navigation model, training and evaluation code (`streamvln/`, `config/`, `scripts/`, `realworld/`) | CC BY-NC-SA 4.0 |
| [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) | multimodal model code (`llava/`) | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| [TRL](https://github.com/huggingface/trl) | training utilities used by `llava/` (`trl/`) | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | robot runtime; `quantization/iq4nl.py` ports its IQ4_NL quantizer | MIT |

Files with their own licence header keep that licence. Model weights and datasets (Matterport3D, R2R, the
StreamVLN trajectory data) have their own terms and are not part of this repository.
