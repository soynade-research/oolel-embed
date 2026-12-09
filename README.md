# Oolel-Embed

Training and evaluation code is available here; the model and public evaluation datasets are linked below.

**Oolel-Embed** is a cross-lingual speech and text embedding model developed for Wolof and French. It enables the direct retrieval of French text documents from Wolof speech queries without relying on intermediate automatic speech recognition and translation pipelines. It utilizes **Matryoshka Representation Learning** to produce embeddings at multiple flexible dimensions, allowing users to balance retrieval performance with computational and storage costs.

This repository provides the training and evaluation pipelines for both text-only and multimodal speech-text representation models. It implements a late-fusion architecture that integrates a **HuBERT** speech encoder with a pre-trained language model, outperforming standard dual-encoder baselines. The trained models support various cross-modal and instruction-following tasks, including: 
- speech-to-document retrieval
- transcription retrieval
- speech intent detection.

# The repo
- [`speech_text/evaluation`](speech_text/evaluation) contains speech-text retrieval evaluation scripts.
- [`speech_text/models`](speech_text/models) contains the speech and embedding model definitions.
- [`speech_text/train`](speech_text/train) contains speech-text training scripts.
- [`speech_text/processing.py`](speech_text/processing.py) contains speech-text data processing code.
- [`text`](text) contains text-only (Qwen3-Embedding) fine-tuning code.
- [`tests`](tests) contains deterministic preprocessing and retrieval metric tests.

# Resources
- [Paper](https://arxiv.org/pdf/2602.19991)

- [Model](https://huggingface.co/soynade-research/Oolel-Embed)

- [Evaluation Datasets](https://huggingface.co/collections/soynade-research/kallaama-retrieval-eval)

## Unit tests

The unit suite covers deterministic preprocessing and retrieval metrics. It does
not assert model outputs or download model weights, datasets, or GPU dependencies.

```bash
python -m pip install numpy pytest pytest-cov
pytest
```
