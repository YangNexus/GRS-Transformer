# GRS-Transformer

PyTorch implementation of **Geometry-Steered and Reliability-Gated Semantic Transformer for PCB Defect Detection**.

GRS-Transformer uses relative depth to guide where the decoder samples features. A shared text adapter projects six defect prototypes and two reference anchors into the detector's feature space. A reliability gate controls how much the text scores contribute to each query's class prediction.

This repository contains the [final PCB configuration](configs/grs_transformer_pcb.yaml), [model code](grs_transformer/), [26 prompts](prompts/pcb.json) and [dataset split manifests](splits/). Weights, cached features and the training pipeline are excluded.

## PKU-Market-PCB splits

The [Peking University Open Lab on Human Robot Interaction](https://robotics.pkusz.edu.cn/resources/dataset/) provides the official PKU-Market-PCB download and limits use to non-commercial academic research. This repository shares split lists and checksums only. Images and annotations are excluded.

| Version | Train | Validation | Test | Total images |
|---|---:|---:|---:|---:|
| Original images | [555](splits/original/train.csv) | [69](splits/original/val.csv) | [69](splits/original/test.csv) | 693 |
| Augmented views | [3,698](splits/augmented/train.csv) | [462](splits/augmented/val.csv) | [463](splits/augmented/test.csv) | 4,623 |

Both versions use the same 693 source images. Each source and all its views stay in one split. All three splits share the same ten board IDs. The 463 augmented test images represent 69 distinct sources.

Each CSV lists image IDs, filenames, source IDs, source filenames and SHA-256 hashes of the image files. Use `source_id` to match views to the original images. The augmented views are specific to this project. Their manifests identify existing files and do not contain the transformations needed to recreate them.

To verify the six CSV files against [SHA256SUMS.txt](splits/SHA256SUMS.txt), run `sha256sum -c splits/SHA256SUMS.txt` from the repository root.

## Model inputs

Use Python 3.11 with PyTorch, PyYAML and SentencePiece. Run the commands from the repository root.

```bash
python -m pip install torch PyYAML sentencepiece
```

**Text.** Each class has four descriptions. The two shared anchors describe normal and abnormal PCB regions. The [text bank builder](grs_transformer/text_bank.py) normalizes each sentence embedding, averages the four vectors per class, then normalizes each mean. It encodes the anchors separately.

To build the bank, supply a local [TIPSv2 B/14](https://github.com/google-deepmind/tips) TorchScript text encoder and its SentencePiece model. The encoder must accept token IDs and padding masks of shape `[N, 64]` with 1 for padding, and return `[N, 768]` embeddings.

```bash
python -m grs_transformer.text_bank --model-path tips_text.pt --tokenizer-path tokenizer.model --out pcb_bank.pth
```

Map annotation IDs by **class name** when importing a dataset. The detector uses this order.

| ID | Class |
|---:|---|
| 0 | `missing_hole` |
| 1 | `mouse_bite` |
| 2 | `open_circuit` |
| 3 | `short` |
| 4 | `spurious_copper` |
| 5 | `spur` |

**Image and depth.** Estimate relative depth offline from the same RGB image using [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). Apply the same spatial transforms to both inputs. For evaluation, resize both to 640 × 640, scale RGB values to `[0, 1]` and min-max normalize depth per image to `[0, 1]`.

## Forward pass

The example uses placeholder inputs and a randomly initialized detector to show the interface. Meaningful predictions require trained detector weights and aligned image and depth tensors.

```python
import torch
from grs_transformer import GRSTransformer

model = GRSTransformer.from_text_bank("pcb_bank.pth").eval()
rgb = torch.rand(1, 3, 640, 640)
depth = torch.rand(1, 1, 640, 640)
with torch.inference_mode():
    output = model(rgb, depth)

scores = output["pred_logits"].sigmoid()  # [1, 300, 6]
boxes = output["pred_boxes"]              # [1, 300, 4], normalized cx, cy, w, h
```

If you already have the embeddings, use `GRSTransformer(class_features, anchor_features)` with tensors of shape `[6, 768]` and `[2, 768]`. The anchor order is normal, then abnormal.

## License

The code is distributed under [AGPL-3.0-or-later](LICENSE). See [NOTICE](NOTICE) for upstream projects and their licenses.
