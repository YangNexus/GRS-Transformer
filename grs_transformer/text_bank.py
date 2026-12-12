"""Build and load the PCB text bank with a local TIPSv2 B/14 text encoder."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F


DEFAULT_PROMPTS = Path(__file__).resolve().parents[1] / "prompts" / "pcb.json"
CATEGORIES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spurious_copper", "spur"]
ANCHOR_NAMES = ["normal", "abnormal"]
DIM = 768
MAX_LEN = 64


def _check_text(descriptions, anchors):
    if (
        not isinstance(descriptions, list)
        or len(descriptions) != 6
        or any(not isinstance(row, list) or len(row) != 4 for row in descriptions)
    ):
        raise ValueError("Each of the six PCB classes needs four descriptions.")
    if not isinstance(anchors, list) or len(anchors) != 2:
        raise ValueError("Expected two shared anchor prompts.")
    texts = [text for row in descriptions for text in row] + anchors
    if any(not isinstance(s, str) or not s.strip() for s in texts):
        raise ValueError("Every prompt must be a nonempty string.")
    if len({s.strip().lower() for s in texts}) != len(texts):
        raise ValueError("The 24 descriptions and two anchors must be distinct.")


def load_prompts(path=DEFAULT_PROMPTS):
    """Read descriptions in detector class order and anchors in normal/abnormal order."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec["text_encoder"] != "TIPSv2 B/14" or spec["embedding_dim"] != DIM:
        raise ValueError("Expected TIPSv2 B/14 with 768-dimensional embeddings.")
    groups, shared = spec["class_descriptions"], spec["anchors"]
    if spec["class_order"] != CATEGORIES or set(groups) != set(CATEGORIES):
        raise ValueError(f"Expected the PCB class order {CATEGORIES}.")
    if set(shared) != set(ANCHOR_NAMES):
        raise ValueError("Expected only the shared anchors normal and abnormal.")
    descriptions = [groups[name] for name in CATEGORIES]
    anchors = [shared[name] for name in ANCHOR_NAMES]
    _check_text(descriptions, anchors)
    return descriptions, anchors


def _validate(bank):
    if not isinstance(bank, dict) or not bank.get("cache_version"):
        raise ValueError("Expected a versioned text bank.")
    expected = {
        "text_encoder": "TIPSv2",
        "feature_dim": DIM,
        "num_classes": 6,
        "num_anchors": 2,
        "categories": CATEGORIES,
        "anchor_names": ANCHOR_NAMES,
    }
    for key, value in expected.items():
        if bank.get(key) != value:
            raise ValueError(f"Expected {key} to be {value!r}.")
    _check_text(bank.get("class_descriptions"), bank.get("anchor_prompts"))
    for name, shape in (
        ("class_text_feats_all", (6, 4, DIM)),
        ("class_text_feats", (6, DIM)),
        ("anchor_text_feats", (2, DIM)),
    ):
        x = bank.get(name)
        if not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype != torch.float32:
            raise ValueError(f"Expected a float32 tensor of shape {shape} for {name}.")
        norms = x.norm(dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
            raise ValueError(f"Expected finite unit vectors for {name}.")
    pooled = F.normalize(bank["class_text_feats_all"].mean(1), dim=-1)
    if not torch.allclose(pooled, bank["class_text_feats"], atol=1e-6):
        raise ValueError("Class embeddings must match the normalized description means.")
    return bank


def load_bank(path):
    """Load a validated PCB text bank on CPU without loading the text encoder."""
    return _validate(torch.load(path, map_location="cpu", weights_only=True))


def build_bank(model_path, tokenizer_path, prompts=DEFAULT_PROMPTS, device="cpu"):
    """Encode class descriptions and shared anchors in two separate batches."""
    import sentencepiece as spm

    descriptions, anchors = load_prompts(prompts)
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    encoder = torch.jit.load(str(model_path), map_location=device).eval()

    def encode(texts):
        pieces = tokenizer.encode([s.lower() for s in texts], out_type=int)
        ids = torch.zeros((len(texts), MAX_LEN), dtype=torch.int32)
        for row, tokens in enumerate(pieces):
            tokens = tokens[:MAX_LEN]
            ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        with torch.inference_mode():
            features = encoder(ids.to(device), ids.eq(0).int().to(device)).float().cpu()
        if features.shape != (len(texts), DIM):
            raise ValueError(f"Unexpected TIPSv2 output shape {tuple(features.shape)}.")
        return F.normalize(features, dim=-1)

    all_feats = encode([s for row in descriptions for s in row]).reshape(6, 4, DIM)
    pooled = F.normalize(all_feats.mean(1), dim=-1)
    return _validate(
        {
            "cache_version": "text_bank_v1",
            "text_encoder": "TIPSv2",
            "feature_dim": DIM,
            "num_classes": 6,
            "num_anchors": 2,
            "categories": CATEGORIES.copy(),
            "class_descriptions": descriptions,
            "class_text_feats_all": all_feats,
            "class_text_feats": pooled,
            "anchor_names": ANCHOR_NAMES.copy(),
            "anchor_prompts": anchors,
            "anchor_text_feats": encode(anchors),
            "text_feats": pooled,
            "prompts": [row[0] for row in descriptions],
            "prompt_template": Path(prompts).stem,
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="TIPSv2 B/14 TorchScript text encoder")
    parser.add_argument("--tokenizer-path", required=True, help="SentencePiece model")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS, help="PCB prompt JSON")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True, help="Output text bank path")
    args = parser.parse_args()
    bank = build_bank(args.model_path, args.tokenizer_path, args.prompts, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, args.out)
    print(f"Saved PCB text bank to {args.out}")


if __name__ == "__main__":
    main()
