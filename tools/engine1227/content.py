"""Keep the 1227 Transformers path, with the existing local fairseq path on older bases."""
from pathlib import Path

if (Path("assets/hubert_base") / "config.json").is_file():
    from .infer.hubert import extract_hubert_features, load_hubert_model
else:
    from tools.fast_rtrvc import extract_hubert_features, load_hubert_model
