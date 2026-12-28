"""Read only the bundled tensor data. No deserialization of executable objects."""
from pathlib import Path
import base64
import hashlib
import json

import numpy as np
import torch


def load_pitch_weights():
    path = Path(__file__).with_name("pitch_weights.json")
    if not path.is_file():
        raise FileNotFoundError("未找到 AstraF0 数据，请重新解压完整的 Studio 3.2.6 安装包。")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "35f582873236480c8aca3448df89aa0b5c93ada58f9f35163482047f5d453d2a":
        raise ValueError("AstraF0 数据校验失败，请重新解压完整的 Studio 3.2.6 安装包。")
    payload = json.loads(data)
    state = {}
    for key, item in payload["tensors"].items():
        raw = base64.b64decode(item["data"], validate=True)
        array = np.frombuffer(raw, dtype=item["dtype"]).reshape(item["shape"])
        state[key] = torch.from_numpy(array.copy())
    return state
