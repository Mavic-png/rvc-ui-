"""可跨模型复用的主控台参数。保留滑块原始整数，不携带文件路径或路由。"""

VOICE_PRESET_KEYS = (
    "pitch", "formant", "naturalness", "index_rate", "rms_mix_rate",
    "protect", "deess", "eq_high", "voice_sim",
)


def preset_name(text, existing, previous=None):
    name = text.strip() if isinstance(text, str) else ""
    if not name or not name.isprintable() or len(name) > 64:
        raise ValueError("请输入 1 到 64 个可显示的字符。")
    if any(n != previous and n.casefold() == name.casefold() for n in existing):
        raise ValueError("已有同名预设。请换个名称，或在「管理」中更新已有预设。")
    return name


def read_named_presets(raw, bounds):
    """只恢复可识别、在滑块范围内的参数。旧预设没有的项沿用当前值。"""
    result = {}
    if not isinstance(raw, dict):
        return result
    for key, values in raw.items():
        if not isinstance(values, dict):
            continue
        try:
            name = preset_name(key, result)
        except ValueError:
            continue
        clean = {}
        for field in VOICE_PRESET_KEYS:
            value = values.get(field)
            if field in bounds and type(value) is int:
                low, high = bounds[field]
                if low <= value <= high:
                    clean[field] = value
        if type(values.get("clarity")) is bool:
            clean["clarity"] = values["clarity"]
        if clean:
            result[name] = clean
    return result
