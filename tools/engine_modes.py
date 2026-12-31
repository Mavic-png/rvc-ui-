"""Stable serialized identifiers. Switching never rewrites another engine's pitch preference."""
STUDIO = "studio"
FUSION = "fusion"
NATIVE = "rvc1227"
CHOICES = ((STUDIO, "Studio 原版"), (FUSION, "融合版"), (NATIVE, "RVC 1227"))
NAMES = dict(CHOICES)
STUDIO_PITCH = ("pm", "rmvpe", "fcpe")


def preferences(settings):
    mode = settings.get("engine_mode")
    f0 = settings.get("f0method", "rmvpe")
    if not isinstance(mode, str) or mode not in NAMES:
        mode = FUSION if f0 == "astraf0" else STUDIO
    return mode, f0 if f0 in STUDIO_PITCH else "rmvpe"


def selected_pitch(mode, studio_pitch):
    if mode in (FUSION, NATIVE):
        return "astraf0"
    return studio_pitch if studio_pitch in STUDIO_PITCH else "rmvpe"


def find_rmvpe_path(root):
    """Check both supported layouts before loading a model, never per audio block."""
    from pathlib import Path

    for name in ("assets/rmvpe/rmvpe.pt", "rmvpe.pt"):
        path = Path(root) / name
        if path.is_file():
            return str(path)
    return None


def is_1227_base(root):
    """Match a complete AstraF0 base, not a Studio overlay on a legacy RVC."""
    from pathlib import Path

    base = Path(root)
    return all((base / name).is_file() for name in (
        "assets/astraf0.pt", "infer/pitch.py", "infer/astraf0/model.py",
    ))


def available_studio_pitch(root):
    """Probe optional files without importing torch, sounddevice or GPU libraries in Qt."""
    import importlib.util
    from pathlib import Path

    if not is_1227_base(root):
        return STUDIO_PITCH
    base = Path(root)
    choices = []
    if importlib.util.find_spec("parselmouth") is not None:
        choices.append("pm")
    if find_rmvpe_path(base):
        choices.append("rmvpe")
    if (any((base / name).is_file() for name in
            ("infer/fcpe.py", "infer/lib/fcpe.py", "infer/fcpe/__init__.py"))
            or importlib.util.find_spec("torchfcpe") is not None):
        choices.append("fcpe")
    return tuple(choices)
