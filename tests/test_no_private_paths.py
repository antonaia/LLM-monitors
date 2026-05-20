from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _pattern_parts():
    return [
        ("windows_user_path", "C:" + "\\Users\\"),
        ("colab_private_path", "/content/drive/" + "Othercomputers"),
        ("personal_name", "mar" + "tin"),
        ("email_provider", "gm" + "ail"),
        ("token_name", "HF_" + "TOKEN"),
        ("bearer_secret", "bear" + "er "),
    ]


def test_no_private_paths_or_secret_values_in_public_files():
    allowed_files = {ROOT / ".env.example", Path(__file__)}
    allowed_dirs = {".git", "__pycache__", ".pytest_cache"}

    offenders = []
    for path in ROOT.rglob("*"):
        if path.is_dir():
            continue
        if any(part in allowed_dirs for part in path.parts):
            continue
        if path in allowed_files:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lowered = text.lower()
        for label, pattern in _pattern_parts():
            if pattern.lower() in lowered:
                offenders.append((label, str(path.relative_to(ROOT))))

    assert offenders == []


def test_private_data_directories_are_absent():
    for dirname in ["journal", "reports", "outputs", "runtime", "runs", "uploads", "local_private"]:
        assert not (ROOT / dirname).exists()

