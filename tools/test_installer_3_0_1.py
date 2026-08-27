from pathlib import Path


def test_validator_isolates_com_sensitive_imports():
    root = Path(__file__).resolve().parents[1]
    text = (root / "tools" / "validate_install.py").read_text(encoding="utf-8")
    assert "subprocess.run" in text
    assert 'OPTIONAL_ISOLATED = ["dxcam", "soundcard"]' in text
    assert "sys.path.insert" in text
