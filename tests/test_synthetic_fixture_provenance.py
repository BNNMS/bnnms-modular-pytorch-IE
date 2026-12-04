import json
from hashlib import sha256
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures" / "m59_synthetic"


def test_synthetic_fixture_provenance_and_integrity():
    provenance = json.loads((FIXTURES / "provenance.json").read_text())
    assert provenance["seed"] == 260501
    assert "not trained, copied, or derived" in provenance["purpose"]
    assert provenance["artifacts"]
    for name, expected in provenance["artifacts"].items():
        assert sha256((FIXTURES / name).read_bytes()).hexdigest() == expected
    for path in FIXTURES.iterdir():
        assert "training_model.py" not in path.name
        assert "training_modules.py" not in path.name
        assert "training_lora.py" not in path.name
