from dokument_assistent import config


def test_defaults_are_free_tier_friendly():
    assert config.PROVIDER in {"gemini", "claude"}
    assert config.GEMINI_MODEL.startswith("gemini")
