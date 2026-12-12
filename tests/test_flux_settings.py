import os
from urllib.parse import parse_qs

import pytest

from intake_bot.bot import _get_flux_settings
from intake_bot.services.flux_stt import IntakeFluxSTTService
from intake_bot.services.flux_tts import IntakeFluxTTSService


@pytest.mark.parametrize(
    ("service", "settings"),
    [
        (
            IntakeFluxSTTService,
            IntakeFluxSTTService.Settings(model="flux-general-multi"),
        ),
        (IntakeFluxSTTService, IntakeFluxSTTService.Settings(model="flux-general-en")),
        (IntakeFluxTTSService, IntakeFluxTTSService.Settings(voice="flux-alexis-en")),
        (IntakeFluxTTSService, IntakeFluxTTSService.Settings(voice="flux-carmen-es")),
    ],
)
@pytest.mark.parametrize(
    "options, expected", [({}, "true"), ({"mip_opt_out": False}, "false")]
)
def test_intake_flux_mip_query(service, settings, options, expected):
    client = service(api_key="test", settings=settings, **options)
    assert parse_qs(client._build_query_string())["mip_opt_out"] == [expected]


@pytest.fixture(autouse=True)
def _clean_env():
    saved = {}
    keys = [
        "DEEPGRAM_FLUX_EAGER_EOT_THRESHOLD",
        "DEEPGRAM_FLUX_EOT_THRESHOLD",
        "DEEPGRAM_FLUX_EOT_TIMEOUT_MS",
        "DEEPGRAM_FLUX_MIN_CONFIDENCE",
    ]
    for key in keys:
        saved[key] = os.environ.pop(key, None)
    yield
    for key in keys:
        if saved[key] is not None:
            os.environ[key] = saved[key]
        else:
            os.environ.pop(key, None)


def test_flux_settings_defaults():
    settings = _get_flux_settings("test-call")
    assert settings["eager_eot_threshold"] == 0.6
    assert settings["eot_threshold"] == 0.6
    assert settings["eot_timeout_ms"] == 800
    assert settings["min_confidence"] == 0.5


def test_flux_settings_ws_test_defaults():
    settings = _get_flux_settings("ws-test-123")
    assert settings["eager_eot_threshold"] == 0.3
    assert settings["eot_threshold"] == 0.5
    assert settings["eot_timeout_ms"] == 1500
    assert settings["min_confidence"] == 0.1


@pytest.mark.parametrize("call_id", ["test-call", "ws-test-123"])
def test_flux_settings_eot_threshold_is_in_deepgram_range(call_id):
    # Deepgram rejects eot_threshold outside 0.5..1.0 with HTTP 400.
    settings = _get_flux_settings(call_id)
    assert 0.5 <= settings["eot_threshold"] <= 1.0


def test_flux_settings_custom_values(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_FLUX_EAGER_EOT_THRESHOLD", "0.8")
    monkeypatch.setenv("DEEPGRAM_FLUX_EOT_THRESHOLD", "0.9")
    monkeypatch.setenv("DEEPGRAM_FLUX_EOT_TIMEOUT_MS", "500")
    monkeypatch.setenv("DEEPGRAM_FLUX_MIN_CONFIDENCE", "0.7")
    settings = _get_flux_settings("test-call")
    assert settings["eager_eot_threshold"] == 0.8
    assert settings["eot_threshold"] == 0.9
    assert settings["eot_timeout_ms"] == 500
    assert settings["min_confidence"] == 0.7
