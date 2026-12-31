"""Chat requests for hosted presets with a fixed endpoint and dedicated key."""

import json

import httpx
import pytest

from hemisphere_harness import ConfigError, Settings, build_right

PRESETS = [
    ("cheaper-inference", "CHEAPER_INFERENCE_API_KEY", "https://api.cheaperinference.com/v1/chat/completions"),
    ("freeai", "FREEAI_API_KEY", "https://www.freeai.com/api/v1/chat/completions"),
]


@pytest.mark.parametrize(("provider", "variable", "endpoint"), PRESETS)
async def test_hosted_provider_sends_its_own_key_to_its_own_endpoint(clean_env, provider, variable, endpoint):
    async def handle(self, request):
        assert str(request.url) == endpoint
        assert request.headers["authorization"] == "Bearer " + variable
        assert json.loads(request.content)["model"] == "some/model"
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    clean_env.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    for _, name, _ in PRESETS:
        clean_env.setenv(name, name)
    right = build_right(Settings(right_provider=provider, right_model="some/model"))
    try:
        assert await right.generate("hello") == "ok"
    finally:
        await right.aclose()


@pytest.mark.parametrize(("provider", "variable"), [(name, key) for name, key, _ in PRESETS])
def test_fixed_endpoint_presets_require_explicit_selection_and_their_own_key(clean_env, provider, variable):
    clean_env.setenv("RIGHT_MODEL", "m")
    clean_env.setenv(variable, "  ")
    with pytest.raises(ConfigError, match=variable):
        build_right(Settings(right_provider=provider))
    clean_env.setenv(variable, variable)
    with pytest.raises(ConfigError, match="not served"):
        build_right(Settings(right_provider="auto"))
    with pytest.raises(ConfigError, match="HARNESS_LOCAL_ONLY"):
        build_right(Settings(right_provider=provider, harness_local_only=True))
    with pytest.raises(ConfigError, match="RIGHT_API_KEY"):
        build_right(Settings(right_provider=provider, right_api_key="other-key"))
    with pytest.raises(ConfigError, match="RIGHT_BASE_URL"):
        build_right(Settings(right_provider=provider, right_base_url="https://proxy.example/v1"))
