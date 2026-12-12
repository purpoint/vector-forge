"""Provider contract tests use MockTransport only; no hosted requests or costs."""

import json
import httpx
import numpy as np
import pytest
from vectorforge.embeddings import VoyageEmbedder


def test_voyage_rest_contract_and_ordering():
    calls = []

    def respond(request):
        calls.append(request)
        assert request.url == httpx.URL("https://api.voyageai.com/v1/embeddings")
        assert request.headers["Authorization"] == "Bearer fake-token"
        payload = json.loads(request.content)
        assert (
            payload["input"] == ["alpha", "beta"]
            and payload["model"] == "voyage-4-lite"
        )
        assert payload["input_type"] is None and payload["output_dimension"] == 256
        assert request.extensions["timeout"]["read"] == 30
        return httpx.Response(
            200,
            json={
                "model": "voyage-4-lite",
                "data": [
                    {"index": 1, "embedding": [2.0] * 256},
                    {"index": 0, "embedding": [1.0] * 256},
                ],
            },
        )

    provider = VoyageEmbedder(
        dim=256, api_key="fake-token", transport=httpx.MockTransport(respond)
    )
    try:
        result = provider.embed(["alpha", "beta"])
        assert result.shape == (2, 256) and result.dtype == np.float32
        np.testing.assert_array_equal(result[:, 0], [1, 2])
        assert provider.embed([]).shape == (0, 256) and len(calls) == 1
    finally:
        provider.close()


@pytest.mark.parametrize(
    "case", ["duplicate", "wrong_dimension", "missing", "invalid_json", "nonfinite"]
)
def test_voyage_rejects_invalid_indexed_responses(case):
    def respond(request):
        rows = [{"index": 0, "embedding": [0.0] * 256}]
        if case == "duplicate":
            rows *= 2
        elif case == "wrong_dimension":
            rows[0]["embedding"] = [0.0]
        elif case == "missing":
            rows = []
        elif case == "invalid_json":
            return httpx.Response(200, content=b"not json")
        elif case == "nonfinite":
            return httpx.Response(
                200,
                content=json.dumps(
                    {"data": [{"index": 0, "embedding": [float("nan")] + [0.0] * 255}]}
                ).encode(),
            )
        return httpx.Response(200, json={"data": rows})

    provider = VoyageEmbedder(
        dim=256, api_key="fake-token", transport=httpx.MockTransport(respond)
    )
    try:
        with pytest.raises(ValueError, match="invalid Voyage embedding response"):
            provider.embed(["alpha"])
    finally:
        provider.close()


@pytest.mark.parametrize("status", [429, 307])
def test_voyage_does_not_retry_failures_or_follow_redirects(status):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(
            status,
            headers={"Location": "https://untrusted.test/"},
            json={"detail": "private provider failure"},
        )

    provider = VoyageEmbedder(
        api_key="fake-token", transport=httpx.MockTransport(respond)
    )
    try:
        with pytest.raises(httpx.HTTPStatusError):
            provider.embed(["alpha"])
        assert len(calls) == 1 and calls[0].url.host == "api.voyageai.com"
    finally:
        provider.close()


def test_voyage_requires_credentials_and_bounds_input_batch(monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VOYAGE_API_KEY"):
        VoyageEmbedder()
    provider = VoyageEmbedder(
        api_key="fake-token",
        transport=httpx.MockTransport(lambda request: pytest.fail("must not send")),
    )
    try:
        with pytest.raises(ValueError, match="1000"):
            provider.embed(["x"] * 1001)
    finally:
        provider.close()
