"""Reads ride out Cloudflare failing to reach the backend; writes do not replay.

On 2026-12-03, api.decimal.ai answered some requests from outside with Cloudflare's 520, or
after 30-60 s, while Cloud Run's own clock had every request answered in under 6 s. The same
read sent again a moment later came back in 0.5 s. So:

* 520/522/524 (Cloudflare got nothing usable from the backend) are retried on the same ladder as
  502/503/504, but only for a request that is safe to send twice: a read, or a call marked
  ``idempotent=True``. A write gets the error, because a 520 or 524 can follow a write that landed.
* A read that gets no answer at all (a timeout, or the connection dropped before the reply) is sent
  again up to ``_MAX_NO_ANSWER_RETRIES`` times. A write is never sent again on a timeout.
* One try of a read waits at most ``_SAFE_TRY_TIMEOUT_S`` instead of the client's whole timeout.
"""

from unittest.mock import patch

import httpx
import pytest

from decimalai._client import (
    DecimalAIClient,
    DecimalAPIError,
    _MAX_NO_ANSWER_RETRIES,
    _MAX_RETRIES,
    _SAFE_TRY_TIMEOUT_S,
    _one_attempt_per_request,
)
from decimalai.schema.trace import RunTrace

BASE = "http://localhost:9999"
PROMPT_PATH = "/api/v1/agents/order-support/prompt"


def _client(**kwargs) -> DecimalAIClient:
    return DecimalAIClient(api_key="dai_sk_test", base_url=BASE, **kwargs)


def _edge(status: int, method: str = "GET", path: str = PROMPT_PATH) -> httpx.Response:
    """Cloudflare's own error page: HTML, no Retry-After, nothing from the backend on it."""
    return httpx.Response(
        status,
        headers={"Content-Type": "text/html; charset=UTF-8", "Server": "cloudflare"},
        text=f"<title>decimal.ai | {status}: Web server is returning an unknown error</title>",
        request=httpx.Request(method, BASE + path),
    )


def _ok(method: str = "GET", path: str = PROMPT_PATH, body=None) -> httpx.Response:
    return httpx.Response(200, json=body or {"status": "ok"}, request=httpx.Request(method, BASE + path))


def _read_timeout() -> httpx.ReadTimeout:
    return httpx.ReadTimeout("The read operation timed out", request=httpx.Request("GET", BASE + PROMPT_PATH))


class TestCloudflareEdgeStatuses:

    @pytest.mark.parametrize("status", [520, 522, 524])
    @patch("time.sleep")
    def test_a_read_is_asked_again_and_gets_its_answer(self, mock_sleep, status):
        client = _client()
        with patch.object(client._http, "request") as mock_req:
            mock_req.side_effect = [_edge(status), _ok()]
            resp = client._request_with_retry("GET", PROMPT_PATH)

        assert resp.status_code == 200
        assert mock_req.call_count == 2
        mock_sleep.assert_called_once()

    @pytest.mark.parametrize("status", [520, 522, 524])
    @patch("time.sleep")
    def test_a_write_is_not_sent_twice(self, mock_sleep, status):
        """A 520 or 524 can follow a write the backend applied: replaying it could double-write."""
        client = _client()
        with patch.object(client._http, "request") as mock_req:
            mock_req.return_value = _edge(status, "POST", "/api/v1/evaluators")
            with pytest.raises(DecimalAPIError) as raised:
                client._request_with_retry("POST", "/api/v1/evaluators", json={})

        assert raised.value.status_code == status
        assert mock_req.call_count == 1
        mock_sleep.assert_not_called()

    @patch("time.sleep")
    def test_a_call_marked_idempotent_is_asked_again(self, mock_sleep):
        """Trace ingest carries a client-made id, so a replay can never store a second copy."""
        client = _client()
        with patch.object(client._http, "request") as mock_req:
            mock_req.side_effect = [_edge(520, "POST", "/api/v1/traces"),
                                    _ok("POST", "/api/v1/traces", {"status": "ok", "trace_id": "t-1"})]
            result = client.ingest_trace(RunTrace(agent_name="order-support"))

        assert result["status"] == "ok"
        assert mock_req.call_count == 2

    @patch("time.sleep")
    def test_same_ladder_as_502_503_504_and_the_last_one_raises_with_its_real_status(self, mock_sleep):
        client = _client()
        with patch("random.uniform", side_effect=lambda lo, hi: hi), \
                patch.object(client._http, "request") as mock_req:
            mock_req.return_value = _edge(520)
            with pytest.raises(DecimalAPIError) as raised:
                client._request_with_retry("GET", PROMPT_PATH)

        assert raised.value.status_code == 520
        assert mock_req.call_count == _MAX_RETRIES + 1
        assert [c[0][0] for c in mock_sleep.call_args_list] == [1.0, 2.0, 4.0]

    @patch("time.sleep")
    def test_agent_config_survives_a_520(self, mock_sleep):
        """The read behind decimalai.agent_config(): the call that showed the tutorial notebook a 520."""
        client = _client()
        prompt = {"agent_name": "order-support", "prompt": "You are Acme's support agent.", "version": 3}
        with patch.object(client._http, "request") as mock_req:
            mock_req.side_effect = [_edge(520), _ok(body=prompt)]
            assert client.get_agent_prompt("order-support") == prompt


class TestReadsThatGetNoAnswer:

    @pytest.mark.parametrize("failure", [
        _read_timeout(),
        httpx.ConnectTimeout("timed out", request=httpx.Request("GET", BASE + PROMPT_PATH)),
        httpx.RemoteProtocolError("Server disconnected without sending a response.",
                                  request=httpx.Request("GET", BASE + PROMPT_PATH)),
    ], ids=["read-timeout", "connect-timeout", "dropped-connection"])
    @patch("time.sleep")
    def test_a_read_is_sent_again(self, mock_sleep, failure):
        client = _client()
        with patch.object(client._http, "request") as mock_req:
            mock_req.side_effect = [failure, _ok()]
            resp = client._request_with_retry("GET", PROMPT_PATH)

        assert resp.status_code == 200
        assert mock_req.call_count == 2
        mock_sleep.assert_called_once()

    @patch("time.sleep")
    def test_a_read_that_never_answers_gives_up_with_the_same_error_as_before(self, mock_sleep):
        client = _client()
        with patch.object(client._http, "request") as mock_req:
            mock_req.side_effect = [_read_timeout() for _ in range(10)]
            with pytest.raises(httpx.ReadTimeout):
                client._request_with_retry("GET", PROMPT_PATH)

        assert mock_req.call_count == _MAX_NO_ANSWER_RETRIES + 1
        assert mock_sleep.call_count == _MAX_NO_ANSWER_RETRIES

    @patch("time.sleep")
    def test_no_answer_and_an_edge_error_share_one_ladder(self, mock_sleep):
        client = _client()
        with patch.object(client._http, "request") as mock_req:
            mock_req.side_effect = [_read_timeout(), _edge(524), _ok()]
            resp = client._request_with_retry("GET", PROMPT_PATH)

        assert resp.status_code == 200
        assert mock_req.call_count == 3

    @pytest.mark.parametrize("idempotent", [False, True])
    @patch("time.sleep")
    def test_a_write_that_got_no_answer_is_not_sent_again(self, mock_sleep, idempotent):
        """It may have landed. Trace ingest has its own answer: flush() keeps the batch for later."""
        client = _client()
        with patch.object(client._http, "request") as mock_req:
            mock_req.side_effect = _read_timeout()
            with pytest.raises(httpx.ReadTimeout):
                client._request_with_retry("POST", "/api/v1/traces", json={}, idempotent=idempotent)

        assert mock_req.call_count == 1
        mock_sleep.assert_not_called()


class TestHowLongOneTryOfAReadWaits:

    def _timeouts(self, client, method, **kwargs):
        with patch.object(client._http, "request") as mock_req:
            mock_req.return_value = _ok(method)
            client._request_with_retry(method, PROMPT_PATH, **kwargs)
        return mock_req.call_args.kwargs.get("timeout", "client default")

    def test_a_read_waits_at_most_15_seconds_per_try(self):
        assert _SAFE_TRY_TIMEOUT_S == 15.0
        assert self._timeouts(_client(), "GET") == 15.0  # the client's default is 30 s
        assert self._timeouts(_client(), "HEAD") == 15.0

    def test_a_write_keeps_the_clients_timeout(self):
        assert self._timeouts(_client(), "POST", json={}) == "client default"
        assert self._timeouts(_client(), "PUT", json={}, idempotent=True) == "client default"

    def test_a_shorter_client_timeout_or_an_explicit_one_is_kept(self):
        assert self._timeouts(_client(timeout=5.0), "GET") == 5.0
        assert self._timeouts(_client(), "GET", timeout=40.0) == 40.0

    def test_a_client_timeout_that_is_not_a_number_is_left_alone(self):
        assert self._timeouts(_client(timeout=httpx.Timeout(60.0, connect=5.0)), "GET") == "client default"
        assert self._timeouts(_client(timeout=None), "GET") == "client default"


class TestAnOuterLadderStillGetsOneAttempt:

    @patch("time.sleep")
    def test_a_520_and_a_timeout_are_each_one_attempt(self, mock_sleep):
        client = _client()
        with patch.object(client._http, "request") as mock_req, _one_attempt_per_request():
            mock_req.return_value = _edge(520)
            with pytest.raises(DecimalAPIError):
                client._request_with_retry("GET", PROMPT_PATH)
            mock_req.return_value = None
            mock_req.side_effect = _read_timeout()
            with pytest.raises(httpx.ReadTimeout):
                client._request_with_retry("GET", PROMPT_PATH)

        assert mock_req.call_count == 2
        mock_sleep.assert_not_called()
