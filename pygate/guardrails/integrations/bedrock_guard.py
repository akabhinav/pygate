"""AWS Bedrock Guardrails integration."""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from datetime import datetime, timezone

import httpx
import structlog

from pygate.guardrails.base import Guardrail, GuardrailAction, GuardrailResult
from pygate.guardrails.registry import register_guardrail

logger = structlog.get_logger("pygate.guardrails.bedrock")


def _sigv4_headers(
    method: str,
    url: str,
    body: bytes,
    region: str,
    access_key: str,
    secret_key: str,
    session_token: str | None = None,
) -> dict[str, str]:
    """Build AWS Signature V4 headers (minimal placeholder).

    A production implementation should use ``botocore`` or a dedicated SigV4
    library.  This helper covers the basic signing flow so that the integration
    pattern is visible without pulling in the full AWS SDK.
    """
    now = datetime.now(timezone.utc)
    datestamp = now.strftime("%Y%m%d")
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    service = "bedrock"

    credential_scope = f"{datestamp}/{region}/{service}/aws4_request"

    # --- Canonical request pieces ---
    from urllib.parse import urlparse

    parsed = urlparse(url)
    host = parsed.hostname or ""
    canonical_uri = parsed.path or "/"
    canonical_querystring = parsed.query or ""

    payload_hash = hashlib.sha256(body).hexdigest()

    headers_to_sign: dict[str, str] = {
        "host": host,
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
    }
    if session_token:
        headers_to_sign["x-amz-security-token"] = session_token

    signed_header_keys = sorted(headers_to_sign.keys())
    signed_headers_str = ";".join(signed_header_keys)
    canonical_headers = "".join(
        f"{k}:{headers_to_sign[k]}\n" for k in signed_header_keys
    )

    canonical_request = "\n".join(
        [
            method,
            canonical_uri,
            canonical_querystring,
            canonical_headers,
            signed_headers_str,
            payload_hash,
        ]
    )

    # --- String to sign ---
    cr_hash = hashlib.sha256(canonical_request.encode()).hexdigest()
    string_to_sign = f"AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{cr_hash}"

    # --- Signing key ---
    def _sign(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode(), hashlib.sha256).digest()

    k_date = _sign(f"AWS4{secret_key}".encode(), datestamp)
    k_region = _sign(k_date, region)
    k_service = _sign(k_region, service)
    k_signing = _sign(k_service, "aws4_request")

    signature = hmac.new(k_signing, string_to_sign.encode(), hashlib.sha256).hexdigest()

    authorization = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
        f"SignedHeaders={signed_headers_str}, Signature={signature}"
    )

    result_headers = {
        "Authorization": authorization,
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
        "Content-Type": "application/json",
    }
    if session_token:
        result_headers["x-amz-security-token"] = session_token

    return result_headers


@register_guardrail("bedrock_guardrails")
class BedrockGuardrail(Guardrail):
    guardrail_name = "bedrock_guardrails"
    supported_modes = ["pre_call", "post_call"]

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.region = config.get("region", "us-east-1")
        self.guardrail_id = config.get("guardrail_id", "")
        self.guardrail_version = config.get("guardrail_version", "DRAFT")
        self.access_key = config.get("aws_access_key_id", "")
        self.secret_key = config.get("aws_secret_access_key", "")
        self.session_token = config.get("aws_session_token")
        self.api_base = (
            config.get("api_base")
            or f"https://bedrock-runtime.{self.region}.amazonaws.com"
        )

    def _endpoint(self) -> str:
        return (
            f"{self.api_base}/guardrail/{self.guardrail_id}"
            f"/version/{self.guardrail_version}/apply"
        )

    def _is_configured(self) -> bool:
        return bool(self.access_key and self.secret_key and self.guardrail_id)

    async def _apply_guardrail(
        self, content: list[dict], source: str
    ) -> GuardrailResult:
        """Call the Bedrock ApplyGuardrail API.

        ``source`` must be ``"INPUT"`` or ``"OUTPUT"``.
        """
        start = time.monotonic()
        if not self._is_configured():
            return GuardrailResult(
                action=GuardrailAction.PASS, reason="Bedrock Guardrails not configured"
            )

        url = self._endpoint()
        body_dict = {"source": source, "content": content}
        body = json.dumps(body_dict).encode()

        try:
            headers = _sigv4_headers(
                method="POST",
                url=url,
                body=body,
                region=self.region,
                access_key=self.access_key,
                secret_key=self.secret_key,
                session_token=self.session_token,
            )

            async with httpx.AsyncClient() as client:
                resp = await client.post(url, headers=headers, content=body, timeout=10.0)
                data = resp.json()
                latency = (time.monotonic() - start) * 1000

                action = data.get("action", "NONE")
                if action == "GUARDRAIL_INTERVENED":
                    outputs = data.get("outputs", [])
                    reason = outputs[0].get("text", "Blocked by Bedrock Guardrails") if outputs else "Blocked by Bedrock Guardrails"
                    assessments = data.get("assessments", [])
                    return GuardrailResult(
                        action=GuardrailAction.BLOCK,
                        reason=reason,
                        metadata={"assessments": assessments},
                        latency_ms=latency,
                    )
                return GuardrailResult(action=GuardrailAction.PASS, latency_ms=latency)
        except Exception as e:
            logger.warning("bedrock_guardrail_failed", error=str(e), source=source)
            return GuardrailResult(
                action=GuardrailAction.PASS, reason=f"Bedrock Guardrails error: {e}"
            )

    async def check_input(self, messages, config=None):
        # Convert chat messages to Bedrock content format.
        content = [
            {"text": {"text": msg.get("content", "")}}
            for msg in messages
            if msg.get("content")
        ]
        return await self._apply_guardrail(content, source="INPUT")

    async def check_output(self, response_text, messages, config=None):
        content = [{"text": {"text": response_text}}]
        return await self._apply_guardrail(content, source="OUTPUT")
