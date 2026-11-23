# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind each experimental chat request to the peer of the live mTLS socket."""

import hashlib
import os
import ssl
from uuid import uuid4

from uvicorn.protocols.http.h11_impl import H11Protocol

from vllm.v1.tenant_trace import emit


class TenantH11Protocol(H11Protocol):
    def connection_made(self, transport):
        super().connection_made(transport)
        peer = transport.get_extra_info("ssl_object")
        if peer is None or peer.context.verify_mode != ssl.CERT_REQUIRED:
            transport.abort()
            return
        cert = peer.getpeercert(binary_form=True)
        if not cert:
            transport.abort()
            return
        tenant = hashlib.sha256(cert).hexdigest()
        connection = uuid4().hex
        app = self.app

        async def authenticated_app(scope, receive, send):
            route = (scope["method"], scope["path"])
            # Lab-only cache reset: the measured image pins a separate controller
            # certificate. Inference customers cannot reset or force-abort work.
            controller = os.environ.get("CVMSERVE_TIMING_ATTACK_CONTROLLER")
            if (controller and tenant == controller
                    and route == ("POST", "/reset_prefix_cache")
                    and not scope.get("query_string")):
                emit("timing_reset", tenant=tenant)
                return await app(scope, receive, send)
            if route in (("GET", "/health"), ("GET", "/metrics")):
                return await app(scope, receive, send)
            if route != ("POST", "/v1/chat/completions"):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 404,
                        "headers": [(b"content-length", b"0")],
                    }
                )
                await send({"type": "http.response.body", "body": b""})
                return
            # Only the service mints the identifier that reaches the engine.
            # The caller's X-Request-Id is retained for HTTP response correlation.
            trace_id = f"cvmserve-{tenant}-{uuid4().hex}"
            scope["state"]["cvmserve_tenant"] = tenant
            scope["state"]["cvmserve_request_id"] = trace_id
            correlation = dict(scope["headers"]).get(b"x-request-id", b"")
            emit(
                "admit",
                tenant=tenant,
                response_id="chatcmpl-" + trace_id,
                connection=connection,
                client_request_id=correlation[:256].decode("latin1"),
            )
            return await app(scope, receive, send)

        self.app = authenticated_app
