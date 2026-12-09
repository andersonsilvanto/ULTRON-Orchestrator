import secrets
from ipaddress import ip_address
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.secrets_manager import get_secret

bearer_scheme = HTTPBearer(auto_error=False)
AUTO_LOGIN_COOKIE = "ultron_gateway_session"


def require_gateway_key(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(bearer_scheme)
    ],
    request: Request,
) -> None:
    if request.url.path in {"/", "/ui"}:
        return

    if request.url.path == "/settings/keys/auto-login":
        return

    configured_key = get_secret("gateway_token")
    if not configured_key or configured_key == "change-me":
        if (
            request.method in {"GET", "HEAD"}
            and request.url.path
            in {"/settings/keys/status", "/api/settings/keys"}
            and is_same_origin_loopback_request(request)
        ):
            return
        if (
            request.method == "POST"
            and request.url.path
            in {
                "/settings/keys",
                "/api/settings/keys",
                "/api/settings/keys/test",
            }
            and is_same_origin_loopback_request(request)
        ):
            return
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway authentication is not configured.",
        )

    supplied_key = credentials.credentials if credentials is not None else None
    if supplied_key is None:
        cookie_key = request.cookies.get(AUTO_LOGIN_COOKIE)
        if cookie_key is not None and is_same_origin_loopback_request(request):
            supplied_key = cookie_key
    if supplied_key is None or not secrets.compare_digest(
        supplied_key,
        configured_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing gateway credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def is_same_origin_loopback_request(request: Request) -> bool:
    client = request.client
    if client is None:
        return False
    try:
        if not ip_address(client.host).is_loopback:
            return False
    except ValueError:
        return False

    origin_value = request.headers.get("origin")
    try:
        target = urlsplit(str(request.base_url))
        if not _is_loopback_hostname(target.hostname):
            return False
        if not origin_value:
            return (
                request.method in {"GET", "HEAD"}
                and request.headers.get("sec-fetch-site") == "same-origin"
            )
        origin = urlsplit(origin_value)
        origin_port = origin.port or (443 if origin.scheme == "https" else 80)
        target_port = target.port or (443 if target.scheme == "https" else 80)
    except ValueError:
        return False
    if (
        origin.scheme not in {"http", "https"}
        or origin.username is not None
        or origin.password is not None
        or origin.path not in {"", "/"}
        or origin.query
        or origin.fragment
        or origin.hostname is None
        or target.hostname is None
        or origin.scheme != target.scheme
        or origin.hostname.casefold() != target.hostname.casefold()
        or origin_port != target_port
    ):
        return False
    return _is_loopback_hostname(origin.hostname)


def _is_loopback_hostname(hostname: str | None) -> bool:
    if hostname is None:
        return False
    if hostname.casefold() == "localhost":
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False


def get_auto_login_token() -> str:
    token = get_secret("gateway_token")
    if not token or token == "change-me":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="No gateway token is stored in the credential vault.",
        )
    return token
