import secrets
from ipaddress import ip_address
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.secrets_manager import SecretStoreUnavailable, get_keyring_secret, get_secret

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
            request.url.path == "/settings/keys"
            and request.method == "POST"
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
    if not origin_value:
        return False
    try:
        origin = urlsplit(origin_value)
        target = urlsplit(str(request.base_url))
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
        or origin.scheme != target.scheme
        or origin.hostname is None
        or target.hostname is None
        or origin.hostname.casefold() != target.hostname.casefold()
        or origin_port != target_port
    ):
        return False
    if origin.hostname.casefold() == "localhost":
        return True
    try:
        return ip_address(origin.hostname).is_loopback
    except ValueError:
        return False


def get_auto_login_token() -> str:
    try:
        token = get_keyring_secret("gateway_token")
    except SecretStoreUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The system credential store is unavailable.",
        ) from exc
    if not token or token == "change-me":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="No gateway token is stored in the credential vault.",
        )
    return token
