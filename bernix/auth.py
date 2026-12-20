"""External OAuth resource-server validation; local tokens are development only."""

import asyncio
import json
import os
import secrets
import jwt

ISSUER = os.getenv("BERNIX_OAUTH_ISSUER", "").rstrip("/")
AUDIENCE = os.getenv("BERNIX_OAUTH_AUDIENCE", "")
JWKS = os.getenv("BERNIX_OAUTH_JWKS_URL", "")
CLIENT = jwt.PyJWKClient(JWKS) if JWKS else None


async def authenticate(authorization):
    if not authorization.startswith("Bearer "):
        return None
    token = authorization[7:]
    if CLIENT and ISSUER and AUDIENCE:
        try:

            def verify():
                key = CLIENT.get_signing_key_from_jwt(token)
                claims = jwt.decode(
                    token,
                    key.key,
                    algorithms=["RS256"],
                    audience=AUDIENCE,
                    issuer=ISSUER,
                    options={"require": ["exp", "iss", "aud", "sub"]},
                )
                if "bernix:train" not in claims.get("scope", "").split():
                    return None
                return ISSUER + ":" + claims["sub"]

            return await asyncio.to_thread(verify)
        except (jwt.PyJWTError, ValueError):
            return None
    if os.getenv("BERNIX_ENV", "development") == "production":
        return None
    tokens = json.loads(os.getenv("BERNIX_TOKENS_JSON", "{}"))
    return next(
        (
            owner
            for value, owner in tokens.items()
            if secrets.compare_digest(value, token)
        ),
        None,
    )
