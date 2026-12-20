"""OAuth claim-validation unit tests; not a live identity-provider acceptance."""

import asyncio, os, time, unittest
from unittest.mock import patch
from types import SimpleNamespace
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from bernix import auth


class AuthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def check(self, changes, expected):
        claims = {
            "iss": "https://issuer.example",
            "aud": "https://bernix.example/mcp",
            "sub": "alice",
            "scope": "bernix:train",
            "exp": int(time.time()) + 60,
        } | changes
        token = jwt.encode(claims, self.key, algorithm="RS256")
        client = SimpleNamespace(
            get_signing_key_from_jwt=lambda _: SimpleNamespace(
                key=self.key.public_key()
            )
        )
        with patch.multiple(
            auth,
            CLIENT=client,
            ISSUER="https://issuer.example",
            AUDIENCE="https://bernix.example/mcp",
        ):
            actual = asyncio.run(auth.authenticate("Bearer " + token))
        self.assertEqual(bool(actual), expected)

    def test_valid(self):
        self.check({}, True)

    def test_expired(self):
        self.check({"exp": 1}, False)

    def test_wrong_audience(self):
        self.check({"aud": "elsewhere"}, False)

    def test_wrong_issuer(self):
        self.check({"iss": "https://other.example"}, False)

    def test_wrong_scope(self):
        self.check({"scope": "read"}, False)

    def test_invalid_signature(self):
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        token = jwt.encode(
            {
                "iss": "https://issuer.example",
                "aud": "a",
                "sub": "alice",
                "exp": int(time.time()) + 60,
                "scope": "bernix:train",
            },
            other,
            algorithm="RS256",
        )
        client = SimpleNamespace(
            get_signing_key_from_jwt=lambda _: SimpleNamespace(
                key=self.key.public_key()
            )
        )
        with patch.multiple(
            auth, CLIENT=client, ISSUER="https://issuer.example", AUDIENCE="a"
        ):
            self.assertIsNone(asyncio.run(auth.authenticate("Bearer " + token)))

    def test_production_disables_dev_tokens(self):
        with (
            patch.multiple(auth, CLIENT=None),
            patch.dict(
                os.environ,
                {
                    "BERNIX_ENV": "production",
                    "BERNIX_TOKENS_JSON": '{"secret":"alice"}',
                },
            ),
        ):
            self.assertIsNone(asyncio.run(auth.authenticate("Bearer secret")))


if __name__ == "__main__":
    unittest.main()
