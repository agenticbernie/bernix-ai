import unittest

from bernix.app import extra_allowed_hosts


class AllowedHostTests(unittest.TestCase):
    def test_parses_exact_hosts(self):
        self.assertEqual(
            extra_allowed_hosts(" internal.altare:8000, proxy.lan ,, [::1]:9000 "),
            ["internal.altare:8000", "proxy.lan", "[::1]:9000"],
        )

    def test_rejects_wildcard(self):
        with self.assertRaises(ValueError):
            extra_allowed_hosts("*.altare.gg")
