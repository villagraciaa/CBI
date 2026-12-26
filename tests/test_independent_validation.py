import json
import unittest
from dataclasses import replace
from fractions import Fraction

from certified_intervals import Interval
from certified_intervals.core import _atanh_bounds
from certified_intervals.validation import (
    exp_certificate,
    verify_exp_certificate,
    log_certificate,
    verify_log_certificate,
    atanh_certificate,
    verify_atanh_certificate,
    validate_primary_exp,
    validate_primary_log,
    validate_primary_atanh,
    certificate_to_json,
    certificate_from_json,
    verify_certificate,
)


class TestIndependentValidation(unittest.TestCase):
    def test_exp_certificate_verifier_and_tamper_detection(self):
        for bits in (16, 53, 128, 256):
            for x in (Fraction(-3), Fraction(-1, 8), Fraction(0), Fraction(1, 8), Fraction(3)):
                cert = exp_certificate(x, bits, 24)
                self.assertTrue(verify_exp_certificate(cert))
        cert = exp_certificate(Fraction(1, 3), 64, 24)
        self.assertFalse(verify_exp_certificate(replace(cert, upper=cert.upper + 1)))

    def test_log_certificate_verifier_and_tamper_detection(self):
        for bits in (16, 53, 128, 256):
            for x in (Fraction(1, 8), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(8)):
                cert = log_certificate(x, bits, 24)
                self.assertTrue(verify_log_certificate(cert))
        cert = log_certificate(Fraction(3, 2), 64, 24)
        self.assertFalse(verify_log_certificate(replace(cert, lower=cert.lower - 1)))

    def test_atanh_independent_path(self):
        for bits in (16, 53, 128, 256):
            for x in (Fraction(0), Fraction(1, 16), Fraction(1, 8), Fraction(1, 4), Fraction(1, 3)):
                cert = atanh_certificate(x, bits, 32)
                self.assertTrue(verify_atanh_certificate(cert))
                lo, hi = _atanh_bounds(x, bits)
                self.assertLessEqual(lo, cert.lower)
                self.assertLessEqual(cert.upper, hi)
                self.assertTrue(validate_primary_atanh(x, bits, 32)[0])

    def test_primary_exp_is_independently_certified(self):
        for bits in (16, 53, 128, 256):
            for n in range(-12, 13):
                x = Fraction(n, 4)
                self.assertTrue(validate_primary_exp(Interval.point(x, bits), 24)[0])

    def test_primary_log_is_independently_certified(self):
        for bits in (16, 53, 128, 256):
            for n in range(1, 33):
                x = Fraction(n, 8)
                self.assertTrue(validate_primary_log(Interval.point(x, bits), 24)[0])

    def test_json_round_trip_and_tamper_detection(self):
        certs = [
            exp_certificate(Fraction(1, 3), 64, 24),
            log_certificate(Fraction(7, 5), 64, 24),
            atanh_certificate(Fraction(1, 7), 64, 32),
        ]
        for cert in certs:
            text = certificate_to_json(cert)
            rebuilt = certificate_from_json(text)
            self.assertTrue(verify_certificate(rebuilt))
            data = json.loads(text)
            data["upper"][0] += data["upper"][1]
            tampered = certificate_from_json(json.dumps(data))
            self.assertFalse(verify_certificate(tampered))

    def test_domains(self):
        with self.assertRaises(ValueError):
            log_certificate(0)
        with self.assertRaises(ValueError):
            atanh_certificate(1)
        with self.assertRaises(ValueError):
            validate_primary_atanh(Fraction(1, 2))


if __name__ == '__main__':
    unittest.main()
