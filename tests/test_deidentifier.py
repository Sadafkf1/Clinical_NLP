"""Tests for de-identification module."""

import unittest
from src.data.deidentifier import AustralianDeIdentifier, PHIDetector


class TestPHIDetector(unittest.TestCase):
    """Test PHI detection functionality."""
    
    def test_detect_name(self):
        text = "Patient Mr. John Smith was admitted."
        matches = PHIDetector.detect(text)
        self.assertTrue(any('PATIENT_NAME' in m for m in matches))
    
    def test_detect_phone(self):
        text = "Contact: 0412 345 678"
        matches = PHIDetector.detect(text)
        self.assertTrue(any('PHONE' in m for m in matches))
    
    def test_detect_email(self):
        text = "Email: patient@example.com"
        matches = PHIDetector.detect(text)
        self.assertTrue(any('EMAIL' in m for m in matches))
    
    def test_no_false_positives(self):
        text = "Patient has COPD J44.9 and hypertension."
        matches = PHIDetector.detect(text)
        self.assertEqual(len(matches), 0)


class TestDeIdentifier(unittest.TestCase):
    """Test de-identification functionality."""
    
    def setUp(self):
        self.deidentifier = AustralianDeIdentifier(date_shift_days=30)
    
    def test_deidentify_name(self):
        text = "Dr. Sarah Williams reviewed the patient."
        result = self.deidentifier.deidentify(text)
        self.assertNotIn("Sarah Williams", result['text'])
        self.assertIn("[PATIENT_NAME_REDACTED]", result['text'])
    
    def test_deidentify_phone(self):
        text = "Call 0412345678 for follow-up."
        result = self.deidentifier.deidentify(text)
        self.assertNotIn("0412345678", result['text'])
    
    def test_audit_trail(self):
        text = "Patient John Smith, MRN: ABC12345"
        result = self.deidentifier.deidentify(text)
        self.assertGreater(len(result['audit']), 0)
        self.assertEqual(result['phi_count'], 2)
    
    def test_empty_text(self):
        result = self.deidentifier.deidentify("")
        self.assertEqual(result['text'], "")
        self.assertEqual(result['phi_count'], 0)
    
    def test_age_aggregation(self):
        text = "Patient is 95 years old with dementia."
        result = self.deidentifier.deidentify(text)
        self.assertIn("[AGE>89]", result['text'])
        self.assertNotIn("95", result['text'])


if __name__ == '__main__':
    unittest.main()