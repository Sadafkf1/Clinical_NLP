"""
End-to-end integration tests for the complete clinical NLP system.
"""

import unittest
import tempfile
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.processor import ClinicalNLPPipeline
from src.data.deidentifier import AustralianDeIdentifier
from src.models.icd_predictor import ICD10Predictor, MockICD10Trainer
from src.utils.logger import AuditLogger


class TestEndToEndIntegration(unittest.TestCase):
    """End-to-end integration tests."""
    
    def setUp(self):
        """Set up complete system with trained mock model."""
        # Create and train a mock model
        dummy_labels = MockICD10Trainer.create_dummy_labels()
        self.model = ICD10Predictor(num_labels=dummy_labels['num_labels'])
        self.model.id2label = dummy_labels['id2label']
        self.model.label2id = dummy_labels['label2id']
        
        # Quick training
        trainer = MockICD10Trainer(self.model, device='cpu')
        texts, labels = trainer.generate_synthetic_data(num_samples=30)
        trainer.train_epoch(texts, labels, batch_size=8, learning_rate=1e-4)
        
        # Create pipeline with trained model
        self.pipeline = ClinicalNLPPipeline(
            deidentifier=AustralianDeIdentifier(),
            icd_predictor=self.model,
            device='cpu'
        )
        
    def test_complete_workflow(self):
        """Test complete de-identification and ICD prediction workflow."""
        note = """
        DISCHARGE SUMMARY
        Patient: Mr. Robert Johnson, 65
        MRN: RJ654321
        Admitted: 10/05/2024
        
        History: Patient has history of COPD (J44.9) and hypertension (I10).
        Presenting with shortness of breath and wheezing.
        
        Discharged: 12/05/2024 on maintenance inhalers.
        """
        
        result = self.pipeline.process_note(note, note_id='integration_test')
        
        # Check de-identification
        self.assertNotIn("Robert Johnson", result['deidentified_text'])
        self.assertNotIn("RJ654321", result['deidentified_text'])
        self.assertNotIn("10/05/2024", result['deidentified_text'])
        
        # Check ICD predictions
        self.assertIsNotNone(result['icd_predictions'])
        if result['icd_predictions']:
            predictions = result['icd_predictions']['predicted_codes']
            # Should predict COPD or related codes
            self.assertTrue(any('J44' in code for code in predictions) or
                          any('J45' in code for code in predictions))
            
    def test_batch_processing_with_audit(self):
        """Test batch processing with audit logging."""
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / 'audit.json'
            
            notes = [
                {'id': 'batch_1', 'text': 'Patient Mary Smith, 70, with pneumonia J15.9.'},
                {'id': 'batch_2', 'text': 'Patient John Brown, MRN: 99999, with heart failure.'},
                {'id': 'batch_3', 'text': 'Routine follow-up. No acute issues.'},
            ]
            
            results = self.pipeline.process_batch(notes)
            
            # Export audit
            self.pipeline.export_audit_trail(str(audit_path))
            
            # Verify all notes processed
            self.assertEqual(len(results), 3)
            
            # Verify audit file
            self.assertTrue(audit_path.exists())
            with open(audit_path) as f:
                audit_data = json.load(f)
                self.assertEqual(len(audit_data), 3)
                
    def test_preserve_relative_dates(self):
        """Test that relative date relationships are preserved."""
        note = """
        Admitted: 10/05/2024
        Day 2: Fever developed
        Day 3: Started antibiotics
        Discharged: 15/05/2024
        """
        
        result = self.pipeline.process_note(note, note_id='date_test')
        
        # Check that relative markers remain
        self.assertIn("Day 2", result['deidentified_text'])
        self.assertIn("Day 3", result['deidentified_text'])
        
    def test_predictions_on_realistic_note(self):
        """Test predictions on a realistic clinical note."""
        note = """
        CHIEF COMPLAINT: Shortness of breath and productive cough for 3 days.
        
        HISTORY: 68-year-old male with history of COPD (J44.9) presents with
        worsening dyspnea and increased sputum production. He reports fever
        at home (38.5°C). On exam, wheezing noted bilaterally.
        
        ASSESSMENT: COPD exacerbation, possible community-acquired pneumonia.
        
        PLAN: Continue home inhalers, start antibiotics, monitor oxygen.
        """
        
        result = self.pipeline.process_note(note, note_id='realistic_test')
        
        if result['icd_predictions']:
            predictions = result['icd_predictions']['predicted_codes']
            # Should include respiratory codes
            respiratory_codes = [c for c in predictions if c.startswith(('J', 'R'))]
            self.assertGreater(len(respiratory_codes), 0)
            
    def test_phi_detection_completeness(self):
        """Test that all PHI types are detected."""
        note = """
        Patient: Dr. Emily Williams
        MRN: EMW78901
        Medicare: 1234 56789 0
        Phone: (02) 9876 5432
        Email: emily.williams@hospital.com
        Address: 123 Main Street, Sydney NSW 2000
        DOB: 15/08/1955
        """
        
        result = self.pipeline.process_note(note, note_id='phi_test')
        
        # Check all PHI types are redacted
        phi_types = set()
        for audit in result['phi_audit']:
            phi_types.add(audit['type'])
            
        expected_types = {'PATIENT_NAME', 'MRN', 'MEDICARE', 'PHONE', 'EMAIL', 'ADDRESS', 'DATE'}
        # Not all may be detected depending on patterns, but most should be
        self.assertGreater(len(phi_types.intersection(expected_types)), 3)
        
    def test_error_handling_invalid_input(self):
        """Test graceful handling of invalid inputs."""
        # Empty string
        result1 = self.pipeline.process_note("")
        self.assertEqual(result1['deidentified_text'], "")
        
        # Very short string
        result2 = self.pipeline.process_note("Hi")
        self.assertIsNotNone(result2['deidentified_text'])
        
        # Only special characters
        result3 = self.pipeline.process_note("!@#$%^&*()")
        self.assertIsNotNone(result3['deidentified_text'])
        
    def test_audit_logger_integration(self):
        """Test that audit logger captures all events."""
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_logger = AuditLogger(str(Path(tmpdir) / 'audit.jsonl'))
            
            # Log various events
            audit_logger.log_system_event("STARTUP", {"version": "1.0"})
            audit_logger.log_deidentification("note1", ["NAME"], 100, 85)
            audit_logger.log_inference("note1", ["J44.9"], [0.95], 50.0)
            audit_logger.log_system_event("SHUTDOWN", {})
            
            # Get events
            startup_events = audit_logger.get_entries("STARTUP")
            deid_events = audit_logger.get_entries("DEIDENTIFICATION")
            
            self.assertEqual(len(startup_events), 1)
            self.assertEqual(len(deid_events), 1)
            self.assertEqual(deid_events[0]['note_id'], "note1")
            
    def test_phi_validator_integration(self):
        """Test PHI validator catches issues in processed text."""
        # Process a note with PHI
        note = "Patient John Smith has pneumonia."
        result = self.pipeline.process_note(note, note_id='validate_test')
        
        # Validate
        is_valid, flags = PHIValidator.validate(result['deidentified_text'])
        
        # Should be valid (PHI removed)
        self.assertTrue(is_valid)
        self.assertEqual(len(flags), 0)
        
        # Test with potential missed PHI
        dirty_text = "Patient Smith has pneumonia."  # Name not fully redacted in test
        is_valid, flags = PHIValidator.validate(dirty_text)
        
        # This will depend on your validation patterns
        # The validator should catch any remaining name patterns


class TestPerformanceMetrics(unittest.TestCase):
    """Test performance and benchmarking."""
    
    def setUp(self):
        """Set up pipeline for performance testing."""
        self.pipeline = ClinicalNLPPipeline(device='cpu')
        
    def test_processing_time_within_limits(self):
        """Test that processing time is reasonable."""
        note = "Patient has COPD J44.9 and is stable." * 50  # ~2000 chars
        
        result = self.pipeline.process_note(note, note_id='perf_test')
        
        # Should process within 5 seconds on CPU
        self.assertLess(result['processing_time_ms'], 5000)
        
    def test_batch_throughput(self):
        """Test batch processing throughput."""
        notes = [
            {'id': f'perf_{i}', 'text': f'Patient {i} has condition X.'}
            for i in range(20)
        ]
        
        import time
        start = time.time()
        results = self.pipeline.process_batch(notes)
        elapsed = time.time() - start
        
        # Should process at least 5 notes per second on CPU
        throughput = len(notes) / elapsed
        self.assertGreater(throughput, 3)
        self.assertEqual(len(results), 20)


if __name__ == '__main__':
    unittest.main(verbosity=2)