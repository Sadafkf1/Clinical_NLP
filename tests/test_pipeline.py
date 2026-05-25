"""
Integration tests for the clinical NLP pipeline.
Tests end-to-end functionality with synthetic data.
"""

import unittest
import json
import tempfile
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.processor import ClinicalNLPPipeline
from src.data.deidentifier import AustralianDeIdentifier
from src.models.icd_predictor import ICD10Predictor, MockICD10Trainer
from src.utils.validators import PHIValidator, ICDOutputValidator
from src.utils.logger import AuditLogger


class TestPipelineComponents(unittest.TestCase):
    """Test individual pipeline components."""
    
    def setUp(self):
        """Set up test environment."""
        self.deidentifier = AustralianDeIdentifier(date_shift_days=30)
        self.pipeline = ClinicalNLPPipeline(
            deidentifier=self.deidentifier,
            device='cpu'
        )
        
    def test_deidentifier_basic(self):
        """Test basic de-identification functionality."""
        text = "Patient John Smith was admitted on 15/03/2024."
        result = self.deidentifier.deidentify(text)
        
        self.assertNotIn("John Smith", result['text'])
        self.assertNotIn("15/03/2024", result['text'])
        self.assertGreater(result['phi_count'], 0)
        
    def test_deidentifier_no_phi(self):
        """Test text with no PHI remains unchanged."""
        text = "Patient has COPD and hypertension. Discharged in stable condition."
        result = self.deidentifier.deidentify(text)
        
        # Should still contain clinical terms
        self.assertIn("COPD", result['text'])
        self.assertIn("hypertension", result['text'])
        self.assertEqual(result['phi_count'], 0)
        
    def test_deidentifier_multiple_phi_types(self):
        """Test detection of multiple PHI types."""
        text = """
        Patient: Mrs. Jane Doe
        MRN: ABC12345
        Phone: 0412345678
        Email: jane.doe@email.com
        """
        result = self.deidentifier.deidentify(text)
        
        # Check all PHI types were detected
        phi_types = [audit['type'] for audit in result['audit']]
        self.assertIn('PATIENT_NAME', phi_types)
        self.assertIn('PHONE', phi_types)
        self.assertIn('EMAIL', phi_types)
        
    def test_date_shifting(self):
        """Test that dates are shifted but remain valid."""
        text = "Admission date: 15/03/2024"
        result = self.deidentifier.deidentify(text)
        
        # Date should be replaced or shifted
        self.assertNotEqual(result['text'], text)
        
    def test_phi_validator(self):
        """Test PHI validator catches residual identifiers."""
        clean_text = "Patient has pneumonia. Discharged on [DATE_REDACTED]."
        is_valid, flags = PHIValidator.validate(clean_text)
        self.assertTrue(is_valid)
        
        dirty_text = "Patient John Smith has pneumonia."
        is_valid, flags = PHIValidator.validate(dirty_text)
        self.assertFalse(is_valid)
        self.assertGreater(len(flags), 0)
        
    def test_icd_validator(self):
        """Test ICD-10 code validation."""
        # Valid codes
        self.assertTrue(ICDOutputValidator.validate_code("J44.9"))
        self.assertTrue(ICDOutputValidator.validate_code("I10"))
        self.assertTrue(ICDOutputValidator.validate_code("E11.9"))
        
        # Invalid codes
        self.assertFalse(ICDOutputValidator.validate_code(""))
        self.assertFalse(ICDOutputValidator.validate_code("999.9"))
        self.assertFalse(ICDOutputValidator.validate_code("J44"))
        
    def test_icd_validator_filter(self):
        """Test filtering valid codes from a list."""
        codes = ["J44.9", "INVALID", "I10", "BAD_CODE", "E11.65"]
        valid = ICDOutputValidator.filter_valid(codes)
        
        self.assertEqual(valid, ["J44.9", "I10", "E11.65"])
        self.assertEqual(len(valid), 3)


class TestPipelineIntegration(unittest.TestCase):
    """Integration tests for the full pipeline."""
    
    def setUp(self):
        """Set up pipeline with mock data."""
        self.pipeline = ClinicalNLPPipeline(device='cpu')
        
        # Sample clinical notes
        self.sample_notes = [
            {
                'id': 'note_001',
                'text': 'Patient Mr. John Smith, 72, admitted with shortness of breath. History of COPD J44.9.'
            },
            {
                'id': 'note_002',
                'text': 'Discharge summary: Patient Jane Doe, MRN: 12345, treated for pneumonia. Discharged 15/03/2024.'
            },
            {
                'id': 'note_003',
                'text': 'Patient has no significant medical history. Vital signs stable.'
            }
        ]
        
    def test_process_single_note(self):
        """Test processing a single clinical note."""
        result = self.pipeline.process_note(
            self.sample_notes[0]['text'],
            note_id='test_001'
        )
        
        # Check result structure
        self.assertIn('deidentified_text', result)
        self.assertIn('phi_count', result)
        self.assertIn('processing_time_ms', result)
        self.assertIn('note_id', result)
        
        # Check PHI was removed
        self.assertNotIn('John Smith', result['deidentified_text'])
        
    def test_process_batch(self):
        """Test batch processing of multiple notes."""
        results = self.pipeline.process_batch(self.sample_notes)
        
        self.assertEqual(len(results), 3)
        
        # Check each result has required fields
        for result in results:
            self.assertIn('deidentified_text', result)
            self.assertIn('phi_count', result)
            
    def test_audit_logging(self):
        """Test audit trail is generated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / 'audit.json'
            
            # Process a note
            self.pipeline.process_note(
                self.sample_notes[0]['text'],
                note_id='audit_test'
            )
            
            # Export audit trail
            self.pipeline.export_audit_trail(str(audit_path))
            
            # Verify audit file was created
            self.assertTrue(audit_path.exists())
            
            # Verify content
            with open(audit_path) as f:
                audit_data = json.load(f)
                self.assertIsInstance(audit_data, list)
                self.assertGreater(len(audit_data), 0)
                
    def test_empty_note_handling(self):
        """Test handling of empty notes."""
        result = self.pipeline.process_note("", note_id='empty_test')
        
        self.assertEqual(result['deidentified_text'], "")
        self.assertEqual(result['phi_count'], 0)
        
    def test_none_note_handling(self):
        """Test handling of None input."""
        result = self.pipeline.process_note(None, note_id='none_test')  # type: ignore
        
        self.assertEqual(result['deidentified_text'], "")
        self.assertEqual(result['phi_count'], 0)


class TestMockTraining(unittest.TestCase):
    """Test the mock training functionality."""
    
    def setUp(self):
        """Set up mock trainer."""
        dummy_labels = MockICD10Trainer.create_dummy_labels()
        self.model = ICD10Predictor(num_labels=dummy_labels['num_labels'])
        self.model.id2label = dummy_labels['id2label']
        self.model.label2id = dummy_labels['label2id']
        self.trainer = MockICD10Trainer(self.model, device='cpu')
        
    def test_dummy_label_creation(self):
        """Test creation of dummy ICD-10 labels."""
        labels = MockICD10Trainer.create_dummy_labels()
        
        self.assertIn('id2label', labels)
        self.assertIn('label2id', labels)
        self.assertGreater(labels['num_labels'], 0)
        self.assertEqual(len(labels['id2label']), labels['num_labels'])
        
    def test_synthetic_data_generation(self):
        """Test generation of synthetic clinical data."""
        texts, labels = self.trainer.generate_synthetic_data(num_samples=10)
        
        self.assertEqual(len(texts), 10)
        self.assertEqual(labels.shape[0], 10)
        self.assertEqual(labels.shape[1], self.model.num_labels)
        
    def test_training_epoch(self):
        """Test a single training epoch."""
        texts, labels = self.trainer.generate_synthetic_data(num_samples=20)
        loss = self.trainer.train_epoch(texts, labels, batch_size=4)
        
        self.assertIsInstance(loss, float)
        self.assertGreaterEqual(loss, 0)
        
    def test_model_prediction(self):
        """Test model makes predictions."""
        # Quick training
        texts, _ = self.trainer.generate_synthetic_data(num_samples=10)
        self.trainer.train_epoch(texts, _, batch_size=5, learning_rate=1e-4)
        
        # Make predictions
        predictions = self.model.predict(
            ["Patient has COPD and shortness of breath."],
            top_k=3,
            threshold=0.1
        )
        
        self.assertEqual(len(predictions), 1)
        self.assertIn('predicted_codes', predictions[0])
        self.assertIn('confidences', predictions[0])
        
    def test_model_save_load(self):
        """Test saving and loading model."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save model
            self.model.save_model(tmpdir)
            
            # Verify files exist
            self.assertTrue((Path(tmpdir) / 'pytorch_model.bin').exists())
            self.assertTrue((Path(tmpdir) / 'label_mapping.json').exists())
            
            # Create new model and load
            new_model = ICD10Predictor(num_labels=1)
            new_model.load_model(tmpdir, device='cpu')
            
            # Verify loaded correctly
            self.assertEqual(new_model.num_labels, self.model.num_labels)
            self.assertEqual(new_model.id2label, self.model.id2label)


class TestAuditLogger(unittest.TestCase):
    """Test audit logging functionality."""
    
    def setUp(self):
        """Set up audit logger with temporary file."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temp_dir.name) / 'audit.jsonl'
        self.logger = AuditLogger(str(self.log_path))
        
    def tearDown(self):
        """Clean up temporary directory."""
        self.temp_dir.cleanup()
        
    def test_log_deidentification(self):
        """Test logging de-identification events."""
        self.logger.log_deidentification(
            note_id='test_001',
            phi_types=['PATIENT_NAME', 'DATE'],
            original_length=100,
            redacted_length=85
        )
        
        entries = self.logger.get_entries('DEIDENTIFICATION')
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['note_id'], 'test_001')
        self.assertEqual(entries[0]['phi_count_detected'], 2)
        
    def test_log_inference(self):
        """Test logging inference events."""
        self.logger.log_inference(
            note_id='test_001',
            predictions=['J44.9', 'I10'],
            confidences=[0.95, 0.87],
            processing_time_ms=150.5
        )
        
        entries = self.logger.get_entries('INFERENCE')
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(entries[0]['predictions']), 2)
        
    def test_log_error(self):
        """Test logging error events."""
        self.logger.log_error(
            note_id='test_001',
            error_type='PROCESSING_ERROR',
            message='Failed to tokenize text'
        )
        
        entries = self.logger.get_entries('ERROR')
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['error_type'], 'PROCESSING_ERROR')
        
    def test_log_system_event(self):
        """Test logging system events."""
        self.logger.log_system_event(
            event_type='SYSTEM_START',
            details={'version': '1.0.0', 'device': 'cpu'}
        )
        
        entries = self.logger.get_entries('SYSTEM_START')
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['version'], '1.0.0')
        
    def test_export_all(self):
        """Test exporting all entries."""
        # Add multiple entries
        self.logger.log_deidentification('test_001', [], 100, 100)
        self.logger.log_inference('test_001', ['J44.9'], [0.9], 100)
        
        # Export
        export_path = Path(self.temp_dir.name) / 'export.json'
        self.logger.export_all(str(export_path))
        
        self.assertTrue(export_path.exists())
        
        with open(export_path) as f:
            exported = json.load(f)
            self.assertEqual(len(exported), 2)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""
    
    def setUp(self):
        """Set up pipeline."""
        self.pipeline = ClinicalNLPPipeline(device='cpu')
        
    def test_very_long_note(self):
        """Test processing of very long clinical notes."""
        # Create a 10,000 character note
        long_note = "Patient has a history of " + "hypertension " * 2000
        
        result = self.pipeline.process_note(long_note, note_id='long_test')
        
        # Should still process without crashing
        self.assertIsNotNone(result['deidentified_text'])
        self.assertIsInstance(result['processing_time_ms'], float)
        
    def test_special_characters(self):
        """Test notes with special characters."""
        text = "Patient has fever (38.5°C) & cough. Diagnosis: J44.9/J10.1"
        result = self.pipeline.process_note(text, note_id='special_test')
        
        # Clinical codes should be preserved
        self.assertIn("J44.9", result['deidentified_text'])
        
    def test_non_english_characters(self):
        """Test handling of non-English characters."""
        text = "Patient présente une dyspnée et une toux. Antécédents de BPCO."
        result = self.pipeline.process_note(text, note_id='french_test')
        
        # Should handle unicode characters
        self.assertIsInstance(result['deidentified_text'], str)
        
    def test_numeric_only(self):
        """Test processing of numeric-only text."""
        text = "12345 67890 98765"
        result = self.pipeline.process_note(text, note_id='numeric_test')
        
        # Should not crash
        self.assertIsNotNone(result['deidentified_text'])
        
    def test_concurrent_processing(self):
        """Test that pipeline can handle multiple calls sequentially."""
        notes = ["Note 1: Patient John", "Note 2: Patient Jane", "Note 3: Patient Bob"]
        
        results = []
        for note in notes:
            result = self.pipeline.process_note(note)
            results.append(result)
            
        self.assertEqual(len(results), 3)
        
    def test_preserve_clinical_terms(self):
        """Test that clinical terminology is preserved."""
        text = "Diagnosis: COPD J44.9, Hypertension I10, Diabetes E11.9"
        result = self.pipeline.process_note(text, note_id='clinical_test')
        
        # Clinical codes should remain
        self.assertIn("J44.9", result['deidentified_text'])
        self.assertIn("I10", result['deidentified_text'])
        self.assertIn("E11.9", result['deidentified_text'])
        
    def test_pii_only_note(self):
        """Test note that contains only PII."""
        text = "John Smith, 0412345678, john@email.com, MRN: 12345"
        result = self.pipeline.process_note(text, note_id='pii_only_test')
        
        # All content should be redacted
        self.assertNotIn("John", result['deidentified_text'])
        self.assertNotIn("0412345678", result['deidentified_text'])
        self.assertNotIn("@", result['deidentified_text'])
        
        # Should have placeholders
        self.assertIn("[PATIENT_NAME_REDACTED]", result['deidentified_text'])


def run_tests():
    """Run all tests with verbose output."""
    # Create test loader
    loader = unittest.TestLoader()
    
    # Create test suite
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestPipelineComponents))
    suite.addTests(loader.loadTestsFromTestCase(TestPipelineIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestMockTraining))
    suite.addTests(loader.loadTestsFromTestCase(TestAuditLogger))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    
    if result.wasSuccessful():
        print("\n✅ All tests passed successfully!")
    else:
        print("\n❌ Some tests failed. See details above.")
        
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)