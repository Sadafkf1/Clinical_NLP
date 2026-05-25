"""
End-to-end processing pipeline for clinical notes.
Orchestrates de-identification, encoding, and ICD prediction.
"""

import torch
from typing import List, Dict, Optional, Any
from pathlib import Path
import json
import logging
from datetime import datetime

from src.data.deidentifier import AustralianDeIdentifier
from src.models.icd_predictor import ICD10Predictor

logger = logging.getLogger(__name__)


class ClinicalNLPPipeline:
    """
    Complete NLP pipeline for clinical note processing.
    
    Flow: Raw Clinical Note → De-identified → BERT Embeddings → ICD-10 Codes
    
    Privacy-first design: De-identification occurs before any NLP processing.
    """
    
    def __init__(
        self,
        deidentifier: Optional[AustralianDeIdentifier] = None,
        icd_predictor: Optional[ICD10Predictor] = None,
        device: str = 'cpu'
    ):
        """
        Initialize pipeline with components.
        
        Args:
            deidentifier: De-identification service (creates default if None)
            icd_predictor: ICD-10 predictor (requires trained model)
            device: Computation device
        """
        self.deidentifier = deidentifier or AustralianDeIdentifier()
        self.icd_predictor = icd_predictor
        self.device = torch.device(device)
        self.audit_log: List[Dict[str, Any]] = []
        
        # Move predictor to device if exists
        if self.icd_predictor:
            self.icd_predictor.to(self.device)
        
    def process_note(
        self,
        note_text: str,
        note_id: Optional[str] = None,
        predict_icd: bool = True
    ) -> Dict[str, Any]:
        """
        Process a single clinical note through the full pipeline.
        
        Args:
            note_text: Raw clinical note text
            note_id: Optional identifier for audit tracking
            predict_icd: Whether to run ICD prediction
            
        Returns:
            Dictionary containing:
            - deidentified_text: Cleaned, PHI-free text
            - phi_audit: List of redacted PHI types
            - icd_predictions: Top-K ICD-10 codes (if predict_icd=True)
            - metadata: Processing metadata
        """
        start_time = datetime.now()
        
        # Step 1: De-identify (always first)
        deidentified_result = self.deidentifier.deidentify(note_text)
        clean_text = deidentified_result['text']
        
        result: Dict[str, Any] = {
            'note_id': note_id,
            'deidentified_text': clean_text,
            'phi_audit': deidentified_result['audit'],
            'phi_count': deidentified_result['phi_count'],
            'processing_time_ms': None,
            'icd_predictions': None
        }
        
        # Step 2: ICD prediction (optional)
        if predict_icd and self.icd_predictor:
            icd_results = self.icd_predictor.predict(
                [clean_text],
                top_k=5,
                threshold=0.3,
                device=str(self.device)
            )
            result['icd_predictions'] = icd_results[0] if icd_results else None
        
        result['processing_time_ms'] = (
            datetime.now() - start_time
        ).total_seconds() * 1000
        
        # Log to audit trail
        self.audit_log.append({
            'timestamp': datetime.now().isoformat(),
            'note_id': note_id,
            'phi_redacted': deidentified_result['phi_count'],
            'processing_time_ms': result['processing_time_ms']
        })
        
        return result
    
    def process_batch(
        self,
        notes: List[Dict[str, str]],
        batch_size: int = 8
    ) -> List[Dict[str, Any]]:
        """
        Process a batch of clinical notes.
        
        Args:
            notes: List of dicts with 'id' and 'text' keys
            batch_size: Batch size for ICD prediction
            
        Returns:
            List of processed note results
        """
        results = []
        
        for i in range(0, len(notes), batch_size):
            batch = notes[i:i + batch_size]
            
            for note in batch:
                result = self.process_note(
                    note['text'],
                    note_id=note.get('id'),
                    predict_icd=True
                )
                results.append(result)
                
        return results
    
    def export_audit_trail(self, output_path: str) -> None:
        """Export complete audit trail for compliance reporting."""
        audit_file = Path(output_path)
        audit_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(audit_file, 'w') as f:
            json.dump(self.audit_log, f, indent=2)
            
        logger.info(f"Audit trail exported to {output_path}")
    
    @classmethod
    def from_config(cls, config: Dict[str, Any], device: str = 'cpu') -> 'ClinicalNLPPipeline':
        """
        Create pipeline from configuration dictionary.
        
        Expected config structure:
        {
            'deidentification': {...},
            'model': {...},
            'icd10': {...}
        }
        """
        deidentifier = AustralianDeIdentifier(
            date_shift_days=config.get('deidentification', {}).get('date_shift_days', 365)
        )
        
        # Load pre-trained ICD predictor if available
        icd_predictor = None
        model_path = config.get('model', {}).get('saved_model_path')
        
        if model_path and Path(model_path).exists():
            # Need to load with proper num_labels first
            # For now, create placeholder
            icd_predictor = ICD10Predictor(
                num_labels=1,  # Will be overwritten on load
                model_name=config.get('model', {}).get('clinical_bert_name', 'emilyalsentzer/Bio_ClinicalBERT')
            )
            icd_predictor.load_model(model_path, device)
            
        return cls(
            deidentifier=deidentifier,
            icd_predictor=icd_predictor,
            device=device
        )