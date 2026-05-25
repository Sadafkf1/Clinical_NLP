"""
Audit logging for compliance with Australian privacy requirements.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import threading


class AuditLogger:
    """
    Structured audit logger for compliance reporting.
    
    Under Australian Privacy Principles, you must maintain records of:
    - What data was processed
    - What transformations were applied
    - When processing occurred
    - Who/what system performed processing
    """
    
    def __init__(self, log_path: str, system_name: str = "ClinicalNLP"):
        self.log_path = Path(log_path)
        self.system_name = system_name
        self._lock = threading.Lock()
        
        # Ensure log directory exists
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Configure file handler
        self._setup_file_handler()
        self._entries: List[Dict[str, Any]] = []
        
    def _setup_file_handler(self) -> None:
        """Set up JSON-formatted file logging."""
        # Remove any existing handlers
        logger_name = f"audit_{self.system_name}"
        self.logger = logging.getLogger(logger_name)
        
        # Clear existing handlers
        if self.logger.handlers:
            self.logger.handlers.clear()
            
        self.logger.setLevel(logging.INFO)
        
        # File handler
        file_handler = logging.FileHandler(self.log_path)
        file_handler.setFormatter(logging.Formatter('%(message)s'))
        self.logger.addHandler(file_handler)
        
        # Also keep in memory for batch export
        self._entries = []
        
    def log_deidentification(
        self,
        note_id: str,
        phi_types: List[str],
        original_length: int,
        redacted_length: int
    ) -> None:
        """Log de-identification event."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'event_type': 'DEIDENTIFICATION',
            'system': self.system_name,
            'note_id': note_id,
            'phi_types_found': phi_types,
            'original_length': original_length,
            'redacted_length': redacted_length,
            'redaction_ratio': redacted_length / original_length if original_length > 0 else 0
        }
        self._entries.append(entry)
        self.logger.info(json.dumps(entry))
    
    def log_inference(
        self,
        note_id: str,
        predictions: List[str],
        confidences: List[float],
        processing_time_ms: float
    ) -> None:
        """Log model inference event."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'event_type': 'INFERENCE',
            'system': self.system_name,
            'note_id': note_id,
            'predictions': [
                {'code': code, 'confidence': conf}
                for code, conf in zip(predictions, confidences)
            ],
            'processing_time_ms': processing_time_ms
        }
        self._entries.append(entry)
        self.logger.info(json.dumps(entry))
    
    def log_error(self, note_id: str, error_type: str, message: str) -> None:
        """Log error events for audit trail."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'event_type': 'ERROR',
            'system': self.system_name,
            'note_id': note_id,
            'error_type': error_type,
            'message': message
        }
        self._entries.append(entry)
        self.logger.info(json.dumps(entry))
    
    def log_system_event(self, event_type: str, details: Dict[str, Any]) -> None:
        """Log system-level events (startup, shutdown, config changes)."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'event_type': event_type,
            'system': self.system_name,
            **details
        }
        self._entries.append(entry)
        self.logger.info(json.dumps(entry))
    
    def get_entries(self, event_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all logged entries, optionally filtered by event type."""
        if event_type:
            return [e for e in self._entries if e.get('event_type') == event_type]
        return self._entries.copy()
    
    def export_all(self, output_path: Optional[str] = None) -> None:
        """Export all in-memory entries to a JSON file."""
        export_path = Path(output_path) if output_path else self.log_path.with_suffix('.full.json')
        export_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(export_path, 'w') as f:
            json.dump(self._entries, f, indent=2)
            
        self.logger.info(f"Exported {len(self._entries)} audit entries to {export_path}")
    
    def clear(self) -> None:
        """Clear in-memory entries (does not affect file log)."""
        self._entries.clear()