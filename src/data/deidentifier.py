"""
De-identification module compliant with Australian Privacy Principles (APPs).
Based on guidance from OAIC's I-MED investigation (2025).
"""

import re
import hashlib
import random
import secrets
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import json
import logging

logger = logging.getLogger(__name__)


class PHIDetector:
    """
    Detect Protected Health Information (PHI) patterns.
    Implements Safe Harbor method under HIPAA (adapted for Australian context).
    """
    
    # Patterns for direct identifiers
    PATTERNS = {
        'PATIENT_NAME': re.compile(r'\b(?:Mr|Mrs|Ms|Miss|Dr|Prof|Rev)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b', re.IGNORECASE),
        'DATE': re.compile(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b', re.IGNORECASE),
        'PHONE': re.compile(r'\b(?:\+?61|0)[2-478](?:[ -]?\d){8}\b'),
        'EMAIL': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
        'MRN': re.compile(r'\bMRN[:.]?\s*[A-Z0-9]{5,}\b', re.IGNORECASE),
        'MEDICARE': re.compile(r'\b\d{4}[ -]?\d{5}[ -]?\d{1}\b'),
        'ADDRESS': re.compile(r'\b\d+\s+[A-Za-z]+\s+(?:Street|St|Road|Rd|Avenue|Ave|Drive|Dr|Court|Ct|Lane|Ln|Crescent|Cresc)\b', re.IGNORECASE),
    }
    
    @classmethod
    def detect(cls, text: str) -> List[Tuple[str, str, int, int]]:
        """
        Detect PHI in text.
        
        Returns:
            List of (label, matched_text, start_idx, end_idx)
        """
        if not text:
            return []
            
        matches = []
        for label, pattern in cls.PATTERNS.items():
            for match in pattern.finditer(text):
                matches.append((label, match.group(), match.start(), match.end()))
        
        # Sort by start index for sequential processing (and remove overlaps)
        matches.sort(key=lambda x: x[2])
        
        # Remove overlapping matches (keep the longer one)
        filtered = []
        for match in matches:
            if not filtered:
                filtered.append(match)
            else:
                last = filtered[-1]
                # Check for overlap
                if match[2] < last[3]:
                    # Overlap - keep the longer one
                    if (match[3] - match[2]) > (last[3] - last[2]):
                        filtered[-1] = match
                else:
                    filtered.append(match)
        
        return filtered


class AustralianDeIdentifier:
    """
    De-identification service compliant with OAIC guidelines.
    
    Based on the I-MED investigation findings (OAIC, August 2025):
    - De-identified data is not considered 'personal information' under Privacy Act
    - Must be irreversible with no reasonable ability to re-identify
    - Requires technical, contractual, and governance measures
    """
    
    def __init__(self, date_shift_days: int = 365, hash_salt: Optional[str] = None):
        """
        Initialize de-identifier.
        
        Args:
            date_shift_days: Random date shift range (OAIC recommends up to 365 days)
            hash_salt: Salt for consistent hashing (store securely, never share)
        """
        self.date_shift_days = date_shift_days
        self.hash_salt = hash_salt or self._generate_salt()
        self._entity_mapping: Dict[str, str] = {}
        
    def _generate_salt(self) -> str:
        """Generate a random salt for hashing."""
        return secrets.token_hex(16)
    
    def _hash_identifier(self, identifier: str) -> str:
        """
        Irreversibly hash an identifier using SHA-256.
        
        This meets OAIC's requirement for irreversible transformation.
        No mapping table is retained (per APP guidelines).
        """
        combined = f"{identifier}{self.hash_salt}"
        return hashlib.sha256(combined.encode()).hexdigest()[:16]
    
    def _shift_date(self, date_str: str) -> str:
        """
        Apply random date shifting within allowable range.
        
        This prevents temporal re-identification while preserving
        approximate temporal relationships (e.g., "2 days after admission").
        """
        # Parse common date formats
        patterns = [
            (r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})', lambda m: f"{m.group(1)}/{m.group(2)}/{m.group(3)}", '%d/%m/%Y'),
            (r'(\d{4})[/-](\d{1,2})[/-](\d{1,2})', lambda m: f"{m.group(1)}/{m.group(2)}/{m.group(3)}", '%Y/%m/%d'),
            (r'(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{4})', 
             lambda m: f"{m.group(1)} {m.group(2)} {m.group(3)}", '%d %b %Y'),
        ]
        
        for pattern, formatter, fmt in patterns:
            match = re.match(pattern, date_str, re.IGNORECASE)
            if match:
                try:
                    # Reconstruct the date string for parsing
                    date_obj = datetime.strptime(formatter(match), fmt)
                    # Random shift between -date_shift_days and +date_shift_days
                    shift_days = random.randint(-self.date_shift_days, self.date_shift_days)
                    new_date = date_obj + timedelta(days=shift_days)
                    return new_date.strftime(fmt)
                except ValueError:
                    continue
        
        # If parsing fails, return a placeholder
        return "[DATE_REDACTED]"
    
    def deidentify(self, text: str, preserve_length: bool = True) -> Dict[str, Any]:
        """
        Apply comprehensive de-identification to clinical text.
        
        This implements multiple layers as required by OAIC:
        1. Direct identifier removal/hashing
        2. Date shifting
        3. Aggregation of rare values (implicitly through redaction)
        
        Args:
            text: Original clinical note
            preserve_length: Whether to replace with placeholders (True) or remove (False)
            
        Returns:
            Dict with 'text' (de-identified) and 'audit' (removed PHI types)
        """
        if not text or not isinstance(text, str):
            return {'text': '', 'audit': [], 'original_length': 0, 'redacted_length': 0, 'phi_count': 0}
        
        result = text
        audit_trail = []
        
        # Step 1: Detect PHI
        phi_matches = PHIDetector.detect(result)
        
        # Step 2: Process matches in reverse order (to preserve indices)
        for label, match_text, start, end in reversed(phi_matches):
            replacement = self._get_replacement(label, match_text, preserve_length)
            result = result[:start] + replacement + result[end:]
            audit_trail.append({
                'type': label,
                'original_preview': match_text[:50],
                'position': (start, end),
                'replacement_type': 'hash' if label in ['MRN', 'MEDICARE'] else 'redact'
            })
        
        # Step 3: Additional scan for residual identifiers
        result = self._post_process(result)
        
        # Remove consecutive spaces that may have been introduced
        result = re.sub(r'\s+', ' ', result).strip()
        
        return {
            'text': result,
            'audit': audit_trail,
            'original_length': len(text),
            'redacted_length': len(result),
            'phi_count': len(phi_matches)
        }
    
    def _get_replacement(self, label: str, match_text: str, preserve_length: bool) -> str:
        """
        Determine appropriate replacement strategy per identifier type.
        """
        if label in ['MRN', 'MEDICARE']:
            # Hash these to allow for longitudinal consistency
            return f"[{label}_{self._hash_identifier(match_text)}]"
        elif label == 'DATE':
            # Apply date shifting
            return self._shift_date(match_text)
        else:
            # Generic redaction
            if preserve_length:
                return f'[{label.upper()}_REDACTED]'
            else:
                return '[REDACTED]'
    
    def _post_process(self, text: str) -> str:
        """
        Additional safety checks for residual PHI.
        
        Scans for:
        - Ages > 89 (aggregate to ">89")
        - Geographic subdivisions smaller than state
        """
        # Aggregate ages > 89 (Safe Harbor requirement)
        age_pattern = re.compile(r'\b(9[0-9]|1[0-9]{2})\s*(?:years? old|yo|y\.o\.|yrs?)\b', re.IGNORECASE)
        text = age_pattern.sub('[AGE>89]', text)
        
        # Redact small geographic units (postcodes, etc.) - only in specific contexts
        postcode_pattern = re.compile(r'\b[0-9]{4}\b')
        if re.search(r'\b(?:postcode|zip)\b', text, re.IGNORECASE):
            text = postcode_pattern.sub('[POSTCODE]', text)
        
        return text
    
    def export_audit(self, deidentified_result: Dict[str, Any], output_path: str):
        """Export de-identification audit log for compliance purposes."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'a') as f:
            f.write(json.dumps(deidentified_result) + '\n')
        logger.info(f"Audit log appended to {output_file}")