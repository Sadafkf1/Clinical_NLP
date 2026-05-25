"""
Validation utilities for PHI detection and model output verification.
"""

import re
from typing import List, Tuple


class PHIValidator:
    """
    Post-deidentification validator to ensure no residual PHI remains.
    """
    
    # Patterns that should NOT appear in output
    UNSAFE_PATTERNS = [
        (r'\b\d{3}[-]\d{2}[-]\d{4}\b', 'SSN'),
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 'Email'),
        (r'\b(?:\+?61|0)[2-478](?:[ -]?\d){8}\b', 'Phone'),
        (r'\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+[A-Z][a-z]+\b', 'Name_Title'),
        (r'\b\d{4}[ -]?\d{5}[ -]?\d{1}\b', 'Medicare'),
        (r'\bMRN[:.]?\s*[A-Z0-9]{5,}\b', 'MRN', re.IGNORECASE),
    ]
    
    # Known safe patterns after redaction
    SAFE_PATTERNS = [
        r'^\[[A-Z_]+_REDACTED\]$',
        r'^\[[A-Z]+\]$',
        r'^\[AGE>89\]$',
        r'^\[POSTCODE\]$',
        r'^\[[A-Z]+_[a-f0-9]{16}\]$',  # Hashed identifiers
    ]
    
    @classmethod
    def validate(cls, text: str) -> Tuple[bool, List[str]]:
        """
        Validate that text contains no PHI.
        
        Returns:
            (is_valid, list_of_flags)
        """
        if not text:
            return True, []
            
        flags = []
        
        for pattern_info in cls.UNSAFE_PATTERNS:
            if len(pattern_info) == 2:
                pattern, label = pattern_info
                flags_to_add = re.IGNORECASE
            else:
                pattern, label, flags_to_add = pattern_info
                
            if re.search(pattern, text, flags_to_add):
                flags.append(f"Found {label} pattern: {pattern}")
                
        return len(flags) == 0, flags
    
    @classmethod
    def is_safe_redaction(cls, token: str) -> bool:
        """Check if a token is a safe redaction placeholder."""
        for pattern in cls.SAFE_PATTERNS:
            if re.match(pattern, token):
                return True
        return False


class ICDOutputValidator:
    """
    Validate ICD-10 code predictions against valid code ranges.
    """
    
    # Valid ICD-10-CM structure
    ICD10_PATTERN = re.compile(
        r'^[A-TV-Z][0-9][0-9A-Z]\.?[0-9A-Z]{0,4}$'
    )
    
    # Common valid categories
    VALID_CATEGORIES = {
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
        'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'
    }
    
    @classmethod
    def validate_code(cls, code: str) -> bool:
        """Check if a code matches ICD-10-CM format."""
        if not code:
            return False
        # Remove spaces and ensure uppercase
        code = code.strip().upper()
        # Check first character is valid
        if code and code[0] not in cls.VALID_CATEGORIES:
            return False
        return bool(cls.ICD10_PATTERN.match(code))
    
    @classmethod
    def filter_valid(cls, codes: List[str]) -> List[str]:
        """Return only valid ICD-10 codes from a list."""
        return [c for c in codes if cls.validate_code(c)]
    
    @classmethod
    def get_invalid(cls, codes: List[str]) -> List[str]:
        """Return invalid codes from a list."""
        return [c for c in codes if not cls.validate_code(c)]