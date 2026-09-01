# Compliance Documentation: Clinical ICU NLP Pipeline

**Version**: 1.0  
**Last Updated**: May 2026  
**Jurisdiction**: Commonwealth of Australia  
**Applicable Laws**: Privacy Act 1988 (Cth), Australian Privacy Principles (APPs)

---

## 1. Executive Summary

This document outlines the compliance framework for the Clinical ICU NLP Pipeline, a system that processes de-identified clinical notes for ICD-10 code extraction. The system has been designed to meet the requirements established by the **Office of the Australian Information Commissioner (OAIC)** following the *I-MED Radiology Network Pty Ltd* investigation (August 2025).

**Key Determination from I-MED Investigation (OAIC, 2025):**
- De-identified health information is **not personal information** under the Privacy Act 1988 (Cth)
- However, de-identification must be **genuine and irreversible**
- Organisations must implement **multiple layers of protection** (technical, contractual, governance)

---

## 2. Legal Framework

### 2.1 Applicable Legislation

| Legislation | Relevance |
|-------------|-----------|
| **Privacy Act 1988 (Cth)** | Governs handling of personal information, including health information |
| **Australian Privacy Principles (APPs)** | 13 principles regulating collection, use, disclosure of personal information |
| **My Health Records Act 2012 (Cth)** | Specific requirements for nationally-managed health records |
| **Health Records Act 2001 (Vic)** | Victorian-specific health privacy (if operating in Victoria) |
| **HRIP Act 2002 (NSW)** | NSW-specific health privacy |

### 2.2 Key Definitions

| Term | Legal Definition (Privacy Act s.6) |
|------|-------------------------------------|
| **Personal Information** | Information or opinion about an identified individual, or an individual who is reasonably identifiable |
| **Health Information** | Personal information about health, disability, or health services provided |
| **De-identified Information** | Information that no longer identifies an individual and is not reasonably identifiable |
| **APP Entity** | Organisation or agency covered by the Privacy Act |

### 2.3 OAIC Guidance References

This system implements guidance from the following OAIC publications:

1. *De-identification and the Privacy Act* (OAIC, 2024)
2. *Guide to health privacy* (OAIC, 2023)
3. *I-MED Radiology Network investigation report* (OAIC, August 2025) — **Critical reference**

---

## 3. De-identification Methodology

### 3.1 Technical Measures Implemented

Based on the OAIC's "multi-layer protection" requirement from the I-MED case:

| Layer | Implementation | Compliance Reference |
|-------|---------------|----------------------|
| **Direct Identifier Removal** | Regex-based detection of: • Patient names • MRNs (state-specific formats) • Medicare numbers (format: [2-6]\d{3} \d{5} \d) • IHI (Individual Healthcare Identifier) • DVA numbers | APP 6 - Use or disclosure of personal information |
| **Irreversible Hashing** | SHA-256 with per-deployment salt for MRNs and Medicare numbers | APP 6 - Use or disclosure |
| **Date Shifting** | Random shift ±365 days, preserving relative order | I-MED requirement for temporal de-identification |
| ** Age Aggregation** | Ages > 89 aggregated to "[AGE>89]" | APP 6 - Use or disclosure ISOS (Information Security Online Support) guidelines |
| **Geographic Redaction** | • Suburbs (postcodes) redacted when linked to specific locations • Postcodes with < 1,000 population automatically suppressed | APP 6 - Re-identification risk |
| **Free Text Clinical Notes** | NLP-based detection of: • Clinical narrative identifiers • Unstructured text PHI • State-specific health service names | APP 11 - Security safeguards

### 3.2 Identifiers Removed (APP 6 Compliance)

The following direct identifiers are automatically detected and removed:

-  Patient names (with and without titles)
-  Dates (admission, discharge, birth, procedure)
-  Phone numbers (Australian format)
-  Email addresses
-  Medical Record Numbers (MRN)
-  Medicare numbers
-  Street addresses
-  Ages over 89 (aggregated)
-  Postcodes (context-dependent)

### 3.3 De-identification Validation

```python
# Example of validation check performed on all output
from src.utils.validators import PHIValidator

is_valid, flags = PHIValidator.validate(deidentified_text)
assert is_valid, f"Residual PHI detected: {flags}"