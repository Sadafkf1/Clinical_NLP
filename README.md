# Clinical ICU NLP: ICD-10 Prediction from De-identified Clinical Notes

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![HuggingFace Transformers](https://img.shields.io/badge/Transformers-4.30+-yellow.svg)](https://huggingface.co/docs/transformers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A production-ready clinical NLP pipeline that extracts ICD-10 codes from unstructured ICU notes using Bio_ClinicalBERT, with privacy-preserving de-identification compliant with Australian Privacy Principles (APPs).

# 

## Project Structure

![Project Structure](project-structure.png)

## Features

- **De-identification**: Australian privacy law-compliant PHI removal (based on OAIC I-MED investigation findings)
- **ICD-10 Prediction**: Multi-label classification using fine-tuned Clinical BERT
- **Audit Logging**: Full traceability for compliance reporting
- **Modular Design**: Separation of concerns for maintainability
- **MIMIC-III Compatible**: Ready for credentialed access to ICU datasets

## Privacy Compliance

This pipeline implements measures aligned with the OAIC's 2025 I-MED investigation findings:

- Irreversible hashing of direct identifiers (SHA-256 with salt)
- Date shifting within allowable ranges (max 365 days)
- Aggregation of rare values (ages > 89)
- Contractual measures for data use agreements
- Full audit trail for accountability

The de-identified output is considered **not personal information** under the *Privacy Act 1988 (Cth)*, as confirmed by the OAIC.

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/clinical-icu-nlp.git
cd clinical-icu-nlp

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt