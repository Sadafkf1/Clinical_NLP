#!/usr/bin/env python3
"""
Command-line interface for running clinical NLP inference.
"""

import argparse
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.processor import ClinicalNLPPipeline
from src.data.deidentifier import AustralianDeIdentifier
from src.utils.logger import AuditLogger
from src.utils.validators import PHIValidator


def main():
    parser = argparse.ArgumentParser(
        description="Clinical NLP Pipeline for ICD-10 prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single text file
  python scripts/run_inference.py -i sample.txt -o results.json
  
  # Process JSON batch
  python scripts/run_inference.py -i notes.json -o predictions.json --device cuda
  
  # De-identification only (no ICD prediction)
  python scripts/run_inference.py -i sensitive_note.txt --no-icd
        """
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input file (JSON or text) or direct text string"
    )
    parser.add_argument(
        "--output", "-o",
        default="output.json",
        help="Output file for predictions (default: output.json)"
    )
    parser.add_argument(
        "--audit-log",
        default="logs/audit.jsonl",
        help="Audit log file path (default: logs/audit.jsonl)"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Computation device (default: cpu)"
    )
    parser.add_argument(
        "--no-icd",
        action="store_true",
        help="Skip ICD prediction (de-identification only)"
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to pre-trained ICD predictor model"
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    if args.model_path and Path(args.model_path).exists():
        # Load pre-trained model
        from src.models.icd_predictor import ICD10Predictor
        predictor = ICD10Predictor(num_labels=1)  # Will be overwritten on load
        predictor.load_model(args.model_path, args.device)
        pipeline = ClinicalNLPPipeline(
            deidentifier=AustralianDeIdentifier(),
            icd_predictor=predictor,
            device=args.device
        )
    else:
        pipeline = ClinicalNLPPipeline(
            deidentifier=AustralianDeIdentifier(),
            device=args.device
        )
    
    audit_logger = AuditLogger(args.audit_log)
    audit_logger.log_system_event("SYSTEM_START", {
        "input_file": args.input,
        "device": args.device,
        "icd_enabled": not args.no_icd
    })
    
    # Read input
    input_path = Path(args.input)
    if input_path.exists():
        with open(input_path, 'r', encoding='utf-8') as f:
            if input_path.suffix == '.json':
                data = json.load(f)
                if isinstance(data, list):
                    notes = [{'id': d.get('id', str(i)), 'text': d['text']} 
                            for i, d in enumerate(data)]
                else:
                    notes = [{'id': data.get('id', '0'), 'text': data['text']}]
            else:
                # Assume text file
                text = f.read()
                notes = [{'id': input_path.stem, 'text': text}]
    else:
        # Treat as direct text input
        notes = [{'id': 'inline_input', 'text': args.input}]
    
    print(f"\n{'='*60}")
    print(f"Clinical NLP Pipeline")
    print(f"{'='*60}")
    print(f"Notes to process: {len(notes)}")
    print(f"Device: {args.device}")
    print(f"ICD Prediction: {'Disabled' if args.no_icd else 'Enabled'}")
    print(f"{'='*60}\n")
    
    # Process
    results = []
    for idx, note in enumerate(notes, 1):
        note_id = note.get('id', f'note_{idx}')
        print(f"[{idx}/{len(notes)}] Processing note: {note_id}")
        
        try:
            result = pipeline.process_note(
                note['text'],
                note_id=note_id,
                predict_icd=not args.no_icd
            )
            
            # Validate
            is_valid, flags = PHIValidator.validate(result['deidentified_text'])
            if not is_valid:
                print(f"  ⚠ Warning: Validation flags: {flags[:3]}...")
                
            # Log to audit
            if result['phi_count'] > 0:
                phi_types = list(set([p['type'] for p in result['phi_audit']]))
                audit_logger.log_deidentification(
                    note_id,
                    phi_types,
                    len(note['text']),
                    len(result['deidentified_text'])
                )
            
            results.append(result)
            
            # Print summary
            print(f"  ✓ PHI removed: {result['phi_count']}")
            if result.get('icd_predictions') and result['icd_predictions'].get('predicted_codes'):
                preds = result['icd_predictions']
                codes_str = ", ".join(preds['predicted_codes'][:3])
                print(f"  ✓ Top predictions: {codes_str}")
            print()
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            audit_logger.log_error(note_id, "PROCESSING_ERROR", str(e))
            results.append({
                'note_id': note_id,
                'error': str(e),
                'deidentified_text': None
            })
    
    # Save output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    audit_logger.log_system_event("SYSTEM_COMPLETE", {
        "output_file": str(output_path),
        "notes_processed": len(notes),
        "successful": sum(1 for r in results if 'error' not in r)
    })
    
    print(f"{'='*60}")
    print(f"Results saved to {args.output}")
    print(f"Audit log saved to {args.audit_log}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()