#!/usr/bin/env python3
"""
Demo script showing how to use the MockICD10Trainer.
This demonstrates the complete training pipeline without requiring MIMIC-III access.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.icd_predictor import ICD10Predictor, MockICD10Trainer


def main():
    print("=" * 70)
    print("Clinical NLP Pipeline - Training Demo")
    print("=" * 70)
    
    # Step 1: Create dummy label mapping
    print("\n1. Creating dummy ICD-10 label mapping...")
    dummy_labels = MockICD10Trainer.create_dummy_labels()
    print(f"   ✓ Created {dummy_labels['num_labels']} label classes")
    print(f"   ✓ Example codes: {list(dummy_labels['id2label'].values())[:5]}")
    
    # Step 2: Initialize model
    print("\n2. Initializing Clinical BERT model...")
    model = ICD10Predictor(num_labels=dummy_labels['num_labels'])
    model.id2label = dummy_labels['id2label']
    model.label2id = dummy_labels['label2id']
    print(f"   ✓ Model: {model.encoder.model_name}")
    print(f"   ✓ Hidden size: {model.encoder.hidden_size}")
    print(f"   ✓ Max length: {model.max_length}")
    
    # Step 3: Create trainer
    print("\n3. Setting up trainer...")
    trainer = MockICD10Trainer(model, device='cpu')
    print("   ✓ Trainer ready")
    
    # Step 4: Train the model
    print("\n4. Training model with synthetic data...")
    print("   (This will take 1-2 minutes on CPU)\n")
    history = trainer.train(
        num_epochs=2,  # Reduced for demo; use 3-5 for better results
        samples_per_epoch=80,
        batch_size=8,
        learning_rate=2e-5
    )
    
    # Step 5: Evaluate
    print("\n5. Evaluating model performance...")
    test_texts, test_labels = trainer.generate_synthetic_data(num_samples=30)
    metrics = trainer.evaluate(test_texts, test_labels)
    
    print(f"\n   📊 Evaluation Metrics:")
    print(f"   ┌─────────────────────────────────────┐")
    print(f"   │ Precision:  {metrics['precision']:.3f}                         │")
    print(f"   │ Recall:     {metrics['recall']:.3f}                         │")
    print(f"   │ F1 Score:   {metrics['f1']:.3f}                         │")
    print(f"   └─────────────────────────────────────┘")
    
    # Step 6: Save the model
    print("\n6. Saving trained model...")
    model.save_model("./saved_model_demo")
    print("   ✓ Model saved to ./saved_model_demo")
    
    # Step 7: Test inference
    print("\n7. Testing inference on sample notes...")
    sample_notes = [
        "Patient with COPD exacerbation, fever, and productive cough.",
        "Chest pain and elevated troponin, suspect acute MI.",
        "Type 2 diabetes with poor control, started on insulin."
    ]
    
    predictions = model.predict(sample_notes, top_k=3, threshold=0.3)
    
    print("\n   📝 Sample Predictions:")
    print("   " + "-" * 50)
    for i, pred in enumerate(predictions):
        print(f"   Note {i+1}: {sample_notes[i][:50]}...")
        print(f"   → Top codes: {', '.join(pred['predicted_codes'])}")
        print(f"   → Confidences: {', '.join([f'{c:.2f}' for c in pred['confidences']])}")
        print()
    
    print("=" * 70)
    print("✅ Demo completed successfully!")
    print("=" * 70)
    print("\n📌 Next steps for production:")
    print("   1. Apply for MIMIC-III access via PhysioNet")
    print("   2. Complete CITI 'Data or Specimens Only Research' training")
    print("   3. Replace synthetic data with real clinical notes")
    print("   4. Train with real labels for production use")
    print("   5. Validate on held-out test set before deployment")
    print("\n📚 Resources:")
    print("   - MIMIC-III: https://physionet.org/content/mimiciii/1.4/")
    print("   - PhysioNet Credentialing: https://physionet.org/settings/credentialing/")


if __name__ == "__main__":
    main()