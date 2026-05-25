"""
ICD-10 code prediction using Clinical BERT fine-tuning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ICD10Predictor(nn.Module):
    """
    Multi-label classifier for ICD-10 code prediction from clinical notes.
    
    Architecture:
    - Clinical BERT encoder
    - Dropout for regularization
    - Linear classification head
    """
    
    def __init__(
        self,
        num_labels: int,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        dropout_rate: float = 0.1,
        max_length: int = 512
    ):
        super().__init__()
        
        from src.models.clinical_bert import ClinicalBERTEncoder
        
        self.encoder = ClinicalBERTEncoder(model_name, max_length)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.encoder.hidden_size, num_labels)
        self.num_labels = num_labels
        self.max_length = max_length
        
        # Initialize label mapping
        self.id2label: Dict[int, str] = {}
        self.label2id: Dict[str, int] = {}
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training or inference.
        
        Args:
            input_ids: Tokenized input IDs
            attention_mask: Attention mask
            labels: Optional ground truth labels for loss computation
            
        Returns:
            Dict with 'logits' and optionally 'loss'
        """
        # Get BERT outputs
        outputs = self.encoder.forward(input_ids, attention_mask)
        cls_embedding = outputs['last_hidden_state'][:, 0, :]
        
        # Classification head
        cls_embedding = self.dropout(cls_embedding)
        logits = self.classifier(cls_embedding)
        
        result: Dict[str, torch.Tensor] = {'logits': logits}
        
        if labels is not None:
            # Binary cross-entropy for multi-label classification
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
            result['loss'] = loss
            
        return result
    
    @torch.no_grad()
    def predict(
        self,
        texts: List[str],
        top_k: int = 5,
        threshold: float = 0.3,
        device: str = 'cpu'
    ) -> List[Dict[str, Any]]:
        """
        Predict ICD-10 codes for a batch of clinical texts.
        
        Args:
            texts: List of clinical notes
            top_k: Number of top predictions to return
            threshold: Minimum confidence for including predictions
            device: 'cpu' or 'cuda'
            
        Returns:
            List of dicts with 'codes', 'confidences', 'note_index'
        """
        self.eval()
        self.to(device)
        
        tokenizer = self.encoder.tokenizer
        
        # Tokenize
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        encoded = {k: v.to(device) for k, v in encoded.items()}
        
        outputs = self.forward(encoded['input_ids'], encoded['attention_mask'])
        probs = torch.sigmoid(outputs['logits']).cpu().numpy()
        
        results = []
        for i, prob_row in enumerate(probs):
            # Get indices sorted by probability descending
            sorted_indices = np.argsort(prob_row)[::-1]
            
            codes = []
            confidences = []
            
            for idx in sorted_indices:
                if len(codes) >= top_k:
                    break
                conf = float(prob_row[idx])
                if conf >= threshold:
                    code = self.id2label.get(idx, f"CODE_{idx}")
                    codes.append(code)
                    confidences.append(conf)
            
            results.append({
                'note_index': i,
                'text_preview': texts[i][:200] + "..." if len(texts[i]) > 200 else texts[i],
                'predicted_codes': codes,
                'confidences': confidences,
                'top_k_used': min(top_k, len(codes))
            })
            
        return results
    
    def save_model(self, path: str) -> None:
        """Save model weights and label mapping."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model state
        torch.save(self.state_dict(), path / 'pytorch_model.bin')
        
        # Save config
        with open(path / 'label_mapping.json', 'w') as f:
            json.dump({
                'id2label': {str(k): v for k, v in self.id2label.items()},
                'label2id': self.label2id,
                'num_labels': self.num_labels,
                'model_name': self.encoder.model_name,
                'max_length': self.max_length
            }, f, indent=2)
            
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str, device: str = 'cpu') -> None:
        """Load model weights and label mapping."""
        path = Path(path)
        
        with open(path / 'label_mapping.json', 'r') as f:
            config = json.load(f)
            
        # Convert string keys back to int
        self.id2label = {int(k): v for k, v in config['id2label'].items()}
        self.label2id = config['label2id']
        self.num_labels = config['num_labels']
        
        # Re-initialize classifier with correct size
        self.classifier = nn.Linear(self.encoder.hidden_size, self.num_labels)
        
        # Load weights
        state_dict = torch.load(path / 'pytorch_model.bin', map_location=device)
        self.load_state_dict(state_dict)
        self.to(device)
        
        logger.info(f"Model loaded from {path}")


class MockICD10Trainer:
    """
    Simplified trainer for demonstration and development.
    
    This trainer uses synthetic data to demonstrate the training pipeline
    without requiring credentialed MIMIC-III access.
    """
    
    def __init__(self, model: ICD10Predictor, device: str = 'cpu'):
        """
        Initialize trainer.
        
        Args:
            model: ICD10Predictor instance
            device: 'cpu' or 'cuda'
        """
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        
    def generate_synthetic_data(
        self, 
        num_samples: int = 100,
        seed: int = 42
    ) -> Tuple[List[str], torch.Tensor]:
        """
        Generate synthetic clinical notes with corresponding ICD-10 labels.
        
        Args:
            num_samples: Number of synthetic notes to generate
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of (list of text notes, tensor of labels)
        """
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Common clinical presentations with associated ICD-10 codes
        templates = [
            {
                'text': "Patient presents with shortness of breath, wheezing, and productive cough. History of COPD.",
                'codes': ['J44.9', 'J44.1']
            },
            {
                'text': "Chest pain radiating to left arm with diaphoresis. Elevated troponin. ECG shows ST elevation.",
                'codes': ['I21.9', 'I10']
            },
            {
                'text': "Fever, productive cough with green sputum. CXR shows right lower lobe consolidation.",
                'codes': ['J15.9', 'R50.9']
            },
            {
                'text': "Type 2 diabetic with poor glycemic control. HbA1c 9.2%. Prescribed metformin.",
                'codes': ['E11.9', 'E11.65']
            },
            {
                'text': "Atrial fibrillation with rapid ventricular response. Rate controlled with metoprolol.",
                'codes': ['I48.91', 'I47.1']
            },
            {
                'text': "Acute kidney injury stage 2 with creatinine 2.5. Urine output decreased. Likely prerenal.",
                'codes': ['N17.9', 'N17.0']
            },
            {
                'text': "Heart failure exacerbation with bilateral crackles and peripheral edema. EF 35%.",
                'codes': ['I50.9', 'I50.23']
            },
            {
                'text': "Asthma exacerbation with wheezing. Peak flow 60% of personal best. Responded to nebulizers.",
                'codes': ['J45.909', 'J45.901']
            },
            {
                'text': "GERD symptoms with retrosternal burning after meals. Failed lifestyle modifications.",
                'codes': ['K21.9', 'K21.0']
            },
            {
                'text': "UTI symptoms: dysuria, frequency, suprapubic tenderness. Urinalysis positive for nitrites.",
                'codes': ['N39.0', 'R30.0']
            }
        ]
        
        # Create label mapping if not exists
        if not self.model.label2id:
            dummy = self.create_dummy_labels()
            self.model.id2label = dummy['id2label']
            self.model.label2id = dummy['label2id']
            self.model.num_labels = len(self.model.id2label)
            # Reinitialize classifier
            from src.models.clinical_bert import ClinicalBERTEncoder
            temp_encoder = ClinicalBERTEncoder(self.model.encoder.model_name, self.model.max_length)
            self.model.classifier = nn.Linear(temp_encoder.hidden_size, self.model.num_labels).to(self.device)
        
        texts = []
        labels_list = []
        label2id = self.model.label2id
        
        for i in range(num_samples):
            # Select template (with repetition for larger datasets)
            template = templates[i % len(templates)]
            texts.append(template['text'])
            
            # Create label vector
            label_vector = torch.zeros(self.model.num_labels)
            for code in template['codes']:
                if code in label2id:
                    label_vector[label2id[code]] = 1.0
            
            labels_list.append(label_vector)
        
        labels_tensor = torch.stack(labels_list)
        
        print(f"Generated {num_samples} synthetic clinical notes")
        print(f"Label space size: {self.model.num_labels}")
        
        return texts, labels_tensor
    
    def train_epoch(
        self,
        texts: List[str],
        labels: torch.Tensor,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        optimizer: Optional[torch.optim.Optimizer] = None
    ) -> float:
        """
        Train for one epoch.
        
        Args:
            texts: List of clinical notes
            labels: Tensor of labels [num_samples, num_classes]
            batch_size: Training batch size
            learning_rate: Learning rate (used if optimizer not provided)
            optimizer: Optional pre-configured optimizer
            
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        
        if optimizer is None:
            optimizer = torch.optim.AdamW(
                self.model.parameters(), 
                lr=learning_rate
            )
        
        tokenizer = self.model.encoder.tokenizer
        total_loss = 0.0
        num_batches = 0
        
        # Create batches
        num_samples = len(texts)
        indices = np.random.permutation(num_samples)
        
        for i in range(0, num_samples, batch_size):
            batch_indices = indices[i:i+batch_size]
            batch_texts = [texts[idx] for idx in batch_indices]
            batch_labels = labels[batch_indices].to(self.device)
            
            # Tokenize
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.model.max_length,
                return_tensors='pt'
            )
            
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(input_ids, attention_mask, batch_labels)
            loss = outputs['loss']
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if num_batches % 10 == 0:
                print(f"  Batch {num_batches}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        return avg_loss
    
    def train(
        self,
        num_epochs: int = 3,
        samples_per_epoch: int = 100,
        batch_size: int = 8,
        learning_rate: float = 2e-5
    ) -> Dict[str, List[float]]:
        """
        Complete training loop with synthetic data.
        
        Args:
            num_epochs: Number of training epochs
            samples_per_epoch: Synthetic samples to generate per epoch
            batch_size: Training batch size
            learning_rate: Learning rate
            
        Returns:
            Dictionary with training history
        """
        print("=" * 60)
        print("Starting Mock Training with Synthetic Data")
        print("=" * 60)
        print(f"Epochs: {num_epochs}")
        print(f"Samples per epoch: {samples_per_epoch}")
        print(f"Batch size: {batch_size}")
        print(f"Learning rate: {learning_rate}")
        print(f"Device: {self.device}")
        print("-" * 60)
        
        history: Dict[str, List[float]] = {'losses': []}
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Generate synthetic data for this epoch
            texts, labels = self.generate_synthetic_data(
                num_samples=samples_per_epoch,
                seed=42 + epoch
            )
            
            # Train epoch
            avg_loss = self.train_epoch(
                texts,
                labels,
                batch_size=batch_size,
                learning_rate=learning_rate
            )
            
            history['losses'].append(avg_loss)
            print(f"  Epoch {epoch + 1} completed. Avg Loss: {avg_loss:.4f}")
        
        print("\n" + "=" * 60)
        print("Training Complete!")
        print(f"Final average loss: {history['losses'][-1]:.4f}")
        print("=" * 60)
        
        return history
    
    @staticmethod
    def create_dummy_labels() -> Dict[str, Any]:
        """
        Create a comprehensive dummy ICD-10 label mapping for testing.
        
        Returns:
            Dictionary with id2label and label2id mappings
        """
        label_list = [
            "J44.9",    # COPD, unspecified
            "J44.1",    # COPD with exacerbation
            "I10",      # Essential hypertension
            "I21.9",    # Acute myocardial infarction, unspecified
            "I48.91",   # Atrial fibrillation
            "I50.9",    # Heart failure, unspecified
            "I50.23",   # Acute on chronic heart failure
            "E11.9",    # Type 2 diabetes without complications
            "E11.65",   # Type 2 diabetes with hyperglycemia
            "J15.9",    # Pneumonia, unspecified
            "R50.9",    # Fever, unspecified
            "N17.9",    # Acute kidney failure, unspecified
            "N17.0",    # Acute kidney failure with tubular necrosis
            "J45.909",  # Asthma, unspecified
            "J45.901",  # Asthma with exacerbation
            "K21.9",    # GERD without esophagitis
            "K21.0",    # GERD with esophagitis
            "N39.0",    # Urinary tract infection
            "R30.0",    # Dysuria
            "I47.1",    # Supraventricular tachycardia
        ]
        
        id2label = {idx: code for idx, code in enumerate(label_list)}
        label2id = {code: idx for idx, code in enumerate(label_list)}
        
        return {
            'id2label': id2label,
            'label2id': label2id,
            'num_labels': len(label_list)
        }
    
    @torch.no_grad()
    def evaluate(
        self,
        texts: List[str],
        true_labels: torch.Tensor,
        threshold: float = 0.3
    ) -> Dict[str, float]:
        """
        Evaluate model performance on synthetic data.
        
        Args:
            texts: List of clinical notes
            true_labels: Ground truth labels
            threshold: Classification threshold
            
        Returns:
            Dictionary with precision, recall, f1 metrics
        """
        self.model.eval()
        
        # Get predictions
        predictions = self.model.predict(texts, top_k=10, threshold=threshold, device=str(self.device))
        
        # Convert predictions to label vectors
        pred_vectors = []
        for pred in predictions:
            vec = torch.zeros(self.model.num_labels)
            for code in pred['predicted_codes']:
                if code in self.model.label2id:
                    vec[self.model.label2id[code]] = 1.0
            pred_vectors.append(vec)
        
        if not pred_vectors:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'true_positives': 0, 'false_positives': 0, 'false_negatives': 0}
        
        pred_tensor = torch.stack(pred_vectors)
        
        # Calculate metrics
        tp = ((pred_tensor == 1) & (true_labels == 1)).sum().float()
        fp = ((pred_tensor == 1) & (true_labels == 0)).sum().float()
        fn = ((pred_tensor == 0) & (true_labels == 1)).sum().float()
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        return {
            'precision': precision.item(),
            'recall': recall.item(),
            'f1': f1.item(),
            'true_positives': tp.item(),
            'false_positives': fp.item(),
            'false_negatives': fn.item()
        }