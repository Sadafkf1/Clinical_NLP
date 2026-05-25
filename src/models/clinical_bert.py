"""
Clinical BERT wrapper for medical NLP tasks.
Uses Bio_ClinicalBERT from Alsentzer et al. (2019).
"""

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    PreTrainedTokenizer
)
from typing import List, Dict, Optional, Union
import logging

logger = logging.getLogger(__name__)


class ClinicalBERTEncoder(nn.Module):
    """
    Clinical BERT encoder for extracting contextual embeddings.
    
    Model: emilyalsentzer/Bio_ClinicalBERT
    - Pre-trained on MIMIC-III clinical notes
    - 12-layer, 768-hidden, 12-heads
    """
    
    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        max_length: int = 512,
        freeze_base: bool = False
    ):
        super().__init__()
        
        self.max_length = max_length
        self.model_name = model_name
        
        # Load pre-trained model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        
        if freeze_base:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        self.hidden_size = self.config.hidden_size
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through BERT.
        
        Args:
            input_ids: Tokenized input IDs
            attention_mask: Attention mask
            token_type_ids: Token type IDs (optional)
            
        Returns:
            Dict with 'last_hidden_state' and 'pooler_output'
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        return {
            'last_hidden_state': outputs.last_hidden_state,
            'pooler_output': outputs.pooler_output
        }
    
    def encode_texts(
        self,
        texts: List[str],
        return_attention_mask: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Encode clinical texts into contextual embeddings.
        
        Args:
            texts: List of clinical notes or snippets
            return_attention_mask: Whether to return attention mask
            
        Returns:
            Dict with 'embeddings' [batch_size, seq_len, hidden_size]
            and optionally 'attention_mask'
        """
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Move to same device as model
        device = next(self.bert.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        
        # Forward pass
        outputs = self.forward(encoded['input_ids'], encoded['attention_mask'])
        
        result = {'embeddings': outputs['last_hidden_state']}
        
        if return_attention_mask:
            result['attention_mask'] = encoded['attention_mask']
            
        return result
    
    def get_cls_embedding(self, texts: List[str]) -> torch.Tensor:
        """Extract [CLS] token embedding for classification."""
        outputs = self.encode_texts(texts)
        # [CLS] is the first token
        return outputs['embeddings'][:, 0, :]
    
    def to_device(self, device: torch.device):
        """Move model to specified device."""
        self.bert = self.bert.to(device)
        return self


class ClinicalNoteTokenizer:
    """
    Specialized tokenizer for clinical notes with sentence splitting.
    """
    
    def __init__(self, base_tokenizer: PreTrainedTokenizer, max_length: int = 512):
        self.tokenizer = base_tokenizer
        self.max_length = max_length
        
    def tokenize_with_spans(
        self,
        note: str,
        return_offsets: bool = True
    ) -> Dict:
        """
        Tokenize with character span tracking for downstream tasks.
        """
        encoding = self.tokenizer(
            note,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=return_offsets,
            return_tensors='pt'
        )
        
        result = {
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask']
        }
        
        if return_offsets and 'offset_mapping' in encoding:
            result['offset_mapping'] = encoding['offset_mapping']
            
        return result
    
    def split_into_chunks(self, text: str, overlap: int = 128) -> List[str]:
        """
        Split long clinical notes into overlapping chunks.
        
        Useful for notes exceeding the 512 token limit.
        """
        # Rough heuristic: 1 token ≈ 4 chars for English clinical text
        max_chars = self.max_length * 4
        chunks = []
        
        for i in range(0, len(text), max_chars - overlap):
            chunk = text[i:i + max_chars]
            if chunk:  # Only add non-empty chunks
                chunks.append(chunk)
            
        return chunks