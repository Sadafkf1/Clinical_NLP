"""Configuration loader for the clinical NLP pipeline."""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class Config:
    """Configuration manager for the pipeline."""
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path: Path to config.yaml file. If None, looks in default locations.
        """
        if config_path is None:
            config_path = self._find_config()
        
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load()
    
    def _find_config(self) -> Path:
        """Find config.yaml in default locations."""
        possible_paths = [
            Path("config.yaml"),
            Path("../config.yaml"),
            Path(__file__).parent.parent.parent / "config.yaml",
        ]
        
        for path in possible_paths:
            if path.exists():
                return path
        
        raise FileNotFoundError(
            "config.yaml not found. Please ensure config.yaml is in the project root."
        )
    
    def load(self) -> None:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as f:
                self._config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {self.config_path}")
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-notation key.
        
        Examples:
            config.get("model.clinical_bert_name")
            config.get("deidentification.date_shift_days")
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    @property
    def model_name(self) -> str:
        """Get clinical BERT model name."""
        return self.get("model.clinical_bert_name", "emilyalsentzer/Bio_ClinicalBERT")
    
    @property
    def max_length(self) -> int:
        """Get max token length."""
        return self.get("model.max_length", 512)
    
    @property
    def date_shift_days(self) -> int:
        """Get date shift range."""
        return self.get("deidentification.date_shift_days", 365)
    
    @property
    def icd_top_k(self) -> int:
        """Get ICD-10 top K predictions."""
        return self.get("icd10.top_k", 5)
    
    def to_dict(self) -> Dict[str, Any]:
        """Return full configuration as dictionary."""
        return self._config.copy()


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Convenience function to load configuration.
    
    Args:
        config_path: Optional path to config file
        
    Returns:
        Config object
    """
    if config_path:
        return Config(Path(config_path))
    return Config()