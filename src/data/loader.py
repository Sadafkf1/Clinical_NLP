"""
MIMIC-III clinical note loader.
Requires credentialed access to PhysioNet and signed DUA.
"""

import os
import pandas as pd
from typing import Optional, Dict, List, Generator, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class MIMICNoteLoader:
    """
    Loader for MIMIC-III discharge summaries and clinical notes.
    
    Data Use Agreement (DUA) requirements:
    - Do not attempt to re-identify patients
    - Do not share raw data
    - Use only for approved research
    - Comply with PhysioNet credentialing terms
    """
    
    def __init__(
        self,
        data_path: Optional[str] = None,
        connection_string: Optional[str] = None
    ):
        """
        Initialize loader either from CSV files or PostgreSQL.
        
        Args:
            data_path: Path to extracted CSV files (alternative to DB)
            connection_string: PostgreSQL connection string for direct DB access
        """
        self.data_path = Path(data_path) if data_path else None
        self.connection_string = connection_string
        self.notes_df: Optional[pd.DataFrame] = None
        
    def load_notes(
        self,
        note_category: str = "Discharge summary",
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Load clinical notes from MIMIC-III.
        
        Args:
            note_category: Type of note (Discharge summary, Radiology, etc.)
            limit: Maximum number of notes to load (for development)
            
        Returns:
            DataFrame with columns: ROW_ID, SUBJECT_ID, HADM_ID, TEXT, CATEGORY
        """
        if self.connection_string:
            self.notes_df = self._load_from_postgres(note_category, limit)
        elif self.data_path:
            self.notes_df = self._load_from_csv(note_category, limit)
        else:
            raise ValueError(
                "Must provide either data_path or connection_string. "
                "Access MIMIC-III via: https://mimic.mit.edu/docs/gettingstarted/"
            )
            
        logger.info(f"Loaded {len(self.notes_df)} notes from MIMIC-III")
        return self.notes_df
    
    def _load_from_postgres(self, category: str, limit: Optional[int]) -> pd.DataFrame:
        """Load using PostgreSQL connection (recommended for full dataset)."""
        try:
            import psycopg2
        except ImportError:
            raise ImportError(
                "psycopg2 is required for PostgreSQL connection. "
                "Install with: pip install psycopg2-binary"
            )
        
        conn = psycopg2.connect(self.connection_string)
        
        query = f"""
            SELECT row_id, subject_id, hadm_id, text, category
            FROM noteevents
            WHERE category = '{category}'
            ORDER BY row_id
        """
        if limit:
            query += f" LIMIT {limit}"
            
        return pd.read_sql(query, conn)
    
    def _load_from_csv(self, category: str, limit: Optional[int]) -> pd.DataFrame:
        """Load from CSV files (for smaller subsets)."""
        notes_file = self.data_path / "NOTEEVENTS.csv"
        
        if not notes_file.exists():
            raise FileNotFoundError(
                f"NOTEEVENTS.csv not found in {self.data_path}. "
                "Please download from PhysioNet after credentialing.\n"
                "See: https://physionet.org/content/mimiciii/1.4/"
            )
        
        # Read in chunks for memory efficiency
        chunks = []
        rows_read = 0
        
        # Handle different column naming conventions
        try:
            first_chunk = pd.read_csv(notes_file, nrows=1)
            col_map = self._get_column_mapping(first_chunk.columns.tolist())
        except Exception as e:
            logger.error(f"Failed to read CSV: {e}")
            raise
        
        for chunk in pd.read_csv(notes_file, chunksize=10000):
            # Rename columns to standard format
            chunk = chunk.rename(columns=col_map)
            
            # Filter by category (case-insensitive)
            if 'CATEGORY' in chunk.columns:
                mask = chunk['CATEGORY'].str.lower() == category.lower()
                filtered = chunk[mask]
            else:
                filtered = chunk
            
            chunks.append(filtered)
            rows_read += len(chunk)
            
            if limit and rows_read >= limit:
                break
                
        if not chunks:
            return pd.DataFrame()
            
        df = pd.concat(chunks, ignore_index=True)
        
        if limit and len(df) > limit:
            df = df.head(limit)
            
        # Ensure TEXT column exists
        if 'TEXT' not in df.columns:
            raise ValueError("CSV file missing TEXT column. Check MIMIC-III schema.")
            
        return df
    
    def _get_column_mapping(self, columns: List[str]) -> Dict[str, str]:
        """Map CSV column names to standard names."""
        mapping = {}
        for col in columns:
            col_upper = col.upper()
            if col_upper in ['ROW_ID', 'ROWID']:
                mapping[col] = 'ROW_ID'
            elif col_upper in ['SUBJECT_ID', 'SUBJECTID']:
                mapping[col] = 'SUBJECT_ID'
            elif col_upper in ['HADM_ID', 'HADMID']:
                mapping[col] = 'HADM_ID'
            elif col_upper in ['TEXT', 'CHARTTEXT', 'NOTETEXT']:
                mapping[col] = 'TEXT'
            elif col_upper == 'CATEGORY':
                mapping[col] = 'CATEGORY'
        return mapping
    
    def get_notes_generator(self, batch_size: int = 32) -> Generator[Tuple[List[int], List[int], List[str]], None, None]:
        """
        Generator for streaming notes to avoid memory issues.
        
        Yields:
            Batches of (subject_ids, hadm_ids, texts)
        """
        if self.notes_df is None:
            raise ValueError("Call load_notes() first")
            
        for i in range(0, len(self.notes_df), batch_size):
            batch = self.notes_df.iloc[i:i+batch_size]
            yield (
                batch['SUBJECT_ID'].tolist(),
                batch['HADM_ID'].tolist() if 'HADM_ID' in batch.columns else [None] * len(batch),
                batch['TEXT'].tolist()
            )
    
    def get_sample_notes(self, n: int = 5) -> List[Dict]:
        """
        Get sample notes for testing.
        
        Args:
            n: Number of sample notes to return
            
        Returns:
            List of dicts with 'id' and 'text' keys
        """
        if self.notes_df is None:
            raise ValueError("Call load_notes() first")
        
        samples = []
        for idx, row in self.notes_df.head(n).iterrows():
            samples.append({
                'id': str(row.get('ROW_ID', idx)),
                'text': row['TEXT'][:1000] if len(row['TEXT']) > 1000 else row['TEXT']
            })
        return samples