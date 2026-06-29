import os
from src.utils import logger

class DocumentParser:
    @staticmethod
    def read_file(file_path: str) -> str:
        """Reads raw text content from an input file safely."""
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"Missing input file at {file_path}")
            
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    @staticmethod
    def split_into_reel_chunks(text: str, delimiter: str = "\n\n") -> list:
        """
        Splits a large text file into smaller segments based on a delimiter.
        Each segment represents a single short video script/scene concept.
        """
        # Split and clean up whitespace anomalies
        raw_chunks = text.split(delimiter)
        clean_chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]
        
        logger.info(f"Successfully chunked document into {len(clean_chunks)} reel scene segment(s).")
        return clean_chunks