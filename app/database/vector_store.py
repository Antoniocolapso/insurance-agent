"""ChromaDB vector store with OpenAI embeddings, filled from our own claims data"""
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from app.utils.config import config
from app.utils.logger import logger

class PolicyVectorStore:
    """Manages a ChromaDB collection of policy, claim-history and repair-shop records"""
    
    def __init__(self):
        logger.info("Initializing ChromaDB vector store")
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=config.chroma_persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Use OpenAI embedding function
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
            api_key=config.openai_api_key,
            api_base=config.openai_base_url,
            model_name=config.embedding_model  # "text-embedding-3-small"
        )
        logger.info(f"Using OpenAI embedding model: {config.embedding_model}")
        
        # Get or create collection with embedding function
        self.collection = self.client.get_or_create_collection(
            name=config.chroma_collection_name,
            embedding_function=self.embedding_function,  # ChromaDB handles embeddings automatically
            metadata={"description": "Insurance policy, claim history and repair shop records"}
        )
        
        logger.info(f"ChromaDB collection '{config.chroma_collection_name}' ready")
        logger.info(f"Current document count: {self.collection.count()}")
    
    def load_data_chunks(self, data_dir: str) -> List[Dict[str, Any]]:
        """Turn every row of our three CSV files into one short sentence (a chunk)"""
        logger.info(f"Loading data from: {data_dir}")
        
        # file name -> how to write one row as a sentence
        templates = {
            "policies.csv": lambda r: (
                f"Policy {r['policy_id']} for policyholder {r['policyholder_id']}: "
                f"{r['coverage_type']} coverage on a {r['vehicle']}. "
                f"Deductible ${r['deductible']}. Coverage limit ${r['coverage_limit']}. "
                f"Started {r['start_date']}."
            ),
            "claim_history.csv": lambda r: (
                f"Past claim {r['claim_id']} by policyholder {r['policyholder_id']} "
                f"on {r['date']}: ${r['amount']}, status {r['status']}."
            ),
            "repair_shops.csv": lambda r: (
                f"Repair shop {r['shop_id']} {r['name']}: rating {r['rating']}, "
                f"verified {r['verified']}, complaints: {r['complaints'] or 'none'}."
            ),
        }
        
        chunks = []
        for file_name, to_sentence in templates.items():
            path = Path(data_dir) / file_name
            if not path.exists():
                logger.error(f"Data file not found: {path}")
                continue
            with open(path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    chunks.append({"text": to_sentence(row), "source": file_name})
        
        logger.info(f"Built {len(chunks)} chunks from CSV files")
        return chunks
    
    def populate_from_data(self, data_dir: Optional[str] = None):
        """Load our CSV data into the vector store"""
        data_dir = data_dir or config.data_dir
        
        # Check if already populated
        if self.collection.count() > 0:
            logger.info("Collection already populated. Skipping.")
            return
        
        chunks = self.load_data_chunks(data_dir)
        if not chunks:
            logger.warning("No chunks built from data folder")
            return
        
        logger.info("Adding chunks to vector store (embeddings generated automatically)")
        
        # ChromaDB automatically generates embeddings when we add documents
        self.collection.add(
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[{"source": c["source"]} for c in chunks],
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )
        
        logger.info(f"Successfully added {len(chunks)} chunks to vector store")
    
    def retrieve(self, query: str, top_k: int = 5) -> str:
        """Retrieve relevant records for a query"""
        logger.info(f"Retrieving records for query: {query[:100]}...")
        
        # ChromaDB automatically embeds the query using the same model
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        
        if not results['documents'] or not results['documents'][0]:
            logger.warning("No relevant records found")
            return ""
        
        retrieved_text = "\n\n".join(results['documents'][0])
        logger.info(f"Retrieved {len(results['documents'][0])} relevant chunks")
        
        return retrieved_text

# Global vector store instance
policy_store = PolicyVectorStore()
