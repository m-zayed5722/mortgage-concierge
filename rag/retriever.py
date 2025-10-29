"""
RAG Retriever - Retrieval Augmented Generation system
Handles document indexing, embedding, and retrieval for property/mortgage knowledge
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Document with text and metadata."""
    text: str
    metadata: Dict[str, Any]
    score: Optional[float] = None


class RAGRetriever:
    """
    RAG system for retrieving relevant mortgage and property information.
    Uses ChromaDB for vector storage and sentence-transformers for embeddings.
    """
    
    def __init__(self):
        """Initialize vector store and embedding model."""
        # Initialize ChromaDB
        self.client = chromadb.Client(Settings(
            persist_directory=settings.chroma_persist_dir,
            anonymized_telemetry=False
        ))
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(settings.embedding_model)
        
        # Get or create collections
        self.collections = {
            "mortgage_info": self._get_or_create_collection("mortgage_info"),
            "property_info": self._get_or_create_collection("property_info"),
            "faq": self._get_or_create_collection("faq")
        }
        
        logger.info("RAG Retriever initialized")
    
    def _get_or_create_collection(self, name: str):
        """Get or create a ChromaDB collection."""
        try:
            return self.client.get_collection(name)
        except:
            return self.client.create_collection(
                name=name,
                metadata={"description": f"Collection for {name}"}
            )
    
    async def retrieve(
        self,
        query: str,
        k: int = 3,
        filters: Optional[Dict[str, Any]] = None,
        collection_name: Optional[str] = None
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            filters: Metadata filters
            collection_name: Specific collection to search (or all)
        
        Returns:
            List of relevant documents with scores
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode(query).tolist()
            
            results = []
            
            # Search in specified collection or all collections
            collections_to_search = (
                [self.collections[collection_name]] if collection_name
                else self.collections.values()
            )
            
            for collection in collections_to_search:
                search_results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=k,
                    where=filters if filters else None
                )
                
                # Parse results
                if search_results["documents"]:
                    for i, doc_text in enumerate(search_results["documents"][0]):
                        metadata = search_results["metadatas"][0][i] if search_results["metadatas"] else {}
                        distance = search_results["distances"][0][i] if search_results["distances"] else None
                        
                        results.append(Document(
                            text=doc_text,
                            metadata=metadata,
                            score=1 - distance if distance else None  # Convert distance to similarity
                        ))
            
            # Sort by score and return top k
            results.sort(key=lambda x: x.score if x.score else 0, reverse=True)
            return results[:k]
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            return []
    
    async def add_documents(
        self,
        documents: List[Dict[str, Any]],
        collection_name: str = "mortgage_info"
    ):
        """
        Add documents to the vector store.
        
        Args:
            documents: List of dicts with 'text' and 'metadata' keys
            collection_name: Target collection
        """
        try:
            collection = self.collections.get(collection_name)
            if not collection:
                raise ValueError(f"Collection {collection_name} not found")
            
            texts = [doc["text"] for doc in documents]
            metadatas = [doc.get("metadata", {}) for doc in documents]
            ids = [f"{collection_name}_{i}" for i in range(len(documents))]
            
            # Generate embeddings
            embeddings = self.embedding_model.encode(texts).tolist()
            
            # Add to collection
            collection.add(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Added {len(documents)} documents to {collection_name}")
            
        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            raise
    
    async def initialize_knowledge_base(self):
        """
        Initialize the knowledge base with sample mortgage and property data.
        Call this during setup to populate the vector store.
        """
        # Sample mortgage information
        mortgage_docs = [
            {
                "text": "Conventional loans typically require a down payment of at least 3-20%. With less than 20% down, you'll need to pay PMI (Private Mortgage Insurance).",
                "metadata": {"category": "conventional_loan", "topic": "down_payment"}
            },
            {
                "text": "FHA loans are government-backed mortgages that require as little as 3.5% down payment. They're ideal for first-time homebuyers with lower credit scores.",
                "metadata": {"category": "fha_loan", "topic": "down_payment"}
            },
            {
                "text": "VA loans are available to veterans and active military. They offer 0% down payment and no PMI requirement.",
                "metadata": {"category": "va_loan", "topic": "down_payment"}
            },
            {
                "text": "Interest rates vary based on credit score, loan type, and market conditions. A higher credit score typically means lower interest rates.",
                "metadata": {"category": "general", "topic": "interest_rates"}
            },
            {
                "text": "Closing costs typically range from 2-5% of the home's purchase price and include appraisal fees, title insurance, and loan origination fees.",
                "metadata": {"category": "general", "topic": "closing_costs"}
            }
        ]
        
        # Sample property information
        property_docs = [
            {
                "text": "When evaluating a property, check for foundation issues, roof condition, plumbing, electrical systems, and HVAC functionality.",
                "metadata": {"category": "inspection", "topic": "home_inspection"}
            },
            {
                "text": "Location factors include school district quality, crime rates, proximity to amenities, and future development plans in the area.",
                "metadata": {"category": "location", "topic": "neighborhood"}
            }
        ]
        
        # Sample FAQs
        faq_docs = [
            {
                "text": "Q: How much house can I afford? A: A general rule is that your monthly housing payment shouldn't exceed 28% of your gross monthly income.",
                "metadata": {"category": "affordability", "topic": "budget"}
            },
            {
                "text": "Q: What credit score do I need? A: Minimum 580 for FHA loans, 620+ for conventional loans. Higher scores get better rates.",
                "metadata": {"category": "requirements", "topic": "credit_score"}
            }
        ]
        
        # Add documents to respective collections
        await self.add_documents(mortgage_docs, "mortgage_info")
        await self.add_documents(property_docs, "property_info")
        await self.add_documents(faq_docs, "faq")
        
        logger.info("Knowledge base initialized with sample data")
