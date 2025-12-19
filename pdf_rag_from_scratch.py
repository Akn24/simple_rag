"""
PDF RAG Chatbot - Built from Scratch (No Phidata)
This implements the same functionality as your phidata example
"""

import os
from typing import List, Optional
import psycopg2
from psycopg2.extras import execute_values, Json
from pgvector.psycopg2 import register_vector
import requests
from io import BytesIO
from pypdf import PdfReader
import openai
from dotenv import load_dotenv
import numpy as np
from datetime import datetime
import json

load_dotenv()

client = openai.OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# Database configuration
DB_CONFIG = {
    'host': 'localhost',
    'port': 5532,
    'database': 'ai',
    'user': 'ai',
    'password': 'ai'
}


class VectorStore:
    """Handles vector storage and similarity search using pgvector"""
    
    def __init__(self, table_name: str = "pdf_embeddings"):
        self.table_name = table_name
        self.conn = psycopg2.connect(**DB_CONFIG)
        register_vector(self.conn)
        self._setup_database()
    
    def _setup_database(self):
        """Create tables with pgvector extension"""
        with self.conn.cursor() as cur:
            # Enable pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # Create embeddings table
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    embedding vector(384),
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            
            # Create index for faster similarity search
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_idx 
                ON {self.table_name} 
                USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
            """)
            
            self.conn.commit()
    
    def add_documents(self, texts: List[str], metadatas: List[dict] = None):
        """Add documents with their embeddings"""
        if metadatas is None:
            metadatas = [{}] * len(texts)
        
        # Generate embeddings using Groq (or OpenAI-compatible endpoint)
        embeddings = self._get_embeddings(texts)
        
        # Insert into database
        with self.conn.cursor() as cur:
            data = [
                (text, embedding.tolist(), Json(metadata))  # Wrap metadata in Json()
                for text, embedding, metadata in zip(texts, embeddings, metadatas)
            ]
            
            execute_values(
                cur,
                f"""
                INSERT INTO {self.table_name} (content, embedding, metadata)
                VALUES %s
                """,
                data,
                template="(%s, %s::vector, %s)"
            )
            self.conn.commit()
    
    def similarity_search(self, query: str, k: int = 3) -> List[tuple]:
        """Search for similar documents"""
        query_embedding = self._get_embeddings([query])[0]
        
        with self.conn.cursor() as cur:
            cur.execute(f"""
                SELECT content, metadata, 
                    1 - (embedding <=> %s) as similarity
                FROM {self.table_name}
                ORDER BY embedding <=> %s
                LIMIT %s
            """, (query_embedding, query_embedding, k))
            
            return cur.fetchall()
    
    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using sentence-transformers"""
        from sentence_transformers import SentenceTransformer
        
        # Load embedding model (this will download on first run)
        if not hasattr(self, 'embedder'):
            print("Loading embedding model (first time only)...")
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Generate embeddings
        embeddings = self.embedder.encode(texts, show_progress_bar=True)
        return embeddings


class ConversationMemory:
    """Manages conversation history in PostgreSQL"""
    
    def __init__(self, table_name: str = "conversations"):
        self.table_name = table_name
        self.conn = psycopg2.connect(**DB_CONFIG)
        register_vector(self.conn)  # Register pgvector type!
        self._setup_database()
    
    def _setup_database(self):
        """Create conversation history table"""
        with self.conn.cursor() as cur:
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    id SERIAL PRIMARY KEY,
                    run_id VARCHAR(255) NOT NULL,
                    user_id VARCHAR(255) NOT NULL,
                    role VARCHAR(50) NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_run_id_idx 
                ON {self.table_name} (run_id);
            """)
            
            self.conn.commit()
    
    def add_message(self, run_id: str, user_id: str, role: str, content: str):
        """Add a message to conversation history"""
        with self.conn.cursor() as cur:
            cur.execute(f"""
                INSERT INTO {self.table_name} (run_id, user_id, role, content)
                VALUES (%s, %s, %s, %s)
            """, (run_id, user_id, role, content))
            self.conn.commit()
    
    def get_conversation(self, run_id: str) -> List[dict]:
        """Retrieve conversation history"""
        with self.conn.cursor() as cur:
            cur.execute(f"""
                SELECT role, content, created_at
                FROM {self.table_name}
                WHERE run_id = %s
                ORDER BY created_at ASC
            """, (run_id,))
            
            rows = cur.fetchall()
            return [
                {"role": row[0], "content": row[1], "timestamp": row[2]}
                for row in rows
            ]
    
    def get_all_run_ids(self, user_id: str) -> List[str]:
        """Get all conversation run IDs for a user"""
        with self.conn.cursor() as cur:
            cur.execute(f"""
                SELECT run_id
                FROM {self.table_name}
                WHERE user_id = %s
                GROUP BY run_id
                ORDER BY MAX(created_at) DESC
            """, (user_id,))
            
            return [row[0] for row in cur.fetchall()]


class PDFProcessor:
    """Handles PDF loading and chunking"""
    
    @staticmethod
    def load_from_url(url: str) -> str:
        """Download and extract text from PDF URL"""
        response = requests.get(url)
        pdf_file = BytesIO(response.content)
        
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n\n"
        
        return text
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += chunk_size - overlap
        
        return chunks


class RAGAssistant:
    """Main RAG Assistant class"""
    
    def __init__(
        self,
        vector_store: VectorStore,
        memory: ConversationMemory,
        model: str = "llama-3.1-8b-instant",
        user_id: str = "user",
        run_id: Optional[str] = None
    ):
        self.vector_store = vector_store
        self.memory = memory
        self.model = model
        self.user_id = user_id
        
        # Get or create run_id
        if run_id is None:
            existing_runs = memory.get_all_run_ids(user_id)
            if existing_runs:
                self.run_id = existing_runs[0]
                print(f"Continuing conversation: {self.run_id}")
            else:
                self.run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                print(f"Starting new conversation: {self.run_id}")
        else:
            self.run_id = run_id
    
    def query(self, question: str) -> str:
        """Process a question with RAG"""
        
        # 1. Retrieve relevant context from vector store
        relevant_docs = self.vector_store.similarity_search(question, k=3)
        context = "\n\n".join([doc[0] for doc in relevant_docs])

        print(f"\n🔍 DEBUG - Retrieved {len(relevant_docs)} chunks")
        for i, doc in enumerate(relevant_docs, 1):
            print(f"Chunk {i} similarity: {doc[2]:.4f}")
            print(f"Content preview: {doc[0][:100]}...\n")
        
        # 2. Get conversation history
        history = self.memory.get_conversation(self.run_id)
        messages = [{"role": msg["role"], "content": msg["content"]} for msg in history]
        
        # 3. Build prompt with context
        system_prompt = f"""You are a helpful assistant. Use the following context to answer questions.
If you don't know the answer based on the context, say so.

Context:
{context}
"""
        
        # 4. Add current question
        messages.insert(0, {"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": question})
        
        # 5. Call LLM
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1000
        )
        
        answer = response.choices[0].message.content
        
        # 6. Save to memory
        self.memory.add_message(self.run_id, self.user_id, "user", question)
        self.memory.add_message(self.run_id, self.user_id, "assistant", answer)
        
        return answer
    
    def chat(self):
        """Interactive chat loop"""
        print("\n🤖 RAG Assistant Ready! (Type 'quit' to exit)\n")
        
        while True:
            try:
                question = input("You: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not question:
                    continue
                
                answer = self.query(question)
                print(f"\nAssistant: {answer}\n")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break


def main():
    """Main function to set up and run the assistant"""
    
    # 1. Initialize components
    vector_store = VectorStore()
    memory = ConversationMemory()
    
    # 2. Load PDF (only do this once!)
    pdf_url = "https://phi-public.s3.amazonaws.com/recipes/ThaiRecipes.pdf"
    
    print("Loading PDF...")
    text = PDFProcessor.load_from_url(pdf_url)
    
    print("Chunking text...")
    chunks = PDFProcessor.chunk_text(text)
    
    print(f"Adding {len(chunks)} chunks to vector store...")
    vector_store.add_documents(
        chunks,
        [{"source": pdf_url, "chunk_id": i} for i in range(len(chunks))]
    )
    
    print("Vector store ready!")
    
    # 3. Create assistant
    assistant = RAGAssistant(
        vector_store=vector_store,
        memory=memory,
        user_id="user"
    )
    
    # 4. Start chat
    assistant.chat()


if __name__ == "__main__":
    main()