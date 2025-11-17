"""
Semantic Search Engine for Twitter API Documentation
Kautilya ML Talent Challenge - Task 1
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from dataclasses import dataclass, asdict
import requests
import re

# Use sentence-transformers for embeddings
try:
    from sentence_transformers import SentenceTransformer
    import faiss
except ImportError:
    print("Installing required packages...")
    os.system("pip install sentence-transformers faiss-cpu gitpython")
    from sentence_transformers import SentenceTransformer
    import faiss

import git


@dataclass
class DocumentChunk:
    """Represents a chunk of documentation"""
    content: str
    source: str
    endpoint: str
    method: str
    category: str
    metadata: Dict


class TwitterAPIDocProcessor:
    """Process Twitter API Postman documentation"""
    
    def __init__(self, repo_path: str = "./postman-twitter-api"):
        self.repo_path = Path(repo_path)
        self.chunks: List[DocumentChunk] = []
        
    def clone_or_update_repo(self):
        """Clone the Twitter API Postman repo"""
        if not self.repo_path.exists():
            print(f"Cloning repository to {self.repo_path}...")
            git.Repo.clone_from(
                "https://github.com/xdevplatform/postman-twitter-api",
                self.repo_path
            )
        else:
            print(f"Repository already exists at {self.repo_path}")
    
    def load_postman_collection(self) -> Dict:
        """Load Postman collection JSON"""
        collection_files = list(self.repo_path.glob("**/*.postman_collection.json"))
        
        if not collection_files:
            raise FileNotFoundError("No Postman collection found")
        
        # Load the main collection
        collection_path = collection_files[0]
        print(f"Loading collection: {collection_path}")
        
        with open(collection_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def extract_text_from_description(self, desc) -> str:
        """Extract text from description (can be string or rich format)"""
        if isinstance(desc, str):
            return desc
        elif isinstance(desc, dict) and 'content' in desc:
            return desc['content']
        return ""
    
    def chunk_endpoint(self, item: Dict, parent_path: str = "") -> List[DocumentChunk]:
        """Intelligently chunk an endpoint's documentation"""
        chunks = []
        
        # Handle nested items (folders)
        if 'item' in item:
            folder_name = item.get('name', '')
            new_path = f"{parent_path}/{folder_name}" if parent_path else folder_name
            
            for sub_item in item['item']:
                chunks.extend(self.chunk_endpoint(sub_item, new_path))
            return chunks
        
        # Process actual request
        if 'request' not in item:
            return chunks
        
        request = item['request']
        name = item.get('name', 'Unknown')
        method = request.get('method', 'GET')
        
        # Extract URL
        url_data = request.get('url', {})
        if isinstance(url_data, str):
            url = url_data
        else:
            raw_url = url_data.get('raw', '')
            url = raw_url
        
        # Extract endpoint path
        endpoint = re.sub(r'https?://[^/]+', '', url)
        
        # Main description chunk
        description = self.extract_text_from_description(
            item.get('request', {}).get('description', '')
        )
        
        if description:
            chunks.append(DocumentChunk(
                content=f"Endpoint: {name}\nMethod: {method}\nPath: {endpoint}\n\n{description}",
                source="description",
                endpoint=endpoint,
                method=method,
                category=parent_path,
                metadata={
                    'name': name,
                    'url': url,
                    'type': 'endpoint_description'
                }
            ))
        
        # Query parameters chunk
        query_params = url_data.get('query', []) if isinstance(url_data, dict) else []
        if query_params:
            param_text = f"Endpoint: {name}\nQuery Parameters:\n"
            for param in query_params:
                param_name = param.get('key', '')
                param_desc = param.get('description', '')
                param_text += f"- {param_name}: {param_desc}\n"
            
            chunks.append(DocumentChunk(
                content=param_text,
                source="query_parameters",
                endpoint=endpoint,
                method=method,
                category=parent_path,
                metadata={
                    'name': name,
                    'url': url,
                    'type': 'query_parameters'
                }
            ))
        
        # Request body chunk
        body = request.get('body', {})
        if body and body.get('mode') == 'raw':
            raw_body = body.get('raw', '')
            if raw_body:
                chunks.append(DocumentChunk(
                    content=f"Endpoint: {name}\nRequest Body Example:\n{raw_body}",
                    source="request_body",
                    endpoint=endpoint,
                    method=method,
                    category=parent_path,
                    metadata={
                        'name': name,
                        'url': url,
                        'type': 'request_body'
                    }
                ))
        
        # Response examples chunk
        responses = item.get('response', [])
        for idx, response in enumerate(responses):
            response_name = response.get('name', f'Response {idx}')
            response_body = response.get('body', '')
            
            if response_body:
                chunks.append(DocumentChunk(
                    content=f"Endpoint: {name}\nResponse Example ({response_name}):\n{response_body[:1000]}",
                    source="response",
                    endpoint=endpoint,
                    method=method,
                    category=parent_path,
                    metadata={
                        'name': name,
                        'url': url,
                        'type': 'response_example',
                        'response_name': response_name
                    }
                ))
        
        return chunks
    
    def process_collection(self):
        """Process entire Postman collection"""
        collection = self.load_postman_collection()
        
        # Extract info
        info = collection.get('info', {})
        collection_name = info.get('name', 'Twitter API')
        collection_desc = self.extract_text_from_description(info.get('description', ''))
        
        # Add collection-level chunk
        if collection_desc:
            self.chunks.append(DocumentChunk(
                content=f"Collection: {collection_name}\n\n{collection_desc}",
                source="collection",
                endpoint="",
                method="",
                category="root",
                metadata={'type': 'collection_overview'}
            ))
        
        # Process all items
        items = collection.get('item', [])
        for item in items:
            self.chunks.extend(self.chunk_endpoint(item))
        
        print(f"Extracted {len(self.chunks)} documentation chunks")


class SemanticSearchEngine:
    """Semantic search using sentence transformers and FAISS"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        print(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks: List[DocumentChunk] = []
        
    def build_index(self, chunks: List[DocumentChunk]):
        """Build FAISS index from chunks"""
        self.chunks = chunks
        
        print("Generating embeddings...")
        texts = [chunk.content for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Normalize embeddings for cosine similarity
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product = cosine similarity for normalized vectors
        self.index.add(embeddings.astype('float32'))
        
        print(f"Index built with {len(chunks)} chunks")
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """Search for relevant chunks"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Encode query
        query_embedding = self.model.encode([query])
        query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            results.append((self.chunks[idx], float(score)))
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Semantic Search on Twitter API Documentation')
    parser.add_argument('--query', type=str, required=True, help='Search query')
    parser.add_argument('--top_k', type=int, default=5, help='Number of results to return')
    parser.add_argument('--rebuild', action='store_true', help='Rebuild index from scratch')
    
    args = parser.parse_args()
    
    # Initialize
    processor = TwitterAPIDocProcessor()
    search_engine = SemanticSearchEngine()
    
    cache_file = Path("twitter_api_index.npz")
    chunks_file = Path("twitter_api_chunks.json")
    
    # Check if we need to rebuild
    if args.rebuild or not cache_file.exists() or not chunks_file.exists():
        # Clone/update repo
        processor.clone_or_update_repo()
        
        # Process documentation
        processor.process_collection()
        
        # Build index
        search_engine.build_index(processor.chunks)
        
        # Save index and chunks
        print("Saving index and chunks...")
        faiss.write_index(search_engine.index, str(cache_file))
        with open(chunks_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(chunk) for chunk in processor.chunks], f, indent=2)
    else:
        # Load from cache
        print("Loading cached index...")
        search_engine.index = faiss.read_index(str(cache_file))
        with open(chunks_file, 'r', encoding='utf-8') as f:
            chunk_dicts = json.load(f)
            search_engine.chunks = [DocumentChunk(**d) for d in chunk_dicts]
    
    # Perform search
    results = search_engine.search(args.query, args.top_k)
    
    # Format output
    output = {
        "query": args.query,
        "top_k": args.top_k,
        "results": []
    }
    
    for rank, (chunk, score) in enumerate(results, 1):
        output["results"].append({
            "rank": rank,
            "score": score,
            "content": chunk.content,
            "endpoint": chunk.endpoint,
            "method": chunk.method,
            "category": chunk.category,
            "source": chunk.source,
            "metadata": chunk.metadata
        })
    
    # Print JSON to stdout
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()