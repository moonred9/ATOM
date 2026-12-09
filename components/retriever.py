import os
import pickle
from pyexpat import model
from typing import List, Tuple, Optional
from unittest.mock import Base
from pdf2image import convert_from_path
import torch
from PyPDF2 import PdfReader
from PIL import Image
from datasets import load_dataset
from loguru import logger
import json
import heapq
from _colpali_engine.models import ColQwen2, ColQwen2Processor
import os
import fitz  # PyMuPDF
from PIL import Image
import io
from utils.tool import pdf_pages_to_images
class BaseRetriever:
    """
    A base class for document retrieval on multimodal documents.
    Input: query and document(document pages, or document embeddings)
    Output: relevant document pages
    """

    def __init__(self, 
             document_path: str = None, 
             query: str = None, 
             model_path: str = "",
             device: str = "cuda:0",
             batch_size: int = 8,
             load_model: bool = True):
        """
        Initialize the BaseRetriever.
        
        Args:
            document_path: Document path or list of document paths
            query: Query text or list of query texts
            model_path: Path to the retrieval model
            device: Device (e.g., "cuda:0", "cpu")
            batch_size: Batch size
            load_model: Whether to load the model
        """
        # Initialize basic attributes
        self.document_path = document_path if document_path else []
        if isinstance(self.document_path, str):
            self.document_path = [self.document_path]
            
        self.query = query
        self.doc_data = {}
        self.page_path_data = []
        self.query_embeddings = None
        self.page_embeddings = None
        self.scoring_history = []
        
        # Configuration parameters
        self.device = device
        self.batch_size = batch_size
        self.model_path = model_path
        self.model = None
        self.processor = None
        
        # Initialize model
        if load_model and model_path:
            try:
                self.model = ColQwen2.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    device_map=device,
                    local_files_only=True,
                ).eval()
                self.processor = ColQwen2Processor.from_pretrained(model_path,)
                logger.info(f"Model loaded from {self.model_path}")
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                self.model = None
                self.processor = None

    def init_info(self, document_path=None, query=None, page_folder=None,
                  page_path_list=None, page_embedding_path=None,
                  ):
        """Initialize document and query information.
        
        Args:
            document_path: Document path or list of document paths
            query: Query text or list of query texts
        """

        self.doc_data = {}
        self.page_path_data = []
        self.query_embeddings = None
        self.page_embeddings = None
        self.scoring_history = []
        self.page_folder = page_folder
        if document_path:
            if isinstance(document_path, str):
                self.document_path = [document_path]
            else:
                self.document_path = document_path
                
        if query:
            self.query = query
            self.embed_queries(queries=self.query)

        if page_embedding_path is not None:
            self.load_document_embeddings(page_embedding_path)
        else:
            if page_path_list is not None:
                self.embed_document(page_paths=page_path_list)
            else:
                raise RuntimeError("No page paths or page embedding path provided.")
            
    
    @staticmethod
    def get_pdf_page_count(file_path, max_retries=3):
        """Get the number of pages in a PDF document.
        
        Args:
            file_path: Path to the PDF file
            max_retries: Number of retry attempts
            
        Returns:
            int: Number of PDF pages
        """
        for attempt in range(max_retries):
            try:
                with open(file_path, 'rb') as file:
                    reader = PdfReader(file)
                    page_num = len(reader.pages)
                    return page_num
            except Exception as e:
                if attempt < max_retries - 1:
                    import time
                    time.sleep(0.5)  # Pause before retrying
                    continue
                else:
                    logger.error(f"Error reading PDF {file_path}: {e}")
                    return 0  # Return default value

    
    def embed_document(self, page_paths=None, batch_size=16, **kwargs):
        """Generate embeddings for document pages.
        
        Args:
            page_paths: List of page paths; uses self.page_path_data if None
            batch_size: Batch size
            **kwargs: Additional arguments
            
        Returns:
            List[torch.Tensor]: List of page embedding tensors
        """
        if not self.model or not self.processor:
            logger.error("Model not initialized")
            return None
            
        batch_size = batch_size or self.batch_size
        paths = page_paths if page_paths is not None else self.page_path_data
        
        if not paths:
            logger.error("No page paths to embed")
            return None
        
        embeddings = []
        try:
            for i in range(0, len(paths), batch_size):
                batch_imgs = []
                batch_paths = paths[i : i + batch_size]
                
                for p in batch_paths:
                    try:
                        img = Image.open(p)
                        batch_imgs.append(img)
                    except Exception as e:
                        logger.error(f"Error opening image {p}: {e}")
                        # Use a blank image as fallback
                        batch_imgs.append(Image.new('RGB', (224, 224), color='white'))
                
                inputs = self.processor.process_images(batch_imgs).to(self.model.device)
                with torch.no_grad():
                    out = self.model(**inputs).cpu()
                embeddings.extend(out)
                torch.cuda.empty_cache()
                
                # if (i + batch_size) % (batch_size * 10) == 0:
                #     logger.info(f"Embedded {i + batch_size}/{len(paths)} pages")
            
            self.page_embeddings = embeddings
            # logger.info(f"Document embedding completed. Total pages: {len(embeddings)}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error embedding document: {e}")
            return None
    
    
    def generate_document_embeddings(self, doc_path, out_dir, batch_size=16, dpi=150, **kwargs):
        """
        PDF -> PIL Images (in-memory) -> batch embedding -> save to out_dir/{doc_base_name}.pt
        Saves a single stacked Tensor in the .pt file.
        """
        if not doc_path or not os.path.exists(doc_path):
            logger.error(f"doc_path not found: {doc_path}")
            return None

        if not getattr(self, "model", None) or not getattr(self, "processor", None):
            logger.error("Model/processor not initialized")
            return None

        os.makedirs(out_dir, exist_ok=True)
        doc_base_name = os.path.splitext(os.path.basename(doc_path))[0]
        pt_path = os.path.join(out_dir, f"{doc_base_name}.pt")

        # 1) PDF -> images (in-memory)
        try:
            doc = fitz.open(doc_path)
            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)

            images = []
            for page in doc:  # Iterate pages directly without page_index
                try: 
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    # img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                    images.append(img)
                except Exception as e:
                    logger.warning(f"Error processing page {doc_path}: {e}; using blank image")
                    images.append(Image.new("RGB", (224, 224), color="white"))
            doc.close()
        except Exception as e:
            logger.exception(f"Failed to render PDF pages: {e}")
            return None

        if not images:
            logger.error("No pages rendered; images empty")
            return None

        # 2) embed (in batches)
        embeddings = []
        try:
            bs = batch_size or getattr(self, "batch_size", 16)
            for i in range(0, len(images), bs):
                batch_imgs = images[i : i + bs]
                inputs = self.processor.process_images(batch_imgs).to(self.model.device)
                with torch.no_grad():
                    out = self.model(**inputs).cpu()
                # Keep consistent with embed_document which uses extend(out)
                embeddings.extend(out)
                torch.cuda.empty_cache()
        except Exception as e:
            logger.exception(f"Embedding failed: {e}")
            return None

        if not embeddings:
            logger.error("Embedding returned empty embeddings")
            return None

        # 3) save tensor only
        try:
            if not all(isinstance(x, torch.Tensor) for x in embeddings):
                logger.error("Embeddings contains non-tensor items; cannot stack into a single tensor.")
                return None

            emb_tensor = torch.stack([x.detach().cpu() for x in embeddings], dim=0)
            torch.save(emb_tensor, pt_path)
            logger.info(f"Saved tensor embeddings to: {pt_path}")
            return pt_path
        except Exception as e:
            logger.exception(f"Failed to stack/save embeddings tensor: {e}")
            return None
        finally:
            # Release PIL image memory
            try:
                for im in images:
                    im.close()
            except Exception:
                pass

    def load_document_embeddings(self, page_embedding_path, **kwargs):
        """Load saved document embeddings.
        
        Args:
            page_embedding_path: Path to the embedding file
            **kwargs: Additional arguments
            
        Returns:
            List[torch.Tensor]: Loaded embeddings
        """
        try:
            embeddings = torch.load(page_embedding_path)
            self.page_embeddings = embeddings
            # logger.info(f"Loaded page embeddings from {page_embedding_path}")
            return embeddings
        except Exception as e:
            logger.error(f"Error loading document embeddings from {page_embedding_path}: {e}")
            return None
    

    
    def embed_queries(self, queries=None, batch_size=None, **kwargs):
        """Generate embeddings for query texts.
        
        Args:
            queries: Query text or list of query texts; uses self.query if None
            batch_size: Batch size
            **kwargs: Additional arguments
            
        Returns:
            List[torch.Tensor]: List of query embedding tensors
        """
        if not self.model or not self.processor:
            logger.error("Model not initialized")
            return None
            
        batch_size = batch_size or self.batch_size
        
        # Process input queries
        if queries is None:
            queries = self.query
        
        if not queries:
            logger.error("No queries to embed")
            return None
            
        if isinstance(queries, str):
            queries = [queries]
        
        embeddings = []
        try:
            for i in range(0, len(queries), batch_size):
                batch_queries = queries[i : i + batch_size]
                inputs = self.processor.process_queries(batch_queries).to(self.model.device)
                
                with torch.no_grad():
                    out = self.model(**inputs).cpu()
                embeddings.extend(out)
                torch.cuda.empty_cache()
            
            self.query_embeddings = embeddings
            # logger.info(f"Query embedding completed. Total queries: {len(embeddings)}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error embedding queries: {e}")
            return None


    def save_embeddings(self, path, embeddings=None, type="page", **kwargs):
        """Save embeddings to disk.
        
        Args:
            path: Destination file path
            embeddings: Embeddings to save; uses self.page_embeddings or self.query_embeddings if None
            type: Embedding type, either "page" or "query"
            **kwargs: Additional arguments
        """
        try:
            if embeddings is None:
                if type == "page":
                    embeddings = self.page_embeddings
                else:
                    embeddings = self.query_embeddings
            
            if embeddings is None:
                logger.error(f"No {type} embeddings to save")
                return
                
            torch.save(embeddings, path)
            logger.info(f"Saved {type} embeddings to {path}")
        except Exception as e:
            logger.error(f"Error saving {type} embeddings to {path}: {e}")


    def retrieve_topk_from_pages(self, topk=5, query_embs=None, page_embs=None, batch_size=None, **kwargs):
        """Retrieve the top-k most relevant pages.
        
        Args:
            topk: Number of results to return
            query_embs: Query embeddings
            page_embs: Page embeddings
            batch_size: Batch size
            **kwargs: Additional arguments
            
        Returns:
            List[Dict]: Retrieval results containing page index, score, and path
        """
        batch_size = batch_size or self.batch_size
        
        # Use existing or provided embeddings
        q_embs = query_embs if query_embs is not None else self.query_embeddings
        p_embs = page_embs if page_embs is not None else self.page_embeddings
        
        if q_embs is None or p_embs is None:
            logger.error("Missing query or page embeddings")
            return None
        
        # Wrap a single query embedding in a list
        if not isinstance(q_embs, list):
            q_embs = [q_embs]
        
        results = []
        
        try:
            # Compute similarity scores
            scores = []
            for i in range(0, len(q_embs), batch_size):
                batch_scores = []
                for j in range(0, len(p_embs), batch_size):
                    batch_q = q_embs[i:i+batch_size]
                    batch_p = p_embs[j:j+batch_size]
                    
                    sc = self.processor.score_multi_vector(batch_q, batch_p)
                    for qi, row in enumerate(sc):
                        if i+qi >= len(scores):
                            scores.append([])
                        scores[i+qi].extend(row.tolist())
                    
                    torch.cuda.empty_cache()
            
            # Get top-k results for each query
            for idx, _score_list in enumerate(scores):
                # Get top-k indices
                # score_list = [float(score) if isinstance(score, str) else score for score in score_list]
                topk_indices = heapq.nlargest(topk, range(len(_score_list)), key=lambda x: float(_score_list[x]))
                # import pdb
                # pdb.set_trace()
                # indexed_scores = [(float(score), index) for index, score in enumerate(_score_list)]
                # # Sort tuple list in descending order of score
                # indexed_scores.sort(key=lambda x: x[0], reverse=True)
                # topk_indices = [index for score, index in indexed_scores[:topk]]
                
                # Build result dictionary
                query_result = {
                    "query_idx": idx,
                    "top_pages": []
                }
                
                for rank, page_idx in enumerate(topk_indices):
                    page_info = {
                        "rank": rank,
                        "page_idx": page_idx,
                        "score": _score_list[page_idx]
                    }
                    
                    # Add path information if available
                    
                    # import pdb
                    # pdb.set_trace()
                    # i = 0
                    if self.page_path_data and page_idx < len(self.page_path_data):
                        page_info["path"] = self.page_path_data[page_idx]
                    
                    query_result["top_pages"].append(page_info)
                
                results.append(query_result)
            
            
            # logger.info(f"Retrieved top-{topk} pages for {len(results)} queries")
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving top-k pages: {e}")
            return None


    def retrieve(self, query=None, topk=5, **kwargs):
        """
        Retrieve the most relevant pages for a query and return a list of page names.
        
        Args:
            query: Query text; uses self.query if None
            topk: Number of results to return
            **kwargs: Additional arguments such as batch_size
            
        Returns:
            List[str]: List of page names, e.g., ["abc_3.png", "abc_5.png", "abc_8.png"]
        """
        # Use the query provided at initialization if none is given
        if query is None:
            query = self.query
        
        # Ensure query is not empty
        if not query:
            logger.error("No query provided for retrieval")
            return []
        
        # Convert query to a list if it is a single string
        if isinstance(query, str):
            query = [query]
        
        # Generate query embeddings
        query_embs = self.embed_queries(queries=query, batch_size=kwargs.get("batch_size", self.batch_size))
        
        # Generate page embeddings if not yet computed
        if self.page_embeddings is None:
            if not self.page_path_data:
                logger.error("No page data available. Please load document first.")
                return []
            self.embed_document()
        
        # Retrieve top-k results
        # import pdb
        # pdb.set_trace()
        results = self.retrieve_topk_from_pages(
            topk=topk,
            query_embs=query_embs,
            page_embs=self.page_embeddings,
            batch_size=kwargs.get("batch_size", self.batch_size)
        )
        
        # Extract page names directly
        page_names = []
        page_scores = []
        for result in results:
            pages = []
            scores = []
            for page_info in result["top_pages"]:
                if "path" in page_info:
                    # Extract page filename from path
                    page_name = os.path.basename(page_info["path"])
                    pages.append(page_name)
                    scores.append(page_info["score"])
                else:
                    # Construct page path from page index if path info is unavailable
                    page_idx = page_info["page_idx"]
                    if self.document_path and len(self.document_path) == 1:
                        # Construct page filename when there is a single document
                        doc_name = os.path.basename(self.document_path[0]).removesuffix('.pdf')
                        pages.append(os.path.join(self.page_folder, f"{doc_name}_{page_idx+1}.png"))
                        scores.append(page_info["score"])
                    else:
                        logger.warning(f"Cannot determine page name for index {page_idx}")
            
            page_names.append(pages)
            page_scores.append(scores)
        
        # Return results directly for a single query
        if len(query) == 1:
            return page_names[0], page_scores[0]
        
        return page_names, page_scores

    def _get_query_pages_scores(self, query_emb, page_embs, batch_size=16, **kwargs):
        batch_size = batch_size or self.batch_size
        
        # Use existing or provided embeddings
        q_embs = query_emb
        p_embs = page_embs 
        
        if q_embs is None or p_embs is None:
            logger.error("Missing query or page embeddings")
            return None
        
        # Wrap a single query embedding in a list
        if not isinstance(q_embs, list):
            q_embs = [q_embs]
        
        results = []
        
        scores = []
        try:
            # Compute similarity scores
            for i in range(0, len(q_embs), batch_size):
                batch_scores = []
                for j in range(0, len(p_embs), batch_size):
                    batch_q = q_embs[i:i+batch_size]
                    batch_p = p_embs[j:j+batch_size]
                    
                    sc = self.processor.score_multi_vector(batch_q, batch_p)
                    for qi, row in enumerate(sc):
                        if i+qi >= len(scores):
                            scores.append([])
                        scores[i+qi].extend(row.tolist())
                    
                    torch.cuda.empty_cache()
        except Exception as e:
            logger.error(f"Error retrieving scores: {e}")
            raise e
        return scores
            

    def retrieve_from_document(self, query:str="", doc_base_path:str="", emb_base_path:str="", doc_id:str="", topk=5, dpi=300, **kwargs):
        doc_path = os.path.join(doc_base_path, doc_id)
        doc_emb_path = os.path.join(f"{emb_base_path}", 
                                    f"{doc_id.replace(".pdf",".pt")}")
        doc_emb = torch.load(doc_emb_path)
        query_emb = self.embed_queries(queries=[query], batch_size=kwargs.get("batch_size", self.batch_size))
        scores = self._get_query_pages_scores(
            query_emb=query_emb,
            page_embs=doc_emb,
            batch_size=kwargs.get("batch_size", self.batch_size)
        )
        page_keys = list(range(1, len(doc_emb) + 1))
        top_pages = [p for p, _ in sorted(zip(page_keys, scores[0]), key=lambda x: x[1], reverse=True)[:topk]]
        
        pages = pdf_pages_to_images(doc_path, top_pages, dpi=dpi, **kwargs)
        return top_pages, pages
    def clear_cache(self):
        # clear the cache, such as cuda cache

        pass
