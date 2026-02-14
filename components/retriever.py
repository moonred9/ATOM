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
             model_path: str = "model/colqwen2-v1.0-merged",
             device: str = "cuda:0",
             batch_size: int = 8,
             load_model: bool = True):
        """
        初始化 BaseRetriever 类
        
        Args:
            document_path: 文档路径或文档路径列表
            query: 查询文本或查询文本列表
            model_path: 模型路径
            device: 设备（如"cuda:0"、"cpu"）
            batch_size: 批处理大小
            load_model: 是否加载模型
        """
        # 初始化基本属性
        self.document_path = document_path if document_path else []
        if isinstance(self.document_path, str):
            self.document_path = [self.document_path]
            
        self.query = query
        self.doc_data = {}
        self.page_path_data = []
        self.query_embeddings = None
        self.page_embeddings = None
        self.scoring_history = []
        
        # 配置参数
        self.device = device
        self.batch_size = batch_size
        self.model_path = model_path
        
        # 初始化模型
        if load_model:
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
        """初始化文档和查询信息
        
        Args:
            document_path: 文档路径或文档路径列表
            query: 查询文本或查询文本列表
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
        """获取PDF文档的页数
        
        Args:
            file_path: PDF文件路径
            max_retries: 尝试次数
            
        Returns:
            int: PDF页数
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
                    time.sleep(0.5)  # 暂停后重试
                    continue
                else:
                    logger.error(f"Error reading PDF {file_path}: {e}")
                    return 0  # 返回默认值

    
    def embed_document(self, page_paths=None, batch_size=16, **kwargs):
        """为文档页面生成嵌入向量
        
        Args:
            page_paths: 页面路径列表，如果为None则使用self.page_path_data
            batch_size: 批处理大小
            **kwargs: 其他参数
            
        Returns:
            List[torch.Tensor]: 页面嵌入向量列表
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
                        # 添加一个空白图像作为替代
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
        PDF -> PIL Images(不落盘) -> 批量embedding -> 保存到 out_dir/{doc_base_name}.pt
        pt里只保存一个 Tensor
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
            for page in doc:  # 不用 page_index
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
                # embed_document 里用的是 extend(out)，这里保持一致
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
            # 尽量释放 PIL 图像内存
            try:
                for im in images:
                    im.close()
            except Exception:
                pass

    def load_document_embeddings(self, page_embedding_path, **kwargs):
        """加载已保存的文档嵌入向量
        
        Args:
            page_embedding_path: 嵌入向量文件路径
            **kwargs: 其他参数
            
        Returns:
            List[torch.Tensor]: 加载的嵌入向量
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
        """为查询文本生成嵌入向量
        
        Args:
            queries: 查询文本或查询文本列表，如果为None则使用self.query
            batch_size: 批处理大小
            **kwargs: 其他参数
            
        Returns:
            List[torch.Tensor]: 查询嵌入向量列表
        """
        if not self.model or not self.processor:
            logger.error("Model not initialized")
            return None
            
        batch_size = batch_size or self.batch_size
        
        # 处理输入查询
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
        """保存嵌入向量
        
        Args:
            path: 保存路径
            embeddings: 要保存的嵌入向量，如果为None则使用self.page_embeddings或self.query_embeddings
            type: 嵌入向量类型，"page"或"query"
            **kwargs: 其他参数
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
        """检索相关度最高的topk页面
        
        Args:
            topk: 返回结果的数量
            query_embs: 查询嵌入向量
            page_embs: 页面嵌入向量
            batch_size: 批处理大小
            **kwargs: 其他参数
            
        Returns:
            List[Dict]: 检索结果，包含页面索引、分数和路径
        """
        batch_size = batch_size or self.batch_size
        
        # 使用已有嵌入或给定嵌入
        q_embs = query_embs if query_embs is not None else self.query_embeddings
        p_embs = page_embs if page_embs is not None else self.page_embeddings
        
        if q_embs is None or p_embs is None:
            logger.error("Missing query or page embeddings")
            return None
        
        # 将单个查询嵌入转为列表
        if not isinstance(q_embs, list):
            q_embs = [q_embs]
        
        results = []
        
        try:
            # 计算相似度分数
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
            
            # 对每个查询获取topk结果
            for idx, _score_list in enumerate(scores):
                # 获取topk索引
                # score_list = [float(score) if isinstance(score, str) else score for score in score_list]
                topk_indices = heapq.nlargest(topk, range(len(_score_list)), key=lambda x: float(_score_list[x]))
                # import pdb
                # pdb.set_trace()
                # indexed_scores = [(float(score), index) for index, score in enumerate(_score_list)]
                # # 对元组列表进行排序，按分数降序排列
                # indexed_scores.sort(key=lambda x: x[0], reverse=True)
                # topk_indices = [index for score, index in indexed_scores[:topk]]
                
                # 构建结果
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
                    
                    # 如果有页面路径，添加路径信息
                    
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
        检索与查询最相关的页面，并直接返回页面名称列表
        
        Args:
            query: 查询文本，如果为None则使用self.query
            topk: 返回结果的数量
            **kwargs: 其他参数，如batch_size等
            
        Returns:
            List[str]: 页面名称列表，例如["abc_3.png", "abc_5.png", "abc_8.png"]
        """
        # 如果没有提供查询，则使用类初始化时的查询
        if query is None:
            query = self.query
        
        # 确保查询不为空
        if not query:
            logger.error("No query provided for retrieval")
            return []
        
        # 如果query不是列表，转换为列表
        if isinstance(query, str):
            query = [query]
        
        # 生成查询的嵌入向量
        query_embs = self.embed_queries(queries=query, batch_size=kwargs.get("batch_size", self.batch_size))
        
        # 如果页面嵌入向量不存在，尝试生成
        if self.page_embeddings is None:
            if not self.page_path_data:
                logger.error("No page data available. Please load document first.")
                return []
            self.embed_document()
        
        # 获取检索结果
        # import pdb
        # pdb.set_trace()
        results = self.retrieve_topk_from_pages(
            topk=topk,
            query_embs=query_embs,
            page_embs=self.page_embeddings,
            batch_size=kwargs.get("batch_size", self.batch_size)
        )
        
        # 直接提取页面名称
        page_names = []
        page_scores = []
        for result in results:
            pages = []
            scores = []
            for page_info in result["top_pages"]:
                if "path" in page_info:
                    # 从路径中提取页面名称
                    page_name = os.path.basename(page_info["path"])
                    pages.append(page_name)
                    scores.append(page_info["score"])
                else:
                    # 如果没有路径信息，但有页面索引，尝试构造页面名称
                    page_idx = page_info["page_idx"]
                    if self.document_path and len(self.document_path) == 1:
                        # 如果只有一个文档，可以尝试构造页面名称
                        doc_name = os.path.basename(self.document_path[0]).removesuffix('.pdf')
                        pages.append(os.path.join(self.page_folder, f"{doc_name}_{page_idx+1}.png"))
                        scores.append(page_info["score"])
                    else:
                        logger.warning(f"Cannot determine page name for index {page_idx}")
            
            page_names.append(pages)
            page_scores.append(scores)
        
        # 如果只有一个查询，直接返回其结果
        if len(query) == 1:
            return page_names[0], page_scores[0]
        
        return page_names, page_scores

    def _get_query_pages_scores(self, query_emb, page_embs, batch_size=16, **kwargs):
        batch_size = batch_size or self.batch_size
        
        # 使用已有嵌入或给定嵌入
        q_embs = query_emb
        p_embs = page_embs 
        
        if q_embs is None or p_embs is None:
            logger.error("Missing query or page embeddings")
            return None
        
        # 将单个查询嵌入转为列表
        if not isinstance(q_embs, list):
            q_embs = [q_embs]
        
        results = []
        
        scores = []
        try:
            # 计算相似度分数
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
