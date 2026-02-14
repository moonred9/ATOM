# Dataset_Tester.py
from __future__ import annotations
from curses import flash
import os, json, time, heapq, base64, re, pickle
from pathlib import Path
import token
import trace
from turtle import update
from typing import List, Dict, Any, Optional
from unittest import result
from anyio import current_effective_deadline
from loguru import logger
import requests
from PyPDF2 import PdfReader
import traceback
import copy
from sympy import EX

class Dataset_Tester:
    def __init__(
        self,
        image_root: str,
        model_agent,                    
        system_prompt: str = "You are a helpful assistant",
        retry: int = 3,
        retry_delay: int = 5,
        save_interval: int = 10,
        log_file: str = "log_msg/rewrite_log_file.log"
    ):
        self.image_root = Path(image_root)
        self.agent = model_agent
        self.system_prompt = system_prompt
        self.max_retry = retry
        self.retry_delay = retry_delay
        self.save_interval = save_interval
        logger.add(log_file, level="DEBUG", format="{time} {level} {message}")

        self.token_mode= False
        self.token_uasage = None

    def set_token_usage(self, token_usage_func):
        self.token_mode= True
        self.token_uasage = token_usage_func
    # ---------- 公共入口 ----------
    def run(
        self,
        query_json: str | list[dict],
        output_path: str,
        evidence_mode: str = "Ret3",             # Ret5 | Ret3 | Ret1 | GT
        page_idx_pkl: str | None = None,         # 仅检索模式需要
        score_pt: str | None = None,              # 仅检索模式需要
        generate_response_key: str = "generator_response",
        max_inference_item = 1000
    ):
        data = self._load_query_data(query_json)
        try:
            evidence_paths = self._prepare_evidence(data, evidence_mode, page_idx_pkl, score_pt)
        except Exception as e:
            evidence_paths = None
        flag = self._infer_and_save(data, evidence_paths, output_path, generate_response_key, max_inference_item)
        if flag:
            logger.success("🎉 All done!")
        else:
            logger.info("Up to max inference time")
        return flag

    def run_merger(
        self,
        query_json: str | list[dict],
        output_path: str,
        augmented_msg_key: str | list[str] = "generator_response",
        merge_result_key: str = "merge_result",
        use_augmented_page = True, 
        max_inference_item = 1000
    ):
        data = self._load_query_data(query_json)
        flag = self._merge_and_save(data=data, augmented_msg_key=augmented_msg_key, merge_res_key=merge_result_key,out_file=output_path, use_augmented_page=use_augmented_page,max_inference_item=max_inference_item) 
        if flag:
            logger.success("🎉 All done!")
        
        return flag

    def run_process_answer(
        self,
        query_json: str | list[dict],
        output_path: str,

    ):
        data = self._load_query_data(query_json)
        self._process_answer(data=data, augmented_msg_key="merge_result", out_file=output_path) 
        logger.success("🎉 All done!")

    # ---------- 工具函数 ----------
    @staticmethod
    def _load_query_data(src) -> List[Dict]:
        if isinstance(src, list):
            return src
        with open(src, "r", encoding="utf-8") as f:
            return json.load(f)
    import re

    @staticmethod
    def extract_digits_after(s, sub_str):
        # 转义子串中的特殊正则字符（如 . * ? 等）
        escaped_sub = re.escape(sub_str)
        # 匹配 sub_str 后紧跟的连续数字
        match = re.search(escaped_sub + r'(\d+)', s)
        return int(match.group(1)) if match else None

    def _prepare_evidence(
        self,
        data,
        mode: str,
        page_idx_pkl: Optional[str] = None,
        score_pt: Optional[str] = None,
        evidence_key: str = "augmented_pages"
    ) -> List[List[str]]:
        """
        1. 若 data[i]['augmented pages'] 已存在，则直接使用并按 RetK 截断；
        2. 否则才根据 page_idx/score 计算。
        """
        if mode == "GT":
            return self._get_ground_truth_pages(data)

        if mode.startswith("GT"):
            # k = int(mode[-1])
            k = self.extract_digits_after(mode, "GT")

            aug_list = self._get_ground_truth_pages(data)  # 获取原始 ground truth 页面
            
            for dp, aug_pages in zip(data, aug_list):
                if len(aug_pages) < k:
                    # 从 augmented_pages 中补足到 k 个，且排除已存在的页面
                    existing_pages = set(aug_pages)  # 当前已存在的页面（去重）
                    candidates = [
                        self.image_root / fname 
                        for fname in dp[evidence_key] 
                        if (self.image_root / fname) not in existing_pages
                    ]
                    # 补足到 k 个（注意不要超过候选数量）
                    needed = k - len(aug_pages)
                    aug_pages.extend(candidates[:needed])
            
            return aug_list

        if mode.startswith("Ret"):
            # k = int(mode[-1])
            k = self.extract_digits_after(mode, "Ret")
            # import pdb
            # pdb.set_trace()
            # --- 方案 A：数据里已带检索结果 ---
            if all(evidence_key in dp and dp[evidence_key] for dp in data):
                return [
                    [self.image_root / fname for fname in dp[evidence_key][:k]]
                    for dp in data
                ]

            # --- 方案 B：回退到旧做法 ---
            if page_idx_pkl is None or score_pt is None:
                raise ValueError(
                    "当数据中缺少 'augmented pages' 字段时，必须提供 page_idx_pkl 与 score_pt。"
                )
            return self._get_retrieved_pages(page_idx_pkl, score_pt, k)
        # if mode.startswith("ALL"):
        #     # k = num of all pages, same to pdf pages number
        #     reader = PdfReader(open(os.path.join(defalut_doc_folder, document), "rb"))
        #     num_pages = len(reader.pages)
        #     print(f"Document has {num_pages} pages.")
        #     document_pages = [os.path.join(default_page_folder, f"{doc_name}_{i+1}.png") for i in range(num_pages)]

        raise ValueError(f"Unsupported evidence_mode: {mode}")

    def _get_retrieved_pages(self, idx_pkl: str, score_pt: str, k: int):
        import torch, pickle, heapq
        with open(idx_pkl, "rb") as f:
            page_idx = pickle.load(f)
        scores = torch.load(score_pt)
        paths = []
        for i, s in enumerate(scores):
            top_ids = heapq.nlargest(k, range(len(s)), key=s.__getitem__)
            paths.append([self.image_root/f"{page_idx[i]}_{pid}.png" for pid in top_ids])
        return paths

    def _get_ground_truth_pages(self, data):
        lst = []
        for dp in data:
            doc = dp["doc_id"].removesuffix(".pdf")
            ids = json.loads(dp["evidence_pages"])
            lst.append([self.image_root/f"{doc}_{pid}.png" for pid in ids])
        return lst


    # ---------- 主循环 ----------
    def _infer_and_save(self, data, evidence_paths, out_file, generate_response_key = "generator_response",max_inference_item = 100):
        total = len(data)
        processed = 0
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)

        # 兼容断点续跑
        existing = self._load_existing(out_file)
        id2done = {i: dp for i, dp in enumerate(existing) if dp.get("processed") and dp.get(generate_response_key, None) is not None}
        
        results = copy.deepcopy(data)
        current_inference_item = 0
        for idx, dp in enumerate(results):
            if idx in id2done and dp['question']==id2done[idx]['question']:                              # ← 仅用 idx 判断
                results[idx] = id2done[idx]
                continue
        for idx, dp in enumerate(results):
            
            if dp.get("processed") and dp.get(generate_response_key, None) is not None:                              # ← 仅用 idx 判断
                logger.info(f"[{idx+1}/{total}] Skip — already processed.")
                continue

            logger.info(f"[{idx+1}/{total}] Processing…")
            dp_out = {**dp}
            for attempt in range(self.max_retry + 1):
                
                try:
                    response = self.agent.run(
                        **dp
                    )
                    dp_out[generate_response_key] = response
                    dp_out["errors"] = []
                    dp_out["processed"] = True
                    current_inference_item += 1
                    break
                except requests.exceptions.RequestException as e:
                    self._record_error(dp, attempt, f"Network error: {e}")
                except RuntimeError as e:
                    self._record_error(dp, attempt, f"Format error: {e}", fatal=True)
                    break
                except Exception as e:
                    self._record_error(dp, attempt, f"Unexpected error: {e}", fatal=True)
                    tb_str = traceback.format_exc()
                    error_msg = f"Unexpected error: {e}\nTraceback:\n{tb_str}"
                    dp_out.setdefault("errors", []).append(f"{error_msg}")
                    traceback.print_exc()
                    break
                time.sleep(self.retry_delay * (attempt + 1))
            results[idx] = dp_out

            if processed % self.save_interval == 0:
                self._dump(results, out_file)
                if self.token_mode and self.token_uasage is not None:
                    total_token_usage:dict = self.token_uasage()
                    token_usage_outfile = out_file.replace(".json", "_token_usage.txt")
                    with open(token_usage_outfile, "w", encoding="utf-8") as f:
                        for k, v in total_token_usage.items():
                            f.write(f"{k}: {v}\n")
            processed += 1
            if current_inference_item >= max_inference_item:
                return False
            
        self._dump(results, out_file)
        if self.token_mode and self.token_uasage is not None:
            total_token_usage:dict = self.token_uasage()
            token_usage_outfile = out_file.replace(".json", "_token_usage.txt")
            with open(token_usage_outfile, "w", encoding="utf-8") as f:
                for k, v in total_token_usage.items():
                    f.write(f"{k}: {v}\n")
        return True

    def _merge_and_save(self, data, augmented_msg_key:str | list[str], out_file, merge_res_key = "merge_result", use_augmented_page = True, max_inference_item=100):
        def get_augmented_msg(dp, key):
            if isinstance(key, list):
                aug_msg = ""
                for k in key:
                    if k not in dp:
                        raise ValueError(f"Key {k} not found in dp")
                    if isinstance(dp[k], str):
                        aug_msg += dp[k] + "\n"
                    else:
                        raise ValueError(f"dp[{k}] is not a string")
                return aug_msg
            else:
                return dp[key]
        
        
        total = len(data)
        processed = 0
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)

        # 兼容断点续跑
        existing = self._load_existing(out_file)
        id2done = {i: dp for i, dp in enumerate(existing) if dp.get(merge_res_key)}
       

        results = []
        current_inference_item = 0
        for idx, dp in enumerate(data):
            if idx in id2done:                              # ← 仅用 idx 判断
                results.append(id2done[idx])
                logger.info(f"[{idx+1}/{total}] Skip — already processed.")
                continue

            logger.info(f"[{idx+1}/{total}] Processing…")
            dp_out = {**dp}
            for attempt in range(self.max_retry + 1):
                try:
                    if use_augmented_page:
                        image_path_list = [ os.path.join(self.image_root, page) for page in dp["augmented_pages"] ]
                    else:
                        image_path_list = []
                    aug_msg = get_augmented_msg(dp, augmented_msg_key)
                    response = self.agent.run(
                        question=dp["question"],
                        image_path_list=image_path_list,
                        augmented_msg=aug_msg
                    )
                    
                    dp_out[merge_res_key] = response
                    current_inference_item += 1
                    break
                except requests.exceptions.RequestException as e:
                    self._record_error(dp, attempt, f"Network error: {e}")
                except RuntimeError as e:
                    self._record_error(dp, attempt, f"Format error: {e}", fatal=True)
                    break
                except Exception as e:
                    self._record_error(dp, attempt, f"Unexpected error: {e}", fatal=True)
                    break
                time.sleep(self.retry_delay * (attempt + 1))
            results.append(dp_out)
            processed += 1

            if processed % self.save_interval == 0:
                self._dump(results, out_file)
            if current_inference_item >= max_inference_item:
                return False
        self._dump(results, out_file)
        return True
    
    
    def _process_answer(self, data, augmented_msg_key:str, out_file):
        total = len(data)
        processed = 0
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)

        # 兼容断点续跑
        existing = self._load_existing(out_file)
        id2done = {i: dp for i, dp in enumerate(existing) if dp.get("merge_result")}
       

        results = []
        for idx, dp in enumerate(data):
            if idx in id2done:                              # ← 仅用 idx 判断
                results.append(id2done[idx])
                logger.info(f"[{idx+1}/{total}] Skip — already processed.")
                continue

            logger.info(f"[{idx+1}/{total}] Processing…")
            for attempt in range(self.max_retry + 1):
                try:
                    response = self.agent.run(
                        question=dp["question"],
                        answer_format=dp["answer_format"],
                        augmented_msg=dp[augmented_msg_key]
                    )
                    dp_out = {**dp}
                    dp_out["final answer"] = response
                    break
                except requests.exceptions.RequestException as e:
                    self._record_error(dp, attempt, f"Network error: {e}")
                except RuntimeError as e:
                    self._record_error(dp, attempt, f"Format error: {e}", fatal=True)
                    break
                except Exception as e:
                    self._record_error(dp, attempt, f"Unexpected error: {e}", fatal=True)
                    break
                time.sleep(self.retry_delay * (attempt + 1))
            results.append(dp_out)
            processed += 1

            if processed % self.save_interval == 0:
                self._dump(results, out_file)
        self._dump(results, out_file)
    
    @staticmethod
    def _load_existing(path):
        if not os.path.exists(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            logger.warning("Load Checkpoint Failed! Restarting..")
            return []

    @staticmethod
    def _dump(obj, path):
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
            logger.info(f"✅ Progress saved to {path}")
        except Exception as e:
            logger.error(f"❌ Save failed: {e}")

            backup_path = f"{path}.backup.txt"
            try:
                with open(backup_path, "w", encoding="utf-8") as f:
                    f.write(str(obj))
                logger.info(f"✅ Emergency backup saved to {backup_path}")
            except Exception as backup_error:
                logger.error(f"❌ Emergency backup also failed: {backup_error}")

    @staticmethod
    def _record_error(dp, attempt, msg, fatal=False):
        dp.setdefault("errors", []).append(f"Attempt {attempt+1}: {msg}")
        logger.error(msg)
        if fatal:
            dp["processed"] = False

