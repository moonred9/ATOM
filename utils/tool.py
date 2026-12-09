
import re
from typing import List
import fitz
import os
from PIL import Image
import lxml.etree as etree
from loguru import logger
from components.model import BaseModel
from components.node import Node, State
import unicodedata

def pdf_pages_to_images(pdf_path: str, pages_1based, dpi: int = 300, out_dir: str = None, **kargs):
    """
    pages_1based: e.g., [1, 3, 10] (1-based page numbers)
    Returns: List[PIL.Image.Image], or a list of saved image paths if out_dir is not None.
    """
    doc = fitz.open(pdf_path)

    # dpi -> zoom (default PDF is 72 dpi)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    results = []
    for p in pages_1based:
        page_index = p - 1  # Convert to 0-based index
        if page_index < 0 or page_index >= doc.page_count:
            continue

        page = doc.load_page(page_index)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        # pix -> PIL Image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"page_{p:04d}.png")
            img.save(out_path)
            results.append(out_path)
        else:
            results.append(img)

    doc.close()
    return results

def extract_xml_tags_from_str(xml_str: str, tag: str) -> List[str]:
    
    pattern = rf"<{tag}>(.*?)</{tag}>"
    matches = re.findall(pattern, xml_str, flags=re.S)
    return [m.strip() for m in matches]



def extract_with_lxml(text: str) -> List[str]:
    
    refined_pattern = r'<refined_question>(.*?)</refined_question>'
    match = re.search(refined_pattern, text, re.DOTALL)
    
    if not match:
        return []
    
    xml_content = match.group(0)
    parser = etree.HTMLParser()
    tree = etree.fromstring(xml_content, parser)
    
    subparts = tree.xpath('//subparts')
    
    if subparts:

        parts = subparts[0].xpath('.//part')

        sorted_parts = sorted(parts, key=lambda p: int(p.get('id', 0)))
        
        questions = [part.text.strip() for part in sorted_parts if part.text]
        logger.info(f"Extracted {len(questions)} sub-questions using lxml")
        return questions
    else:

        question = tree.xpath('string()').strip()
        logger.info("Extracted 1 single question using lxml")
        return [question] if question else []

def get_page_num(page_path: str) -> int:
    
    page_name = os.path.basename(page_path)
    name_without_ext = os.path.splitext(page_name)[0]
    try:
        page_num_str = name_without_ext.split('_')[-1]
        return int(page_num_str)
    except (ValueError, IndexError):
        logger.warning(f"Unable extract page num from: {page_path}")
        return 0



def call_reasoning_model(messages, 
                         model:BaseModel,
                         stop_token=None,
                         temperature=0.6,
                         max_tokens=8192,):
    
    if not messages or (isinstance(messages, list) and not messages):
        return ""
    

    if not isinstance(messages, list):
        messages = [messages]
    
    is_first_step = True
    if messages[-1]['role'] == "assistant":
        is_first_step = False
        
    extra_body = {
        "add_generation_prompt": is_first_step,
        "continue_final_message": not is_first_step
    }

    response = model.client.chat.completions.create(
        model=model.model_path,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop_token,

    )
    if "</think>" in response.choices[0].message.content:
        content_parts = response.choices[0].message.content.split("</think>")
        if len(content_parts) > 1:
            return content_parts[1]
    return response.choices[0].message.content

def call_visual_model(messages, model: BaseModel, max_tokens=8192,**kargs):
    
    if not messages or (isinstance(messages, list) and not messages):
        return ""
    

    if not isinstance(messages, list):
        messages = [messages]
    

    response = model.client.chat.completions.create(
        model=model.model_path,
        messages=messages,
        max_tokens=max_tokens,
        temperature=kargs.get("temperature", 1.0),
    )

    if "</think>" in response.choices[0].message.content:
        content_parts = response.choices[0].message.content.split("</think>")
        if len(content_parts) > 1:
            return content_parts[1]

    return response.choices[0].message.content



def print_tree(node: Node, prefix: str = "", is_last: bool = True, max_depth: int = None, current_depth: int = 0):
 
    if max_depth is not None and current_depth > max_depth:
        return

    if current_depth == 0:
        node_str = "ROOT"
    else:
        action = node.action_taken or "None"
        if not isinstance(action, str) and hasattr(action, "__name__"):
            action = action.__name__

        visits = node.visits
        value = node.value

        sim_flag = " [SIM]" if node.is_simulation_node else ""
        sim_flag = ""
        node_str = f"{action} (visits={visits}, value={value:.3f}){sim_flag}"
    

    if current_depth == 0:
        print(node_str)
    else:
        connector = "└── " if is_last else "├── "
        print(prefix + connector + node_str)
    

    children_items = list(node.children.items())
    if not children_items:
        return


    if current_depth == 0:
        new_prefix = ""
    else:
        new_prefix = prefix + ("    " if is_last else "│   ")


    for i, (action, child) in enumerate(children_items):
        is_last_child = (i == len(children_items) - 1)
        print_tree(
            child,
            prefix=new_prefix,
            is_last=is_last_child,
            max_depth=max_depth,
            current_depth=current_depth + 1
        )



STOP_WORDS = {
    'a', 'an', 'the',
    'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did',
    'and', 'or', 'but', 'not', 'no',
    'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
    'i', 'you', 'he', 'she', 'it', 'we', 'they',
    'this', 'that', 'these', 'those',
    'am', 'can', 'could', 'will', 'would', 'should',
    'as', 'if', 'so', 'than', 'then',
    'alright', 'okay', 'ok',
    'what', 'which', 'who', 'whom', 'whose', '</think>'
}

def normalize(text: str) -> str:

    if not text:
        return ""
    
    text = text.lower().strip()
    words = text.split()
    words = [w for w in words if w not in STOP_WORDS]
    text = ' '.join(words)



    text = unicodedata.normalize("NFKC", text.lower().strip())
    

    text = re.sub(r"[“”\"‘’]", "'", text)     
    text = re.sub(r"[-–—]+", "-", text)        
    text = re.sub(r"\s+", " ", text)           
    
    text = re.sub(r"(?<=\b[a-z])'(?=[a-z]\b)", "'", text)
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff'\- ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    

    words = text.split()
    words = [w for w in words if w not in STOP_WORDS]
    text = ' '.join(words)

    return text
def strip_question_overlap(answer: str, question: str) -> str:

    norm_q = normalize(question)
    norm_a = normalize(answer)
    q_words = set(norm_q.split())
    a_words = norm_a.split()
    filtered = [w for w in a_words if w not in q_words]
    return ' '.join(filtered)
def jaccard_f1_similarity(s1: str, s2: str) -> float:
    set1 = set(s1.split())
    set2 = set(s2.split())
    if not set1 and not set2:
        return 1.0
    intersection = len(set1 & set2)
    recall = intersection / len(set1) if set1 else 0.0
    precision = intersection / len(set2) if set2 else 0.0
    beta = 1.0
    if recall + precision == 0:
        f1_score = 0.0
    else:
        f1_score = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall)
    return f1_score
def check_redundancy(str_l: list, s2: str, threshold: float = 0.9) -> bool:
    
    flag = True
    for s1 in str_l:
        sim = jaccard_f1_similarity(s1, s2)
        if sim >= threshold:
            flag = False
            break

    return not flag

def check_unanswerable(ans: str) -> bool:
    if ans is None:
        return False
    ans_lower = ans.strip().lower()
    patterns = [
        "not enough information",
        "cannot answer",
        "not answerable",
        "i don't know",
        "no sufficient context",
        "unknown",
        "unclear",
        "insufficient information",
        "insufficient data",
    ]
    return any(p in ans_lower for p in patterns)


def find_similar_groups(answers: List[str], question: str = "" , threshold: float = 0.6) -> List[List[int]]:
    
    if not answers:
        return []
    
    
    normalized = [
        strip_question_overlap(ans, question) if question else normalize(ans)
        for ans in answers
    ]
    

    n = len(normalized)
    parent = list(range(n))
    
    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
    

    for i, j in combinations(range(n), 2):
        if jaccard_f1_similarity(normalized[i], normalized[j]) >= threshold:
            union(i, j)
    

    groups = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)
    
    return list(groups.values())
