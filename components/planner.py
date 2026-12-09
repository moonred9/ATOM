from ast import List, mod
import random
import math
import os
import base64
from PIL import Image
from loguru import logger
from components.node import Node, State
import numpy as np
from components.retriever import BaseRetriever, pdf_pages_to_images
from components.model import ReasoningModel, VisualModel, BaseModel
from components.action import reasoning_step, refine_and_retrieve, get_visual_insight, ACTIONS, NAME2ACTION
from PIL import Image
from openai import OpenAI
from config.client import (
    REASON_MODEL_NAME,
    REASON_MODEL_URL,
    VISUAL_MODEL_NAME,
    VISUAL_MODEL_URL,
    reason_api_key,
    visual_api_key,
)

import ast
import io

from typing import List, Tuple, final
from utils.tool import extract_xml_tags_from_str, extract_with_lxml, get_page_num, call_visual_model, call_reasoning_model, find_similar_groups, check_unanswerable
import re
SEED = 42
random.seed(SEED)


default_retriever = BaseRetriever()

default_reason_model = ReasoningModel(
    client=OpenAI(api_key=reason_api_key, base_url=REASON_MODEL_URL) if REASON_MODEL_URL else None,
    model_path=REASON_MODEL_NAME
)
default_visual_model = VisualModel(
    client=OpenAI(api_key=visual_api_key, base_url=VISUAL_MODEL_URL) if VISUAL_MODEL_URL else None,
    model_path=VISUAL_MODEL_NAME
)





def process_evidence_logprobs(response):
    
    score_mapping = {
        "A": 1.0,  # Well supported
        " A": 1.0,
        "a": 1.0,
        " a": 1.0,
        "B": 0.5,  # Partially supported
        " B": 0.5, 
        "b": 0.5,
        " b": 0.5,
        "C": 0.0,  # Poorly supported
        " C": 0.0,
        "c": 0.0, 
        " c": 0.0
    }
    
    assert len(response.choices[0].logprobs.content) == 1
    token_logprobs = {t.token: t.logprob for t in response.choices[0].logprobs.content[0].top_logprobs}
    

    relevant_logprobs = {k[1:]: v for k, v in token_logprobs.items() if len(k) > 1 and k[1:] in score_mapping}
    
    if not relevant_logprobs:
        logger.warning("No valid evidence verification tokens found in logprobs")
        return 0.5
    

    
    total_prob = 0.0
    weighted_score = 0.0
    
    for token, logprob in relevant_logprobs.items():
        prob = np.exp(logprob)
        score = score_mapping[token]
        
        weighted_score += prob * score
        total_prob += prob
    
    if total_prob > 0:
        final_score = weighted_score / total_prob
    else:
        final_score = 0.5
    
    return final_score


def process_action_selection_logprobs(response):

    score_mapping = {
        "A": 1.0,  # Reasoning step
        " A": 1.0,
        "a": 1.0,
        " a": 1.0,

        "B": 1.0,  # Get visual insight
        " B": 1.0,
        "b": 1.0,
        " b": 1.0,

        "C": 1.0,  # Refine retrieval
        " C": 1.0,
        "c": 1.0,
        " c": 1.0,
    }

    action_name_mapping = {
        "A": "reasoning_step",
        "a": "reasoning_step",
        "B": "get_visual_insight",
        "b": "get_visual_insight",
        "C": "refine_and_retrieve",
        "c": "refine_and_retrieve",
    }


    assert len(response.choices[0].logprobs.content) == 1

    token_logprobs = {
        t.token: t.logprob
        for t in response.choices[0].logprobs.content[0].top_logprobs
    }


    relevant_logprobs = {
        k[1:]: v
        for k, v in token_logprobs.items()
        if len(k) > 1 and k[1:] in score_mapping
    }

    if not relevant_logprobs:
        logger.warning("No valid action selection tokens found in logprobs")
        return {
            "reasoning_step": 1.0 / 3.0,
            "get_visual_insight": 1.0 / 3.0,
            "refine_and_retrieve": 1.0 / 3.0,
        }


    total_prob = 0.0
    weighted_scores = {
        "reasoning_step": 0.0,
        "get_visual_insight": 0.0,
        "refine_and_retrieve": 0.0,
    }

    for token, logprob in relevant_logprobs.items():
        prob = float(np.exp(logprob))


        score = score_mapping[token]
        action_name = action_name_mapping[token]

        weighted_scores[action_name] += prob * score
        total_prob += prob

    if total_prob > 0:
        for k in weighted_scores:
            weighted_scores[k] /= total_prob
    else:
        return {
            "reasoning_step": 1.0 / 3.0,
            "get_visual_insight": 1.0 / 3.0,
            "refine_and_retrieve": 1.0 / 3.0,
        }

    return weighted_scores

class ActionPlanner:

    
    def __init__(self, 
                 visual_model: BaseModel = default_visual_model,
                 reason_model: BaseModel = default_reason_model,
                 retriever: BaseRetriever = default_retriever,
                 config: dict = None):

        self.visual_model = visual_model or default_visual_model
        self.reason_model = reason_model or default_reason_model
        self.retriever = retriever or default_retriever
        


        default_config = {
            'iterations': 5,
            'c_param': 1.4,
            'max_simulation_steps': 12,
            'k_rollouts': 3,
            'decay_factor': 0.95,
            'max_reasoning_depth': 6,
            'max_visual_memory': 5,
            'visual_threshold': 0.5,
            'max_candidate_pages': 10, 
            'topk': 6,
            "max_tokens": 8192*2,
        }
        self.config = config or {**default_config}
        
        # Action space
        self.actions = [reasoning_step, get_visual_insight, refine_and_retrieve]
        self.root = None
        self.document_pages = None
        self.debug_info = False
    
    def build_initial_node(self, question: str, document_pages: list, document_path: str="") -> Node:
        
        candidate_pages, page_scores = self.retriever.retrieve(query=question, topk=self.config.get("topk", 10))
        
        max_search_score = max(page_scores ) if page_scores else 1.0
        page_scores = {page: score / max_search_score for page, score in zip(candidate_pages, page_scores)}
        page_scores = {page: (len(candidate_pages) - idx)*1.0 / len(candidate_pages) for idx, page in enumerate(candidate_pages)}


        initial_state = State(
            question=question,
            document_pages=document_pages,
            candidate_pages=candidate_pages,
            base_info=None,
        )
        

        initial_state.candidate_pages = candidate_pages
        initial_state.search_score_history.update(page_scores)
        extraction_plan = self._get_extraction_plan(question)
        # extraction_plan = ""
        
        base_info = extraction_plan 
        # base_info = self._get_base_info(question=question, page=page, extraction_plan=extraction_plan)
        initial_state.base_info = base_info

        # visual_conclusion, confidence = self.get_visual_conclusion(initial_state, plan=extraction_plan)
        # initial_state.base_visual_conclusion = visual_conclusion
        # initial_state.base_visual_confidence = confidence
        if os.path.exists(document_path):
            initial_state.document_path = document_path


        return Node(initial_state)
    

    def _get_extraction_plan(self, question: str) -> str:

        sys_plan_generate_prompt_template = """
        You are a Visual Information Extraction Planner in a document QA system.

        
        ## CRITICAL NOTE
        
        YOU DO NOT SEE ANY IMAGES.
        You have NO access to the visual content of the document.
        You must NEVER mention, assume, or describe any specific visual facts
        (e.g., region numbers, EPS codes, map shapes, table values, labels, etc.).

        
        ## ROLE

        Your job is to analyze ONLY the user's question and determine
        WHAT TYPES OF VISUAL INFORMATION must be extracted from the images
        in order to answer the question — NOT what the images actually contain.

        
        ##WHAT YOU MUST PRODUCE
        
        A structured, abstract extraction plan that describes:
        1) What categories of visual content to look for
        2) What relationships must be visually checked
        3) What data fields or labels might be required
        4) What comparisons might be necessary
        5) What ambiguities should be resolved by actual image inspection

        This is a STRATEGY, not a prediction of content.

        
        ## HARD CONSTRAINTS 
        
        You MUST NOT:
        - State or guess any factual content of the images.
        - Mention specific numbers, region IDs, EPS codes, labels, or map details.
        - Infer which area is larger, smaller, or more relevant.
        - Provide the final answer to the question.
        - Perform visual reasoning (because you cannot see the images).
        - Paraphrase the question into an answer.
        - Use expressions like “From the document…”, “In the map…”, “The chart shows…”.

        You MUST:
        - Use conditional, non-committal phrasing (e.g., “if present”, “if applicable”)
        because you don’t know what is in the images.
        - Keep the plan abstract and semantic, never content-specific.

        
        ## OUTPUT FORMAT
        
        Respond ONLY in the following structure:

        Plan:
        1) [High-level extraction target 1]
        2) [High-level extraction target 2]
        3) ...

        You MAY add sub-bullets:
        - (a) ...
        - (b) ...

        
        ## EXAMPLE OF STYLE 
        
        (Example for a different question — not your actual task)

        Plan:
        1) Identify all visual elements that define the entities being compared
        - (a) Look for labels, headings, or markers naming each entity
        2) Locate each entity on any maps, diagrams, or charts (if present)
        3) Extract any measurements, boundaries, or spatial indicators relevant to size comparison
        4) Determine whether the visual content includes explicit markers of area or extent
        5) Note any missing or ambiguous visual information requiring further inspection

        This example is to illustrate style only.
        DO NOT copy or adapt content-specific details.

        """
        user_plan_generate_prompt_template = """
        ## USER QUESTION
        {question}

        ## YOUR TASK
        You are a Visual Information Extraction Planner.

        You do NOT see any images or the content of the document.
        You ONLY see the question above.

        Based on the question, design an abstract visual extraction plan that specifies:
        - what types of visual information should be extracted from the document images,
        - what relationships or comparisons should be visually checked,
        - and what potential ambiguities should be resolved by actually inspecting the images.

        Remember:
        - Do NOT assume any specific content exists in the images.
        - Do NOT mention concrete numbers, labels, region IDs, or map details.
        - Do NOT answer the question.

        Respond ONLY in the "Plan:" format described in the system prompt.
 
        """
        prompt = user_plan_generate_prompt_template.format(
            question=question
        )

      
        messages = [
            {"role": "system", "content": sys_plan_generate_prompt_template},
            {"role": "user", "content": prompt},
        ]
        extraction_plan = call_visual_model(messages=messages, model=self.visual_model)
        return extraction_plan

    def _get_base_info(self, question, page, extraction_plan=None):
 
        prompt = f"""
## YOUR TASK
Just give the detailed description or OCR of the page's relevant area to the user question.
 ## USER QUESTION
{question}

## EXTRACTION PLAN
The following extraction plan describes what visual information may be needed:
First give the detailed description or OCR of the page's relevant area to the user question.
Then, here is some extraction notes for this case:
{extraction_plan}

## INSTRUCTION
Perform a broad-pass visual extraction based strictly on what is visible in the images.
Follow the plan for guidance, but rely ONLY on the images for actual information.

Your output MUST:
- contain only grounded visual facts or simple visual conclusions,
- Mark that what information is visual facts that is directly extracted, and what information is your conclusion or oberservation.
- NEVER answer the question,
- NEVER hallucinate content,
"""
        image_contents = []
        page_nums = []
        for img_path in page:
            if isinstance(img_path, str):
                page_nums.append(get_page_num(img_path))
                with open(img_path, "rb") as f:
                    image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(f.read()).decode('utf-8')}"}})
            elif isinstance(img_path, Image.Image):
                page_nums.append("unknown")
                buffered = io.BytesIO()
                img_path.save(buffered, format="PNG")
                img_data = base64.b64encode(buffered.getvalue()).decode('utf-8')
                image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}})
            elif isinstance(img_path, int):
                img = pdf_pages_to_images(self.document, [img_path])
                buffered = io.BytesIO()
                img.save(buffered, format="PNG")
                img_data = base64.b64encode(buffered.getvalue()).decode('utf-8')
                image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}})
                page_nums.append(img_path)
            else:
                logger.error(f"Unsupported img_path type: {type(img_path)}")
                raise ValueError(f"Unsupported img_path type: {type(img_path)}")        
        
        background_description_prompt = """
Just give the detailed description of this page's main topic.

        """

        messages = [
            {"role": "user", "content": [{"type": "text", "text": prompt}, *image_contents]},
        ]
        
        
        base_info = call_visual_model(messages=messages, model=self.visual_model)

        return base_info

    def get_visual_conclusion(self, state: State, **kargs) -> str:
        question = state.question
        extraction_plan = kargs.get("plan", "")
        prompt_template = """
        You will recieve a question and a set of document page screenshots (images).
        Please answer the question strictly based on the document pages.
        Think step by step.

        IMPORTANT NOTICE: Please include your concise final answer into <answer>...</answer> tag!

        The Question: {question}
        """
        prompt = prompt_template.format(
            question=question,
            plan=extraction_plan,
        )


        image_contents = []
        for img_path in state.candidate_pages:
            if isinstance(img_path, str):
                with open(img_path, "rb") as f:
                    image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(f.read()).decode('utf-8')}"}})
            elif isinstance(img_path, Image.Image):
                buffered = io.BytesIO()
                img_path.save(buffered, format="PNG")
                img_data = base64.b64encode(buffered.getvalue()).decode('utf-8')
                image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}})
            elif isinstance(img_path, int):
                img = pdf_pages_to_images(self.document, [img_path])
                buffered = io.BytesIO()
                img.save(buffered, format="PNG")
                img_data = base64.b64encode(buffered.getvalue()).decode('utf-8')
                image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}})
            else:
                logger.error(f"Unsupported img_path type: {type(img_path)}")
                raise ValueError(f"Unsupported img_path type: {type(img_path)}")
        messages = [
            {"role": "system", "content": "You are a visual understanding assistant."},
            {"role": "user", "content": [{"type": "text", "text": prompt}, *image_contents]},
        ]
        response = self.visual_model.client.chat.completions.create(
            model=self.visual_model.model_path,
            messages=messages,
            max_tokens=self.config.get("max_tokens", 8192),
            temperature=1.0,
        )


        visual_conclusion = response.choices[0].message.content


        import math

        confidences = []
        for token_info in response.choices[0].logprobs.content:

            top_logprobs = token_info.top_logprobs
            

            probs = [math.exp(lp.logprob) for lp in top_logprobs]
            

            N = len(probs)
            entropy = -sum(p * math.log(p) for p in probs if p > 0)
            normalized_entropy = entropy / math.log(N) if N > 1 else 0
            

            confidence = 1 - normalized_entropy
            confidences.append(confidence)


        avg_confidence = sum(confidences) / len(confidences) if confidences else 0

        return visual_conclusion, avg_confidence


    def _execute_action(self, action, state: State) -> State:

        if self.debug_info:
            logger.info(f"Executing action: {action.__name__}")
        if action == reasoning_step:
            return action(state, model=self.reason_model, **self.config)
        elif action == get_visual_insight:
            return action(state, model=self.visual_model, **self.config)
        elif action == refine_and_retrieve:
            return action(state, model=self.reason_model, visual_model = self.visual_model,**self.config)
        else:

            return action(state, model=self.reason_model)

    def run_mcts(self, question: str, document_pages: list=None, document_path: str="", **kwargs) -> Node:

        # initialize mcts tree
        self.clear()

        # initialize root node

        root = self.build_initial_node(question, document_pages, document_path)
        self.root = root
        if reasoning_step.__name__ in self.root.children.keys():
            self.root.children.pop(reasoning_step.__name__)
        self.document_pages = document_pages
        final_answers = []
        early_stop_flag = False
        best_teriminal_nodes = None
        max_len_cnt = 0

        for iteration in range(self.config['iterations']):
            # 1. Selection
            # import pdb
            # pdb.set_trace()
            
            node = root
            selection_path = [node]
            next_node = node
            
            while next_node is not None and node.children is not None and not node.state.is_terminal():
                node = next_node
                child_action_name, next_node = self._best_child(node)
                selection_path.append(node)
                if self.debug_info:
                    logger.info(f"Selected action: {child_action_name} at node with visits {node.visits} and value {node.value}")
            # 2. Expansion
            if not node.state.is_terminal() and not node.is_fully_expanded():
                new_node = self._expand_node(node, child_action_name)
                selection_path.append(new_node)
                node = new_node

            # 3. Simulation
            if not node.state.is_terminal():
                
                terminal_node, expansion_path = self._simulate_with_tree_update(node)
                terminal_state = terminal_node.state
            else:
                terminal_node = node
                terminal_state = node.state
                expansion_path = [node]
            

            final_answer = self._get_final_answer(state=terminal_state, answer_type=kwargs.get("answer_type", None))
            terminal_state.final_answer = final_answer
            
            fa_nodes = [fa['node'] for fa in final_answers]
            fa_answer_str = [fa['answer'] for fa in final_answers]
            if terminal_node not in fa_nodes:
                final_answers.append({'answer': final_answer, 'node': terminal_node}) if final_answer != "" else None
            
            answers_list = [fa['answer'] for fa in final_answers]
            
            if len(final_answers) >= self.config['iterations']:
                break
                

              

            reward = self._evaluate_terminal_state(terminal_state)
            
            full_path = selection_path + expansion_path[1:]
            self._unified_backpropagation(full_path, reward)


            if early_stop_flag:
                logger.info("Early stopping MCTS iterations.")
                break
        max_reward = -1
        best_teriminal_nodes = final_answers[0]['node'] if len(final_answers) >=1 else None
        for fa in final_answers:
            node:Node = fa['node']
            reward = node.value
            if reward > max_reward:
                max_reward = reward
                best_teriminal_nodes = [fa['node']]
        
        return best_teriminal_nodes, final_answers
    
    def clear(self):

        self.root = None
        self.document_pages = None


    def _best_child(self, node: Node):

        if not node.children:
            return None

        choices = []

        for action, child in node.children.items():
            # if child.visits == 0:
            #     return child
            if child is not None:
                if child.state.is_terminal():
                    continue
                exploit = child.value / child.visits
                explore = self.config['c_param'] * math.sqrt(math.log(node.visits+1) / (child.visits+1))
                uct = exploit + explore
            else:
                exploit = 0.5 
                explore = self.config['c_param'] * math.sqrt(math.log(node.visits+1) / 1)
                uct = exploit + explore
                
            choices.append((uct, (action,child)))
        if choices == []:
            return random.choice(list(node.children.items()))
        
        return max(choices, key=lambda x: x[0])[1]
    
    def _simulate_with_tree_update(self, node: Node) -> tuple:

        current_node = node
        simulation_path = [current_node]
        steps_taken = 0
        
        while (not current_node.state.is_terminal() and 
               steps_taken < self.config['max_simulation_steps']):
            
            action = self._select_simulation_action(current_node)
            existing_child = current_node.get_child_by_action(action)
            
            if existing_child:
                current_node = existing_child
            else:

                try:
                    new_state = self._execute_action(action, current_node.state)
                except Exception as e:
                    logger.error(f"Error executing action {action.__name__}: {e}")
                    
                    # raise e
                current_node = current_node.add_child(action, new_state, is_simulation=True)
            
            simulation_path.append(current_node)
            steps_taken += 1
        
        return current_node, simulation_path
    
    def _get_final_answer(self, state: State, answer_type=None) -> str:
        """Extract the final answer from a terminal state."""
        if state.final_answer is not None:
            return state.final_answer
        if not state.reasoning_steps:
            return "No reasoning steps available."
        
        final_reasoning = "\n".join(state.reasoning_steps)
        visual_insight = state.base_info + "\n".join(state.visual_memory) 
        answer_prompt = f"""
Based on the following reasoning steps, summary a concise final answer to the original question.
Your task is to extract the final answer from the reasoning process, and the related images is also provided for reference.
IMPORTANT NOTICE: Please inlcude the concise final answer in the <answer>...</answer> tags.
If the reasoning does not lead to a clear answer, respond with <answer> not answerable </answer>.
You should check if any assumptions made in the reasoning steps are valid based on the visual information. If any assumptions are invalid, respond with <answer> not answerable </answer>.




        Initial Question: {state.question}
        
        Reasoning Steps:
        {final_reasoning}
        Visual Information: 
        {visual_insight}
        
        """
        
        messages = [
            {"role": "user", "content": answer_prompt}
        ]
        image_contents = []
        page_nums = []
        for img_path in state.candidate_pages:
            if isinstance(img_path, str):
                page_nums.append(get_page_num(img_path))
                with open(img_path, "rb") as f:
                    image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(f.read()).decode('utf-8')}"}})
            elif isinstance(img_path, Image.Image):
                page_nums.append("unknown")
                buffered = io.BytesIO()
                img_path.save(buffered, format="PNG")
                img_data = base64.b64encode(buffered.getvalue()).decode('utf-8')
                image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}})
            elif isinstance(img_path, int):
                img = pdf_pages_to_images(self.document, [img_path])
                buffered = io.BytesIO()
                img.save(buffered, format="PNG")
                img_data = base64.b64encode(buffered.getvalue()).decode('utf-8')
                image_contents.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}})
                page_nums.append(img_path)
            else:
                logger.error(f"Unsupported img_path type: {type(img_path)}")
                raise ValueError(f"Unsupported img_path type: {type(img_path)}")        
            
        messages = [
            {"role": "user", "content": [{"type": "text", "text": answer_prompt}, *image_contents]},
        ]
        # final_answer = call_reasoning_model(messages, model=self.reason_model, temperature=0.0, max_tokens=1000)
        # response = self.reason_model.client.chat.completions.create(
        #     model=self.reason_model.model_path,
        #     messages=messages,
        #     max_tokens=self.config.get("max_tokens", 8192),
        #     temperature=0.0,
        # )
        response = self.visual_model.client.chat.completions.create(
            model=self.visual_model.model_path,
            messages=messages,
            max_tokens=self.config.get("max_tokens", 8192)*3,
            temperature=1.0,
        )
        final_answer = response.choices[0].message.content

        # import pdb
        # pdb.set_trace()
        # Extract content inside <answer> tags
        if final_answer is not None and "<answer>" in final_answer and "</answer>" in final_answer:
            start = final_answer.index("<answer>") + len("<answer>")
            end = final_answer.index("</answer>")
            return final_answer[start:end].strip()
        # else:
        #     return ""
        # process if no <answer>...</answer> found
        retry_prompt = f"""
I'm extrating final answer from a reasoning process, but the previous extraction did not follow the required format.
The previous output did not follow the required <answer>...</answer> format.
IF Not answerable, then answer with <answer> not answerable </answer>.
Here is some example formats you should follow:
Example 1:
- Question: Please list the courses that Student A has on Tuesday.
- Answer format: List
- Final Answer:  <answer> ['English', 'Math', 'Geography', 'Physics']. </answer>


Example 2:
- Question: How many students in the school are the first grade?
- Answer format: Int
- Answer: <answer> 480 </answer>

Example 3:
- Question: How many percentage students are Chinese?
- Answer format: Float
- Answer: <answer> 18.3% </answer>


The question is: {state.question}
Answer Format: {answer_type}
Here is your previous output:
{final_answer}

Now, extract ONLY the final answer and return it strictly as:
<answer> ... </answer>
        """
        messages = [
            {"role": "user", "content": retry_prompt}
        ]

        retry_response = self.reason_model.client.chat.completions.create(
            model=self.reason_model.model_path,
            messages=messages,
            max_tokens=self.config.get("max_tokens", 8192),
            temperature=0.0,
        )

        retry_output = retry_response.choices[0].message.content
        if "<answer>" in retry_output and "</answer>" in retry_output:
            start = retry_output.index("<answer>") + len("<answer>")
            end = retry_output.index("</answer>")
            return retry_output[start:end].strip()

        return final_answer.strip()

    def _expand_node(self, node: Node, expand_action=None) -> Node:
        """Expand a node by selecting and executing an untried action."""
        # untried_actions = [action for action in ACTIONS 
        #                   if action.__name__ not in node.children ]
        if expand_action is None:
            untried_actions =[]
            for action in ACTIONS:
                if action.__name__ in node.children and node.children[action.__name__] is None:
                    untried_actions.append(action)
            # get_visual_insight should be followed by reasoning_step
            # refine_and_retrieve should be followed by get_visual_insight

            # untried_actions_filtered = []
            # for action in untried_actions:
            # if node.state.reasoning_steps is not None and len(node.state.reasoning_steps) < 2:
            #     untried_actions = [a for a in untried_actions if a == reasoning_step]
            # elif node.action_taken == get_visual_insight.__name__:
            #     untried_actions = [a for a in untried_actions if a == reasoning_step]
            # elif node.action_taken == refine_and_retrieve.__name__:
            #     untried_actions = [a for a in untried_actions if a == get_visual_insight]
                
            # 1702 may be problem
            if not untried_actions:
                logger.warning("No untried actions available")
                return node
            action = random.choice(untried_actions, )
        else:
            if isinstance(expand_action, str):
                action = NAME2ACTION[expand_action]
            else:
                action = expand_action
        
        # Randomly select an untried action
        # if action is tried
        if action.__name__ in node.children and node.children[action.__name__] is not None:
            return node.get_child_by_action(action)

        # Execute action
        try:
            new_state = self._execute_action(action, node.state)
        except Exception as e:
            logger.error(f"Error executing action {action.__name__}: {e}")
            raise e
        
        child = Node(new_state, parent=node, action_taken=action.__name__)
        node.children[action.__name__] = child
        
        # logger.info(f"Expanded node with action: {action.__name__}")
        
        return child

    def _evaluate_terminal_state(self, terminal_state: State, alpha=0.5) -> float:
        """Evaluate a terminal state."""
        # Evidence Verification Score
        
        evidence_score = self._get_evidence_verification_score(terminal_state)

        # visual score = max(page_score)
        page_scores = []
        for page, score in terminal_state.scoring_history.items():
            page_scores.append(score)
        visual_score = max(page_scores) if page_scores else 0.0
        # visual_score = 0
        return alpha * visual_score + (1 - alpha) * evidence_score

        return evidence_score

        # answerable check
        answerable_check = 1.0
        
        if not terminal_state.is_terminal():
            answerable_check = 0.0
        elif terminal_state.final_answer is not None and check_unanswerable(terminal_state.final_answer):
            if terminal_state.value.get("reasoning_step", 0) > 0:
                answerable_check = 0.0
            else:
                answerable_check = -1.0  
            
        reason_process_value = 0.0 if terminal_state.value.get("reasoning_step", 0.0)==0.0 else 1.0
        # Cost Penalty
        cost_penalty = min(1.0, terminal_state.cost / self.config['cost_budget'])
        
        # Combined score
        total_score = (
            0.3 * evidence_score +
            0.5 * answerable_check +
            0.4 * reason_process_value +
            - 0.2 * cost_penalty
        )
        
        return total_score
    
    def _unified_backpropagation(self, path: list, reward: float, instructions: str = None):
        """Unified backpropagation along the search path."""
        for i, node in enumerate(reversed(path)):
            distance_from_terminal = i
            decayed_reward = reward * (self.config['decay_factor'] ** distance_from_terminal)
            
            node.visits += 1
            node.value += (decayed_reward - node.value) / node.visits
            # node = Node(node.state, parent=node.parent, action_taken=node.action_taken
            #             )
            node.state.scoring_history.update(path[-1].state.scoring_history)
            # node.state.instructions.append(instructions) if instructions else None
    
    def _select_simulation_action(self, node: Node):
        
        return self._get_policy_action(node)

        if node.state.actions_taken[-1] == reasoning_step.__name__:


            return random.choices([get_visual_insight, refine_and_retrieve], weights=[0.5, 0.5])[0]
                
        if reasoning_step.__name__ in node.children and node.children[reasoning_step.__name__] is None:
            return reasoning_step
        else:
            return NAME2ACTION[random.choice(list(node.children.keys()))]
        
    def _get_policy_action(self, node: Node) -> dict:
        
        reason_info = node.state.reasoning_steps[-1] if node.state.reasoning_steps else ""
        visual_info = "\n".join(node.state.visual_memory) if node.state.visual_memory else ""
        prompt = f"""
Given the current reasoning step and visual insights, determine which action (answer in option A, B, or C) is most promising to take next in order to effectively answer the question.
Current Question: {node.state.question}
Last Reasoning Step: {reason_info}
Visual Insights: {visual_info}
Here is the list of possible actions:
A: Reason, Update Intents and Generate New Clues,
B: Get Visual Insight, 
C: Refine Retrieval, reformulate the query and retrieve new candidate pages.
Answer only with the letter corresponding to the most promising action (A, B, or C).
"""   
        messages = [{"role": "user", "content": prompt}]
        try:
            response = self.reason_model.client.chat.completions.create(
                model=self.reason_model.model_path,
                messages=messages,
                max_tokens=1,
                temperature=0.0,
                logprobs=True,
                top_logprobs=5,
                extra_body={"add_generation_prompt": False, "continue_final_message": True,}
            )

            action_weights = process_action_selection_logprobs(response)
            select_action = random.choices([reasoning_step, get_visual_insight, refine_and_retrieve], weights=[action_weights.get("reasoning_step", 0.33), action_weights.get("get_visual_insight", 0.33), action_weights.get("refine_and_retrieve", 0.34)])[0]
            return select_action
            
        except Exception as e:
            logger.error(f"Error in action selection scoring: {e}")
            return {"reasoning_step": 0.33, "get_visual_insight": 0.33, "refine_and_retrieve": 0.34}
    
        

    def _find_best_terminal_path(self, root: Node) -> Node:
        """Find the best terminal path in the search tree."""
        best_terminal_node = None
        best_value = -1
        
        def dfs_find_terminal(node, depth=0):
            nonlocal best_terminal_node, best_value
            
            if node.state.is_terminal():
                node_score = node.value + 0.1 * math.log(node.visits + 1)
                if node_score > best_value:
                    best_value = node_score
                    best_terminal_node = node
                return
            
            for child in node.children.values():
                dfs_find_terminal(child, depth + 1)
        
        dfs_find_terminal(root)
        
        if best_terminal_node:
            return best_terminal_node
        else:
            return self._find_most_promising_node(root)
    
    def _find_most_promising_node(self, root: Node) -> Node:
        """Find the most promising node in the search tree."""
        def node_promise_score(node):
            if node.visits == 0:
                return 0
            return node.value / node.visits + 0.1 * math.log(node.visits)
        
        best_node = root
        best_score = node_promise_score(root)
        
        def dfs_find_best(node):
            nonlocal best_node, best_score
            
            score = node_promise_score(node)
            if score > best_score:
                best_score = score
                best_node = node
            
            for child in node.children.values():
                dfs_find_best(child)
        
        dfs_find_best(root)
        return best_node
    
    def _get_evidence_verification_score(self, state: State) -> float:
        """Compute the Evidence Verification score."""
        if not state.visual_memory:
            return 0.5
        
        reasoning_content = "\n\n".join(state.reasoning_steps)
        
        prompt = f"""Please evaluate whether the reasoning and conclusions below are well-supported by the provided visual evidence.

        Question: {state.question}

        Visual Evidence Available:
        {'\n'.join([f"- {insight}" for insight in state.visual_memory])}

        Reasoning and Conclusions:
        {reasoning_content}

        Rate how well the visual evidence supports the reasoning on a scale:
        A: Well supported - The visual evidence strongly supports the reasoning and conclusions
        B: Partially supported - Some parts are supported but some claims lack visual evidence  
        C: Poorly supported - Most reasoning is not supported by the available visual evidence
        D: Not supported - The reasoning contradicts or ignores the visual evidence

        Answer only with the letter (A, B, C, or D).
        """

        prompt = f"""
        Please evaluate the reasoning process based on the visual evidence.

        Rate how well the reasoning process and :
        A: Well Reasoned - The reasoning process leads to a clear conclusion, and the conclusion is strongly supported by the visual evidence.
        B: Partially Reasoned - The reasoning contains some logical elements and partially addresses the question, but it may include gaps, minor inaccuracies, unsupported assumptions, or incomplete analysis.
        C: Poorly Reasoned -  The reasoning is unclear, illogical, or largely irrelevant.
        

        Question: {state.question}

        Visual Evidence Available:
        {'\n'.join([f"- {insight}" for insight in state.visual_memory])}

        Reasoning and Conclusions:
        {reasoning_content}


        Answer only with the letter (A, B or C).
        """

        messages = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": "<think> I think the rate letter is: "} 
                    ]
        
        try:
            response = self.reason_model.client.chat.completions.create(
                model=self.reason_model.model_path,
                messages=messages,
                max_tokens=1,
                temperature=0.0,
                logprobs=True,
                top_logprobs=5,
                extra_body={"add_generation_prompt": False, "continue_final_message": True,}
            )
            
            return process_evidence_logprobs(response)
            
        except Exception as e:
            logger.error(f"Error in evidence verification scoring: {e}")
            return 0.5
     
    def print_search_tree(self, node: Node, depth=0, max_depth=10):
        """Print the search tree structure for debugging."""
        if depth > max_depth:
            return
        
        indent = "  " * depth
        # node_type = "SIM" if node.is_simulation_node else "SEL"
        action = node.action_taken.__name__ if node.action_taken else "ROOT"
        
        print(f"{indent} {action} (visits: {node.visits}, value: {node.value:.3f})")
        
        for child in node.children.values():
            self.print_search_tree(child, depth + 1, max_depth)

# ============================
# Keep legacy function for backward compatibility
# ============================

def mcts_unified(root_state, visual_model: BaseModel=default_visual_model, reason_model: BaseModel=default_reason_model, iterations=30):
    """Backward-compatible MCTS entry function."""
    mcts_manager = ActionPlanner(
        visual_model=visual_model,
        reason_model=reason_model,
        config={'iterations': iterations}
    )
    
    # Extract question and document pages from root_state
    return mcts_manager.run_mcts(root_state.question, root_state.document_pages)







# ============================
# Example Usage
# ============================



if __name__ == "__main__":
    question = ""  # Example question
    document = ""  # Example PDF filename
    defalut_doc_folder = ""  # Directory containing PDF documents
    default_page_folder = ""  # Directory containing rendered document page images

    document_path = os.path.join(defalut_doc_folder, document)
    doc_name = os.path.splitext(os.path.basename(document_path))[0]
    doc_name = doc_name.removesuffix(".pdf")


    
    # Load document pages
    from PyPDF2 import PdfReader
    reader = PdfReader(open(os.path.join(defalut_doc_folder, document), "rb"))
    num_pages = len(reader.pages)
    print(f"Document has {num_pages} pages.")
    document_pages = [os.path.join(default_page_folder, f"{doc_name}_{i+1}.png") for i in range(num_pages)]

    
    # init_state = State(question, candidate_pages)
    mcts_manager = ActionPlanner()
    
    final_state = mcts_manager.run_mcts(question, document_pages)

    print("Final Reasoning Steps:")
    for step in final_state.reasoning_steps:
        print(step)
    print("Final Answer:")
    mcts_manager.print_search_tree()

    


    