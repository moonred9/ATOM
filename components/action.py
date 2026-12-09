from components.model import BaseModel, VisualModel
from components.retriever import BaseRetriever
from components.node import State, Node
from loguru import logger
from typing import List
import math
from utils.tool import extract_xml_tags_from_str, extract_with_lxml, get_page_num, call_reasoning_model, call_visual_model
import numpy as np



def refine_question(state: State, model: BaseModel, **kargs):

    if not state.reasoning_steps:
        return state.question
    

    last_reasoning = "\n\n".join(state.reasoning_steps)
    question = state.question

    refine_guidance_str = """
## REFINEMENT GUIDANCE
### STEP 1: Entity Identification

Identify all retrieval-relevant entities or targets in the original question.

An entity may be:
- A concrete object, concept, or component
- A keyword or term that may appear in different document pages
- A visual or structural element (e.g., table, figure, chart, region)
- An implicit entity revealed by prior reasoning

List all entities that could independently affect retrieval results.


### STEP 2: Sub-question Generation

For each identified entity, decide whether it should form an independent sub-question.

Decompose the question if:
- Multiple entities are in a parallel (non-dependent) relationship
- Each entity may correspond to different document locations
- Keeping them together would cause retrieval crowding

For each selected entity, generate one sub-question with the following requirements:
- Focus on a single core entity or retrieval target
- Remove unrelated entities and unnecessary context
- Preserve essential constraints (time, scope, conditions)
- Be suitable for direct use in retrieval


### STEP 3: Sub-question Validation

Check each sub-question:
- It must be independently retrievable and answerable
- It must not rely on answers from other sub-questions
- It must not significantly overlap with other sub-questions

Merge or discard sub-questions that violate these rules.


### STEP 4: Reasoning-based Refinement

Use any available reasoning information to refine the sub-questions.

- If a sub-question is already answered by existing reasoning, remove it
- If reasoning reveals new constraints or relationships, update remaining sub-questions accordingly
- Merge sub-questions only if the merged query still targets a single primary retrieval focus

"""


    system_prompt = f"""
## ROLE
You are a Retrieval-Rewriter Operator in a RAG + MCTS reasoning framework.

## OBJECTIVE
Your goal is:
- To rewrite the original question into a retrieval-friendly query (or multiple sub-queries)
- using ONLY the information from the Latest Reasoning and optional Instructions.

{refine_guidance_str}

## STRICT RULES:
1. Never invent new facts. Only use details explicitly present in the Latest Reasoning.
2. You MAY split the question into multiple sub-questions (<=5), but every added detail must be grounded in reasoning.
3. Keep the rewritten question concise and retrieval-oriented.
4. Output MUST use the OUTPUT FORMAT below.

## OUTPUT FORMAT
Single question:
<refined_question>...</refined_question>

Multiple sub-questions:
<refined_question>
<subparts>
<part id="1">...</part>
<part id="2">...</part>
...
</subparts>
</refined_question>

If refinement is impossible:
<cannot_refine>...</cannot_refine>

Do NOT output anything outside these tags.
    """
    user_prompt =f"""
    ## INITIAL USER QUESTION
    {question}

    ## Latest Reasoning
    {last_reasoning}
    
    Please rewrite the question for better retrieval.

    Remember the rules:
    1. Never invent new facts. Only use details explicitly present in the Latest Reasoning.
    2. You MAY split the question into multiple sub-questions (<=5), but every added detail must be grounded in reasoning.
    3. Keep the refined question concise and retrieval-oriented.
    4. Output MUST use the following format:
    """
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    max_token = kargs.get("max_tokens", 8192)
    refined_question = call_reasoning_model(
        messages=messages, 
        model=model,
        temperature=1.0,
        max_tokens=max_token,
        stop_token=None
    )
    extracted_refined_question = extract_with_lxml(refined_question)
    if extracted_refined_question != []:
        return extracted_refined_question

    logger.info("Refined question tags not found. Attempting to reformat the model output into the required tags.")
    first_output = refined_question


    retry_prompt = f"""
    The model's previous output to produce a refined question did not include the required tags.
    Here is the previous output (do NOT add any new facts; only reformat and, if needed, minimally edit wording to make a clear, specific question derived from this content):
    The target format is:

    Single question:
    <refined_question>...</refined_question>

    Multiple sub-questions:
    <refined_question>
    <subparts>
    <part id="1">...</part>
    <part id="2">...</part>
    ...
    </subparts>
    </refined_question>

    Previous output:
    \"\"\"{first_output}\"\"\"

    Please return ONLY the refined question wrapped in <refined_question>...</refined_question> tags and NOTHING else.
    If the previous attempt is unsuitable, try to produce a concise refined question based strictly on the original reasoning and the previous attempt, without inventing new facts.

    """
    retry_out = call_reasoning_model(
        messages=[{"role": "user", "content": retry_prompt}],
        model=model,
        temperature=0.1,  # More deterministic output
        max_tokens=max_token,
        stop_token=None
    )
    
    extracted_refined_question = extract_with_lxml(retry_out)
    if extracted_refined_question != []:
        return extracted_refined_question
    else:
        logger.warning(f"Retry did not produce tags. Output was: {retry_out}")
        return refined_question





def colpali_retrieve(question, topk, retriever:BaseRetriever):
    
    if not question or question.strip() == "":
        return []
    

    retrieved_docs, page_scores = retriever.retrieve(query=question, topk=topk)
    max_search_score = max(page_scores) if page_scores else 1.0
    page_scores = {page: score / max_search_score for page, score in zip(retrieved_docs, page_scores)}
    alpha = 0.5
    page_scores = {page: math.exp(-alpha * idx) for idx, page in enumerate(retrieved_docs)}
    return retrieved_docs, page_scores




def process_consistency_logprobs(response):

    
    score_mapping = {
        "A": 1.0,  # Highly consistent
        " A": 1.0,
        "a": 1.0,
        " a": 1.0,
        "B": 0.8,  # Mostly consistent
        " B": 0.8,
        "b": 0.8,
        " b": 0.8,
        "C": 0.4,  # Partially consistent
        " C": 0.4,
        "c": 0.4,
        " c": 0.4,
        "D": 0.1,  # Inconsistent
        " D": 0.1,
        "d": 0.1,
        " d": 0.1
    }
    
    assert len(response.choices[0].logprobs.content) == 1
    token_logprobs = {t.token: t.logprob for t in response.choices[0].logprobs.content[0].top_logprobs}
    
    relevant_logprobs = {k[1:]: v for k, v in token_logprobs.items() if len(k) > 1 and k[1:] in score_mapping}
    
    if not relevant_logprobs:
        logger.warning("No valid consistency tokens found in logprobs")
        return 0.5
    
    # Weighted average
    import numpy as np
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


def evaluate_answer_consistency(answers, model: BaseModel):
    """
    Evaluate consistency across multiple answers using an LLM.
    """
    
    # Build consistency evaluation prompt
    answers_text = ""
    for i, answer in enumerate(answers, 1):
        answers_text += f"Answer {i}:\n{answer}\n\n"
    
    prompt = f"""Please evaluate the consistency between these answers to the same question:

    {answers_text}

    Rate the consistency level:
    A: Highly consistent - All answers reach the same conclusion with compatible reasoning
    B: Mostly consistent - Answers agree on main points but may differ in details
    C: Partially consistent - Some agreement but notable differences in conclusions  
    D: Inconsistent - Answers contradict each other or reach different conclusions

    Answer only with the letter (A, B, C, or D).
    """

    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "<think> I think the consistency score letter is: "}
        ]
    
    try:
        response = model.client.chat.completions.create(
            model=model.model_path,
            messages=messages,
            max_tokens=1,
            temperature=1.0,
            logprobs=True,
            top_logprobs=4,
            extra_body={"add_generation_prompt": False, "continue_final_message": True,},
        )
        
        score = process_consistency_logprobs(response)
        return score
        
    except Exception as e:
        logger.error(f"Error in consistency evaluation: {e}")
        return 0.5




# ============================
# Action Space
# ============================
def reasoning_step(state: State, model:BaseModel, **kargs):
    # Handling logic for </think> during reasoning:
    # 1. If the output is "some message ...... </think>", set think_overtag to True.
    # 2. If the output is "</think>", retry a few times; if consecutive outputs are all "</think>", treat as case 1.
    # 3. If think_overtag is True, use an LLM to check whether reasoning is complete.
    



    new_state = state.copy()
    max_tokens = kargs.get("max_tokens", 8192)


    messages = state.build_reason_messages()
    step = []
    max_cnt = 1
    cnt = 0
    new_content = call_reasoning_model(messages=messages, model=model, max_tokens=max_tokens, )
    if new_content is None and any([x in new_content for x in ["boxed", "Answer:", "ANSWER:", "\\boxed{", "<final answer>", "</final answer>", "<answer>", "</answer>"]]):
        new_state.terminal_flag = True

    step_str = new_content
    new_state.reasoning_steps.append(step_str)
    new_state.actions_taken.append("reasoning_step")
    if "<answer>" in step_str and "</answer>" in step_str:
        new_state.terminal_flag = True

    return new_state

def get_visual_insight(state: State, model:BaseModel, select_strategy=None, **kargs):
    new_state = state.copy()
    page = state.candidate_pages
    if page is not None:
        messages = new_state.build_visual_messages(page)
        newly_expanded_page = []
        used_page_set = set()
        for p_list in new_state.used_page_history:
            for p in p_list:
                used_page_set.add(p)
        for p in page:
            if p not in used_page_set:
                newly_expanded_page.append(p)
        if newly_expanded_page:
            visual_fact = call_visual_model(messages=new_state.build_visual_fact_messages(newly_expanded_page), model=model, temperature=0.01)
        else:
            visual_fact = ""
        visual_conclusion = call_visual_model(messages=new_state.build_visual_conclusion_messages(page), model=model, temperature=0.01)
        
        if visual_fact.strip() != "":
            new_state.visual_facts.append(visual_fact)
        new_state.visual_conclusions.append(visual_conclusion)
        insight = "#Visual Fact\n" + visual_fact if visual_fact.strip() != "" else ""
        insight += "\n#Visual Conclusion\n" + visual_conclusion
        new_state.visual_insights.append(insight)
    new_state.actions_taken.append("get_visual_insight")
    new_state.used_page_history.append(page)
    return new_state



def select_candidate_page(state: State, model:BaseModel, strategy=None, **kwargs):
    if strategy is None:
        return state.candidate_pages[:5] if state.candidate_pages else None
    elif callable(strategy):
        return strategy(state, model, **kwargs)
    else: 
        raise TypeError("select_strategy must be None or callable")

def scoring_cluster_strategy(state: State, model, max_page_num=6, **kwargs):

    candidate_pages = state.candidate_pages
    if not candidate_pages:
        return None
    
    if not isinstance(model, VisualModel):
        logger.warning("scoring_cluster_strategy need VisualModel")
        return candidate_pages[0] 
    
    

    question = state.get_asked_question()
    refined_question  = state.refine_item[-1] if state.refine_item else question

    # reasoning_context = "\n\n".join(state.reasoning_steps) if state.reasoning_steps else ""
    



    scores = []
    for page in candidate_pages:
        try:
            if page in state.scoring_history and state.scoring_history[page] != 0.0:
                score = state.scoring_history[page]
            else:
                score = model.get_visual_score(
                    question=question,
                    image=page,
                    refined_question=refined_question,
                )
                state.scoring_history[page] = score
            if isinstance(score, str):
                try:
                    score = float(score)
                except ValueError:
                    score = 0.0
            scores.append((page, score))
        except Exception as e:
            logger.error(f"Error scoring page {page}: {e}")
            scores.append((page, 0.0))
    
    

    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
    score_values = [s[1] for s in scores]
    if len(score_values) > 1:
        try:
            sorted_scores = np.sort(score_values)
            gaps = np.diff(sorted_scores)
            max_gap_idx = np.argmax(gaps)
            threshold = min(sorted_scores[max_gap_idx], sorted_scores[max_gap_idx + 1])
            

            if gaps[max_gap_idx] < kwargs.get("min_gap", 0.1):
                backup_threshold = kwargs.get("backup_threshold", 0.5)
                threshold = min(threshold, backup_threshold)
        except Exception as e:
            logger.error(f"Gap-based clustering calculation failed: {e}")
            threshold = kwargs.get("default_threshold", 0.6)
    else:
        threshold = score_values[0] - 0.01 if score_values else 0.0
    
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)


    for page, score in sorted_scores:
        state.scoring_history[page] = score

    selected_pages = [page for page, score in sorted_scores if score >= threshold]
    

    if not selected_pages and sorted_scores:
        selected_pages = [sorted_scores[0][0]]
    
    return selected_pages[:max_page_num]
    


def refine_and_retrieve(state: State, model:BaseModel, **kargs):
    new_state = state.copy()
    refined_q = refine_question(state=state, model=model, **kargs)
    new_pages_set = set(state.candidate_pages)
    topk = kargs.get("topk", 10)

    if isinstance(refined_q, list):
        for q in refined_q:
            if q.strip() == "":
                continue
            new_pages, page_scores = colpali_retrieve(question=q, topk=topk,)
            for page_name in page_scores.keys():
                new_state.search_score_history[page_name] = page_scores[page_name] if page_name not in new_state.search_score_history else max(new_state.search_score_history[page_name], page_scores[page_name])
            new_pages_set.update(new_pages)
    elif isinstance(refined_q, str):
        new_pages, page_scores = colpali_retrieve(question=refined_q, topk=topk,)
        new_pages_set.update(new_pages)
        for page_name in page_scores.keys():
                new_state.search_score_history[page_name] = page_scores[page_name] if page_name not in new_state.search_score_history else max(new_state.search_score_history[page_name], page_scores[page_name])
    else:
        logger.error("RETRIEVE NOTHING DUE TO FOLLOWING ERROR: refined_q should be str or list of str")


    unique_new_pages = list(new_pages_set)
    new_state.candidate_pages=unique_new_pages
    new_state.actions_taken.append("refine_and_retrieve")

    new_state.refine_item.append(refined_q)

    visual_model = kargs.get("visual_model", None)
    max_page_num = kargs.get("state_max_page_num", 5)
    selected_pages = scoring_cluster_strategy(state=new_state, model=visual_model, max_page_num=max_page_num)

    selected_bar = new_state.search_score_history[selected_pages[0]] + new_state.scoring_history.get(selected_pages[0], 0.0)
    for page in new_state.search_score_history.keys():
        if page not in selected_pages:
            page_sore = new_state.search_score_history[page] + new_state.scoring_history.get(page, 0.0)
            if page_sore >= selected_bar:
                selected_pages.append(page)
    if len(selected_pages) > kargs.get("max_candidate_pages", 10):
        selected_pages = selected_pages[:kargs.get("max_candidate_pages", 10)]

    new_state.candidate_pages = selected_pages

    return new_state

ACTIONS = [reasoning_step, get_visual_insight, refine_and_retrieve]
NAME2ACTION = {action.__name__: action for action in ACTIONS}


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







