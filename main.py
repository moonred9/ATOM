
from ast import arg
from openai import OpenAI
from components.planner import ActionPlanner, State, Node
from loguru import logger
import os
import sys
import argparse
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
question = ''
caption= ''
logger.add("log_msg/base_local.log", format="{time} {level} {message}", level="INFO")
logger.add(sys.stdout, format="{time} {level} {message}", level="INFO")
def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run local evaluation on the MMLongBench benchmark")
    
    # Basic path arguments
    parser.add_argument("--image_root", type=str, default="",
                        help="Root directory path for document images")
    parser.add_argument("--query_path", type=str, 
                        default="",
                        help="Path to the query data JSON file")
    
    parser.add_argument("--doc_root", type=str, default="",
                    help="Root directory path for documents")
    parser.add_argument("--embedding_root", type=str, default="",
                        help="Root directory path for embeddings")
    # Model-related arguments
    parser.add_argument("--model_type", type=str, default="mcts",
                        choices=["iterative", "base_qwen", "base_llama", "mcts"],
                        help="Model type to use")
    parser.add_argument("--model_path", type=str, default="",
                        help="Model path, only required when using base_qwen or base_llama")
    parser.add_argument("--gpu_id", type=str, default="",
                        help="GPU ID to use")
    
    # Evaluation arguments
    parser.add_argument("--evidence_modes", nargs="+", default=["Ret10"],
                        help="List of evidence modes to process")
    parser.add_argument("--max_items_per_run", type=int, default=500,
                        help="Maximum number of items to process per round (batch)")
    parser.add_argument("--output_prefix", type=str, default="",
                        help="Prefix for output files")
    
    # Whether to use the backup visual model (default: False)
    parser.add_argument("--visual_model_backup", action='store_true',
                        help="Whether to use the backup visual model")
 
    parser.add_argument("--visual_model_url", type=str, default="",
                        help="Base URL for the visual model API")
    parser.add_argument("--visual_model_path", type=str, default="",
                        help="Path or name of the visual model")
    parser.add_argument("--visual_api_key", type=str, default="",
                        help="API key for the visual model")
    
    parser.add_argument("--reason_model_path", type=str, default="",
                        help="Path or name of the reasoning model")
    parser.add_argument("--reason_model_url", type=str, default="",
                        help="Base URL for the reasoning model API")
    parser.add_argument("--reason_api_key", type=str, default="",
                        help="API key for the reasoning model")    

    parser.add_argument("--topk", type=int, default=6, help="Retrieval top-k")
    
    return parser.parse_args()




class PlannerAgent:
    def __init__(self, 
                 doc_root="",
                 page_root="",
                 embedding_root="",
                 max_iterations=50,
                 visual_model=None,
                 reason_model=None,
                 config=None):
        self.doc_root = doc_root
        self.page_root = page_root
        self.embedding_root = embedding_root
        self.max_iterations = max_iterations
        self.mcts_manager = ActionPlanner(visual_model=visual_model, reason_model=reason_model, config=config)

    def run(self, **kwargs):
        
        question = kwargs.get("question", "")
        doc_id = kwargs.get("doc_id", None)

        if not doc_id:
            raise ValueError("❌ doc_id must be provided when using PlannerAgent")
        
        document_path = os.path.join(self.doc_root, doc_id)
        doc_name = os.path.splitext(os.path.basename(document_path))[0]
        page_folder = self.page_root
        embedding_path = os.path.join(self.embedding_root, f"{doc_name}.pt")


        self.mcts_manager.retriever.init_info(
            document_path=document_path,
            query=question,
            page_folder=page_folder,
            page_embedding_path=embedding_path,
        )


        document_pages = None

        final_node, final_answers = self.mcts_manager.run_mcts(
            question=question, 
            document_pages=document_pages,
        )
        if isinstance(final_node, list):
            _node = final_node[0]
            _final_state:State = _node.state
        elif final_node is not None:
            _node = final_node
            _final_state:State = final_node.state
        else:
            final_node = final_answers[1]['node']
            _final_state:State = final_node.state
        
        
        logger.info(f"✅ PlannerAgent completed with {len(final_answers)} answer.")

    
        result = []
        result.append(self.mcts_manager.verify_final_answer(_final_state) if _final_state else None)
        if isinstance(final_node, list):
            for node in final_node:
                final_state:State = node.state  
                res = {
                    "final_answer": final_state.final_answer,
                    "actions": final_state.actions_taken,
                    "base_info": final_state.base_info,
                    "base_visual_conclusion": final_state.base_visual_conclusion,
                    "base_visual_confidence": final_state.base_visual_confidence,
                    "visual_insights": final_state.visual_insights,
                    "refined_questions": final_state.refine_item,
                    "path_insights": final_state.instructions,
                    "reasoning_steps": final_state.reasoning_steps,
                    "used_images": final_state.candidate_pages,
                    "scoring_history": final_state.scoring_history,
                    "node_rewards": node.value,
                    "node_vists": node.visits,
                }
                result.append(res)
            
        elif final_node is not None:

            final_state:State = final_node.state  
            result = [{
                    "final_answer": final_state.final_answer,
                    "actions": final_state.actions_taken,
                    "base_info": final_state.base_info,
                    "base_visual_conclusion": final_state.base_visual_conclusion,
                    "base_visual_confidence": final_state.base_visual_confidence,
                    "visual_insights": final_state.visual_insights,
                    "refined_questions": final_state.refine_item,
                    "path_insights": final_state.instructions,
                    "reasoning_steps": final_state.reasoning_steps,
                    "used_images": final_state.candidate_pages,
                    "scoring_history": final_state.scoring_history,
                    "node_rewards": final_node.value,
                    "node_vists": node.visits,
            }]
        else:
            final_node = final_answers[1]['node']
        if final_answers is not None:
            if not isinstance(final_node, list):
                final_node = [final_node]
            for fa in final_answers:
                
                if fa['node'] in final_node:
                    continue
                else:
                    final_state:State = fa['node'].state  
                    res = {
                        "final_answer": final_state.final_answer,
                        "actions": final_state.actions_taken,
                        "base_info": final_state.base_info,
                        "base_visual_conclusion": final_state.base_visual_conclusion,
                        "base_visual_confidence": final_state.base_visual_confidence,
                        "visual_insights": final_state.visual_insights,
                        "refined_questions": final_state.refine_item,
                        "path_insights": final_state.instructions,
                        "reasoning_steps": final_state.reasoning_steps,
                        "used_images": final_state.candidate_pages,
                        "scoring_history": final_state.scoring_history,
                        "node_rewards": fa['node'].value,
                        "node_vists": fa['node'].visits,
                    }
                    result.append(res)
            result.append({"additional_info": "all answers", "num_answers": len(final_answers)})
        self.mcts_manager.clear()
        return result



def print_state(state: State):
    final_state = state
    result = [{
            "final_answer": final_state.final_answer,
            "actions": final_state.actions_taken,
            "base_info": final_state.base_info,
            "visual_insights": final_state.visual_insights,
            "refined_questions": final_state.refine_item,
            "path_insights": final_state.instructions,
            "reasoning_steps": final_state.reasoning_steps,
            "used_images": final_state.candidate_pages,
            "scoring_history": final_state.scoring_history,
        }]
    for res in result:
        for k, v in res.items():
            print(f"{k}: {v}")
    

def main_local_base_mmlb():
    from dataset_runner import Dataset_Tester
    from components.model import VisualModel, ReasoningModel
    
    args = parse_arguments()

    if args.visual_model_url and args.visual_model_path:
        visual_client = OpenAI(
            base_url=args.visual_model_url,
            api_key=args.visual_api_key
        )
    if args.reason_model_path and args.reason_model_url:
        reason_client = OpenAI(
            base_url=args.reason_model_url,
            api_key=args.reason_api_key
        )
    visual_model = VisualModel(client=visual_client, model_path=args.visual_model_path)
    reason_model = ReasoningModel(client=reason_client, model_path=args.reason_model_path)
    
    default_config = {
        'iterations': 3,
        'c_param': 1.4,
        'max_simulation_steps': 12,
        'k_rollouts': 3,
        'decay_factor': 0.95,
        'cost_budget': 1,
        'max_reasoning_depth': 9,
        'max_visual_insights': 5,
        'visual_threshold': 0.5,
        'max_candidate_pages': 10,   # Maximum number of candidate pages
        'topk': args.topk,
        "max_tokens": 8192*2,
    }
    if args.doc_root and args.embedding_root:
        model = PlannerAgent(doc_root=args.doc_root,
                            page_root=args.image_root,
                            embedding_root=args.embedding_root,
                            visual_model=visual_model,
                            reason_model=reason_model,
                            config=default_config)
    else:
        model = PlannerAgent(visual_model=visual_model, reason_model=reason_model, config=default_config)

    
    


    tester = Dataset_Tester(image_root=args.image_root, model_agent=model, save_interval=1)



    evidence_mode_list = ["Ret10"]
    
    max_items_per_run = 500




    completion_status = {mode: False for mode in evidence_mode_list}

    logger.info("🚀 Starting Round-Robin processing...")
    round_num = 0
    
    while not all(completion_status.values()):
        round_num += 1
        logger.info(f"\n========== Starting Round-Robin Pass #{round_num} ==========")
        
        
        for evidence_mode in evidence_mode_list:
            
            if not completion_status[evidence_mode]:
                logger.info(f"--- Running a batch for [{evidence_mode}] in Pass #{round_num} ---")
                
                
                out_path = f"{args.output_prefix}_{evidence_mode}.json"
                
                is_current_mode_finished = tester.run(
                    query_json=args.query_path,
                    output_path=out_path,
                    evidence_mode=evidence_mode,
                    max_inference_item=max_items_per_run 
                )
                
                
        
                completion_status[evidence_mode] = is_current_mode_finished
                
                if is_current_mode_finished:
                    logger.info(f"🎉 All items for evidence mode [{evidence_mode}] are now complete!")
                else:
                    logger.info(f"✅ Batch finished for [{evidence_mode}]. Will continue in the next pass.")
            else:
        
                logger.info(f"--- Skipping [{evidence_mode}] in Pass #{round_num} (already complete). ---")
        
    logger.info("\n✨✨✨ All modes and all data have been processed successfully! ✨✨✨")

if __name__ == '__main__':
    main_local_base_mmlb()
    

