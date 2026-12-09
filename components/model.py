from loguru import logger
from PIL import Image
import base64
class BaseModel:
    def __init__(self, client, model_path):
        self.client = client
        self.model_path = model_path
        self.debug_info = False  # Whether to print debug info
    
    def get_response(self, prompt) -> str:
        """
        Method to get a model response; must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement this method")


class VisualModel(BaseModel):
    def __init__(self, client, model_path):
        super().__init__(client, model_path)
        self.score_options = {
        "yes": {
            "option": "A",
            "label": "Yes",
            "score": 1.0,
            "tokens": ["A", " A", "a", " a", "Option A", "Yes", "yes", "True", "true"]
        },
        "no": {
            "option": "B",
            "label": "No",
            "score": 0.0,
            "tokens": ["B", " B", "b", " b", "Option B", "No", "no", "False", "false"]
        }
        }


    def get_visual_score(self, question:str, image:str | Image.Image, **kargs):
        

        reason_steps = kargs.get("reason_steps", "")
        visual_insights = kargs.get("visual_insights", "")
        refined_question = kargs.get("refined_question", question)

        if isinstance(image, Image.Image):
            image_content = image
        elif isinstance(image, str):
            with open(image, "rb") as f:
                image_content = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(f.read()).decode('utf-8')}"}}
        
        prompt = f"""
You will receive a question, and an image.
Review the image and assess if the image contain useful information to the quesiton.
Question: {question}

Please answer with A or B:
{self.score_options["yes"]["option"]}: Yes, the image contains relevant information to the question.
{self.score_options["no"]["option"]}: No, the image does not contain relevant information.

Answer only with the option letter ({self.score_options["yes"]["option"]} or {self.score_options["no"]["option"]}).
        """
        if 'think' in self.model_path.lower():
            messages = [
                        {"role": "user", "content": [{"type": "text", "text": prompt}, image_content]},
                        {"role": "assistant", "content": "<think> I think the option is: "},
                    ]
            extra_body={'add_generation_prompt': False, 'continue_final_message': True}
            response = self.client.chat.completions.create(
                model=self.model_path,
                messages=messages,
                max_tokens=5,
                temperature=0.0,
                logprobs=True,
                top_logprobs=20,
                extra_body=extra_body
            )
        elif 'flash' in self.model_path.lower() and 'glm' in self.model_path.lower():
                messages = [
                        {"role": "user", "content": [{"type": "text", "text": prompt}, image_content]},
                        {"role": "assistant", "content": '<|begin_of_box|> I think the option should be: '},
                    ]
                extra_body={'add_generation_prompt': False, 'continue_final_message': True}
                response = self.client.chat.completions.create(
                    model=self.model_path,
                    messages=messages,
                    max_tokens=5,
                    temperature=0.0,
                    logprobs=True,
                    top_logprobs=20,
                    extra_body=extra_body
                )
        else:
            messages = [
                        {"role": "user", "content": [{"type": "text", "text": prompt}, image_content]}
                    ]
                    

            response = self.client.chat.completions.create(
                model=self.model_path,
                messages=messages,
                max_tokens=5,
                temperature=0.0,
                logprobs=True,
                top_logprobs=8,
            )

        score = self.process_logprobs(response)
        return score
    def process_logprobs(self, response, method="average", temp=1.0):

        import numpy as np
        

        token = response.choices[0].logprobs.content[0].token
        token_logprobs = {t.token: t.logprob for t in response.choices[0].logprobs.content[0].top_logprobs}
        if self.debug_info:
            logger.info(f"Original token_logprobs: {token_logprobs}")
        

        yes_tokens = self.score_options["yes"]["tokens"]
        no_tokens = self.score_options["no"]["tokens"]
        

        yes_logprobs = {k: v for k, v in token_logprobs.items() if any(t in k for t in yes_tokens)}
        no_logprobs = {k: v for k, v in token_logprobs.items() if any(t in k for t in no_tokens)}
        

        if not yes_logprobs and not no_logprobs:
            logger.warning("No yes/no tokens found in logprobs, returning 0.5 as default")
            return 1.0
        
        if method == "greedy":

            if any(token == t for t in yes_tokens):
                return 1.0  
            elif any(token == t for t in no_tokens):
                return 0.0  
            else:
                logger.warning(f"Token '{token}' is not recognized as yes/no, defaulting to 0.5")
                return 0.5
        
        elif method == "average":

            yes_probs = {tok: np.exp(lp / temp) for tok, lp in yes_logprobs.items()}
            no_probs = {tok: np.exp(lp / temp) for tok, lp in no_logprobs.items()}
            

            total_yes_prob = sum(yes_probs.values())
            total_no_prob = sum(no_probs.values())
            total_prob = total_yes_prob + total_no_prob
            

            if total_prob > 0:
                normalized_yes_prob = total_yes_prob / total_prob
                normalized_no_prob = total_no_prob / total_prob
            else:
                normalized_yes_prob = 0.5
                normalized_no_prob = 0.5
            

            score = normalized_yes_prob
            if self.debug_info:
                logger.info(f"Yes probability: {normalized_yes_prob}, No probability: {normalized_no_prob}")
                logger.info(f"Final score (need external info probability): {score}")
            
            return score
        
        else:
            raise NotImplementedError("Only 'greedy' and 'average' methods are supported")

class ReasoningModel(BaseModel):
    def __init__(self, client, model_path):
        super().__init__(client, model_path)
