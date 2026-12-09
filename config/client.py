from ray import client
import requests
from openai import OpenAI
import httpx

visual_api_key = ""  # Visual model API key
reason_api_key = ""  # Reasoning model API key

VISUAL_MODEL_URL = ""  # Visual model base URL
VISUAL_MODEL_NAME = ""  # Visual model name

REASON_MODEL_URL = ""  # Reasoning model base URL
REASON_MODEL_NAME = ""  # Reasoning model name
