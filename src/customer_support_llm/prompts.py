"""Settings shared by training and the chatbot, without heavy imports.

The Streamlit app imports this file: it must not need torch or transformers.
"""

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# The same system message is used for training and for answering.
SYSTEM_PROMPT = (
    "You are a helpful customer support assistant for an online store. "
    "Answer politely and clearly. Do not invent order or payment details."
)
