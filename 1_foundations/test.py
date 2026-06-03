# import sys

# print(sys.version)
# print(sys.executable)

import os
from openai import OpenAI
from dotenv import load_dotenv
from IPython.display import Markdown, display


load_dotenv(override=True)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
google_api_key = os.getenv("GOOGLE_API_KEY")

gemini = OpenAI(base_url=GEMINI_BASE_URL, api_key=google_api_key)

response = gemini.chat.completions.create(
    model="gemini-2.5-flash-lite",
    messages=[{"role": "user", "content": "what is 2+2?"}],
)

# Whole response
print(response)
print(response.model_dump_json(indent=2))

# Final answer after filter
print(response.choices[0].message.content)
display(Markdown(response.choices[0].message.content))
