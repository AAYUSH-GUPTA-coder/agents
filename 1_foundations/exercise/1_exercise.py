import os
from openai import OpenAI
from dotenv import load_dotenv
from IPython.display import Markdown, display

# Import .env file variables
load_dotenv(override=True)

# Setting Google Gemini
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
google_api_key = os.getenv("GOOGLE_API_KEY")

# Create new instance
gemini = OpenAI(base_url=GEMINI_BASE_URL, api_key=google_api_key)

# 1. select the buisness area
business_area = gemini.chat.completions.create(
    model="gemini-2.5-flash-lite",
    messages=[
        {
            "role": "user",
            "content": """
    You are an AI startup strategist. Identify one business area that is highly suitable for an Agentic AI startup.

    Return valid JSON only:
{ 
  "industry": "",
  "reason": ""
}
               """,
        }
    ],
)

display(Markdown(business_area.choices[0].message.content))

# 2. Get the Pain point of the Industry
pain_point = gemini.chat.completions.create(
    model="gemini-2.5-flash-lite",
    messages=[
        {
            "role": "user",
            "content": """
    For this industry:

{business_area.choices[0].message.content}

Identify one high-value pain point.

Return valid JSON only:

{
  "problem": "",
  "reason": "",
  "current_workflow": ""
}
               """,
        }
    ],
)

display(Markdown(pain_point.choices[0].message.content))

# 3. Solution
solution = gemini.chat.completions.create(
    model="gemini-2.5-flash-lite",
    messages=[
        {
            "role": "user",
            "content": """
            You are an AI systems architect.

For the following problem:

{pain_point.choices[0].message.content}

Design an Agentic AI solution.

Return valid JSON only:

{
  "solution_name": "",
  "description": "",
  "agent_tasks": [],
  "users": "",
  "business_model": ""
}

""",
        }
    ],
)

display(Markdown(solution.choices[0].message.content))
