import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("MY_OPENAI_API_KEY"))

def create_prompt(mu_left, mu_right, task):
    return f"""
EEG Mu-band analysis:
- Left motor cortex mu power: {mu_left:.2f} dB
- Right motor cortex mu power: {mu_right:.2f} dB
- Task: {task}

Explain what this indicates about motor intention.
"""

def generate_explanation(mu_left, mu_right, task):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a neuroscience expert."},
            {"role": "user", "content": create_prompt(mu_left, mu_right, task)}
        ],
        temperature=0.3,
        max_tokens=150
    )
    return response.choices[0].message.content
