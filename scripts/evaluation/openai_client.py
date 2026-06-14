import os
from openai import OpenAI

class OpenAIClient:
    def __init__(self, model_id="gpt-4o-mini"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY no está definido")

        self.client = OpenAI(api_key=api_key)
        self.model_id = model_id

    def generate_response(self, user_input: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": user_input},
            ],
            temperature=0.0,
            max_tokens=400,
        )
        return response.choices[0].message.content.strip()
