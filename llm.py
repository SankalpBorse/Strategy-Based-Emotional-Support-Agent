import os
from dotenv import load_dotenv

# Gemini SDK
import google.generativeai as genai

# Groq SDK
from groq import Groq

load_dotenv()


class LLMResponseGenerator:
    """
    Unified LLM response generator.
    Supports:
    - Gemini (1.5 Flash / 2.5)
    - Groq (LLaMA 3.x)
    """

    def __init__(
        self,
        use_gemini: bool = True,
        gemini_model: str = "gemini-2.5-pro",
        groq_model: str = "meta-llama/llama-4-maverick-17b-128e-instruct",
        temperature: float = 0.5,
        max_tokens: int = 1024
    ):
        self.use_gemini = use_gemini
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.gemini_model_name = gemini_model

        if self.use_gemini:
            if not self.gemini_api_key:
                raise ValueError("GEMINI_API_KEY not found in environment.")

            genai.configure(api_key=self.gemini_api_key)
            self.gemini_model = genai.GenerativeModel(self.gemini_model_name)

        else:
            self.groq_api_key = os.getenv("GROQ_API_KEY")
            self.groq_model_name = groq_model

            if not self.groq_api_key:
                raise ValueError("GROQ_API_KEY not found in environment.")

            self.groq_client = Groq(api_key=self.groq_api_key)

    def generate_response(self, prompt: str) -> str:
        if self.use_gemini:
            return self._generate_gemini(prompt)
        else:
            return self._generate_groq(prompt)

    def _generate_gemini(self, prompt: str) -> str:
        try:
            response = self.gemini_model.generate_content(
                prompt,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens
                }
            )
            return response.text.strip()

        except Exception as e:
            return f"[Gemini Error] {str(e)}"

    def _generate_groq(self, prompt: str) -> str:
        try:
            completion = self.groq_client.chat.completions.create(
                model=self.groq_model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful Therapist"},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            return completion.choices[0].message.content.strip()

        except Exception as e:
            return f"[Groq Error] {str(e)}"


def main():

    USE_GEMINI = False 

    generator = LLMResponseGenerator(
        use_gemini=USE_GEMINI,
        gemini_model="gemini-2.5-flash-lite",
        groq_model="llama-3.3-70b-versatile",
        temperature=0.6,
        max_tokens=512
    )

    print("\n=== LLM Response Generator ===")
    print("Type 'exit' to quit.\n")

    while True:
        user_prompt = input("User Prompt: ")
        if user_prompt.lower() == "exit":
            break

        response = generator.generate_response(user_prompt)
        print("\nLLM Response:")
        print(response)
        print("-" * 50)


if __name__ == "__main__":
    main()