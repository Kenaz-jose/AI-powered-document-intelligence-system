from groq import Groq
from typing import Dict, List
from langchain.schema import Document
from config.settings import settings


class ResearchAgent:
    def __init__(self):
        """
        Initialize the ResearchAgent with Groq + Llama.
        """

        print("Initializing ResearchAgent with Groq...")

        self.client = Groq(
            api_key=settings.groq_api_key
        )

        self.model_name = "llama-3.3-70b-versatile"

        print("Groq client initialized successfully.")

    def sanitize_response(self, response_text: str) -> str:
        """
        Remove unnecessary whitespace.
        """
        return response_text.strip()

    def generate_prompt(self, question: str, context: str) -> str:
        """
        Generate a structured prompt for answering questions.
        """

        prompt = f"""
        You are an AI assistant designed to answer questions using ONLY the provided context.

        Instructions:
        - Use only information found in the context.
        - Do not make up information.
        - If the answer cannot be found in the context, say so.
        - Be clear, concise, and factual.
        - Return as much relevant information as available.

        Question:
        {question}

        Context:
        {context}

        Answer:
        """
        return prompt

    def generate(self, question: str, documents: List[Document]) -> Dict:
        """
        Generate an answer from retrieved documents.
        """

        print(
            f"ResearchAgent.generate called with question='{question}' "
            f"and {len(documents)} documents."
        )

        # Combine retrieved chunks
        context = "\n\n".join(
            doc.page_content for doc in documents
        )

        print(
            f"Combined context length: "
            f"{len(context)} characters."
        )

        # Create prompt
        prompt = self.generate_prompt(
            question,
            context
        )

        print("Prompt created.")

        try:
            print("Sending request to Groq...")

            response = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.3,
                max_tokens=300,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful research assistant. "
                            "Answer only using the provided context."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
            )

            print("Response received.")

        except Exception as e:
            print(f"Error during model inference: {e}")
            raise RuntimeError(
                "Failed to generate answer due to a model error."
            ) from e

        # Extract response
        try:
            llm_response = (
                response.choices[0]
                .message.content
                .strip()
            )

            print(f"Raw LLM response:\n{llm_response}")

        except Exception as e:
            print(f"Unexpected response structure: {e}")

            llm_response = (
                "I cannot answer this question "
                "based on the provided documents."
            )

        # Clean response
        draft_answer = (
            self.sanitize_response(llm_response)
            if llm_response
            else "I cannot answer this question based on the provided documents."
        )

        print(f"Generated answer: {draft_answer}")

        return {
            "draft_answer": draft_answer,
            "context_used": context,
        }