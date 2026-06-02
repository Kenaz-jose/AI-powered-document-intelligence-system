from groq import Groq
from typing import Dict, List
from langchain.schema import Document
from config.settings import settings

class VerificationAgent:
    def __init__(self):
        """
        Initialize VerificationAgent with Groq.
        """

        print("Initializing VerificationAgent with Groq...")

        self.client = Groq(
            api_key=settings.groq_api_key
        )

        self.model_name = "llama-3.3-70b-versatile"

        print("Groq client initialized successfully.")

    def sanitize_response(self, response_text: str) -> str:
        return response_text.strip()

    def generate_prompt(self, answer: str, context: str) -> str:
        """
        Generate a prompt for answer verification.
        """

        return f"""
        You are an AI assistant designed to verify the accuracy of answers using ONLY the provided context.

        Instructions:
        - Verify the answer against the context.
        - Do not use outside knowledge.
        - Respond EXACTLY in the following format.

        Format:

        Supported: YES/NO
        Unsupported Claims: [item1, item2, ...]
        Contradictions: [item1, item2, ...]
        Relevant: YES/NO
        Additional Details: [details]

        Answer:
        {answer}

        Context:
        {context}
        """

    def parse_verification_response(self, response_text: str) -> Dict:

        try:
            lines = response_text.split("\n")
            verification = {}

            for line in lines:

                if ":" not in line:
                    continue

                key, value = line.split(":", 1)

                key = key.strip().title()
                value = value.strip()

                if key in {
                    "Supported",
                    "Unsupported Claims",
                    "Contradictions",
                    "Relevant",
                    "Additional Details",
                }:

                    if key in {
                        "Unsupported Claims",
                        "Contradictions",
                    }:

                        if (
                            value.startswith("[")
                            and value.endswith("]")
                        ):

                            items = value[1:-1].split(",")

                            verification[key] = [
                                item.strip()
                                .strip('"')
                                .strip("'")
                                for item in items
                                if item.strip()
                            ]
                        else:
                            verification[key] = []

                    elif key == "Additional Details":
                        verification[key] = value

                    else:
                        verification[key] = value.upper()

            # Ensure all keys exist
            defaults = {
                "Supported": "NO",
                "Unsupported Claims": [],
                "Contradictions": [],
                "Relevant": "NO",
                "Additional Details": "",
            }

            for key, value in defaults.items():
                verification.setdefault(key, value)

            return verification

        except Exception as e:
            print(f"Error parsing response: {e}")
            return None

    def format_verification_report(self,verification: Dict,) -> str:

        report = (
            f"**Supported:** {verification['Supported']}\n"
        )

        report += (
            f"**Unsupported Claims:** "
            f"{', '.join(verification['Unsupported Claims']) or 'None'}\n"
        )

        report += (
            f"**Contradictions:** "
            f"{', '.join(verification['Contradictions']) or 'None'}\n"
        )

        report += (
            f"**Relevant:** "
            f"{verification['Relevant']}\n"
        )

        report += (
            f"**Additional Details:** "
            f"{verification['Additional Details'] or 'None'}"
        )

        return report

    def check(self,answer: str,documents: List[Document],) -> Dict:

        print(
            f"VerificationAgent.check called with "
            f"{len(documents)} documents."
        )

        context = "\n\n".join(
            doc.page_content
            for doc in documents
        )

        print(
            f"Combined context length: "
            f"{len(context)} characters."
        )

        prompt = self.generate_prompt(
            answer,
            context,
        )

        try:

            response = (
                self.client.chat.completions.create(
                    model=self.model_name,
                    temperature=0,
                    max_tokens=200,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a strict fact verification assistant. "
                                "Use only the provided context."
                            ),
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ],
                )
            )

        except Exception as e:
            print(f"Groq Error: {e}")

            raise RuntimeError(
                "Failed to verify answer."
            ) from e

        try:

            llm_response = (
                response.choices[0]
                .message.content
                .strip()
            )

            print(
                f"Raw verification response:\n"
                f"{llm_response}"
            )

        except Exception as e:

            print(
                f"Unexpected response structure: {e}"
            )

            llm_response = ""

        sanitized_response = (
            self.sanitize_response(
                llm_response
            )
            if llm_response
            else ""
        )

        if not sanitized_response:

            verification = {
                "Supported": "NO",
                "Unsupported Claims": [],
                "Contradictions": [],
                "Relevant": "NO",
                "Additional Details":
                    "Empty response from model.",
            }

        else:

            verification = (
                self.parse_verification_response(
                    sanitized_response
                )
            )

            if verification is None:

                verification = {
                    "Supported": "NO",
                    "Unsupported Claims": [],
                    "Contradictions": [],
                    "Relevant": "NO",
                    "Additional Details":
                        "Failed to parse response.",
                }

        verification_report = (
            self.format_verification_report(
                verification
            )
        )

        return {
            "verification_report":
                verification_report,
            "context_used":
                context,
        }