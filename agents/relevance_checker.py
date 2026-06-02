from groq import Groq
from config.settings import settings
import logging

logger = logging.getLogger(__name__)


class RelevanceChecker:
    def __init__(self):
        self.client = Groq(
            api_key=settings.groq_api_key
        )

        self.model_name = "llama-3.3-70b-versatile"

    def check(self, question: str, retriever, k=3) -> str:
        """
        Retrieves top-k document chunks and classifies whether
        they can answer the user's question.

        Returns:
            CAN_ANSWER
            PARTIAL
            NO_MATCH
        """

        logger.debug(
            f"RelevanceChecker.check called with question='{question}' and k={k}"
        )

        # Retrieve top documents
        top_docs = retriever.invoke(question)

        if not top_docs:
            logger.debug(
                "No documents returned from retriever. Returning NO_MATCH."
            )
            return "NO_MATCH"

        # Combine top-k chunks
        document_content = "\n\n".join(
            doc.page_content for doc in top_docs[:k]
        )

        prompt = f"""
        You are a document relevance classifier.

        Your task is to determine whether the provided passages contain enough information
        to answer the user's question.

        Return ONLY one of these labels:

        CAN_ANSWER
        PARTIAL
        NO_MATCH

        Definitions:

        CAN_ANSWER
        - The passages contain enough information to fully answer the question.

        PARTIAL
        - The passages discuss the topic or contain some relevant information
        but are insufficient for a complete answer.

        NO_MATCH
        - The passages are unrelated to the question.

        Question:
        {question}

        Passages:
        {document_content}

        Classification:
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0,
                max_tokens=5,
                top_p=1,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict classifier. "
                            "Respond with ONLY one label: "
                            "CAN_ANSWER, PARTIAL, or NO_MATCH."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
            )

            llm_response = (
                response.choices[0]
                .message.content.strip()
                .upper()
            )

            logger.debug(f"Raw LLM response: {llm_response}")

        except Exception as e:
            logger.error(f"Error during Groq inference: {e}")
            return "NO_MATCH"

        # Clean response
        llm_response = llm_response.split()[0]

        valid_labels = {
            "CAN_ANSWER",
            "PARTIAL",
            "NO_MATCH",
        }

        if llm_response not in valid_labels:
            logger.warning(
                f"Unexpected response '{llm_response}'. Returning NO_MATCH."
            )
            return "NO_MATCH"

        logger.debug(f"Classification: {llm_response}")

        return llm_response