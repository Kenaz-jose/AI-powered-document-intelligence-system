import gradio as gr
import hashlib
from typing import List, Dict
import os

from document_processor.file_handler import DocumentProcessor
from retriever.builder import RetrieverBuilder
from agents.workflow import AgentWorkflow
from config import constants, settings
from utils.logging import logger

EXAMPLES = {
    "Google 2024 Environmental Report": {
        "question": "Retrieve the data center PUE efficiency values in Singapore 2nd facility in 2019 and 2022. Also retrieve regional average CFE in Asia pacific in 2023",
        "file_paths": ["examples/google-2024-environmental-report.pdf"]  
    },
    "DeepSeek-R1 Technical Report": {
        "question": "Summarize DeepSeek-R1 model's performance evaluation on all coding tasks against OpenAI o1-mini model",
        "file_paths": ["examples/DeepSeek Technical Report.pdf"]
    }
}

def main():
    processor = DocumentProcessor()
    retriever_builder = RetrieverBuilder()
    workflow = AgentWorkflow()

    # ---------------- UI STYLE ----------------
    css = """
    body {
        background-color: #0b0f19 !important;
    }

    .gradio-container {
        background-color: #0b0f19 !important;
        color: #e5e7eb !important;
    }

    .title {
        font-size: 2em !important;
        text-align: center !important;
        color: #60a5fa;
        font-weight: bold;
    }

    .subtitle {
        text-align: center !important;
        color: #9ca3af;
    }

    /* CHAT BUBBLES */
    .message.user {
        display: flex !important;
        justify-content: flex-end !important;
    }

    .message.user .message-content {
        background-color: #2563eb !important;
        color: white !important;
        padding: 10px 14px !important;
        border-radius: 18px 18px 4px 18px !important;
        max-width: 70% !important;
        margin: 6px 0 !important;
    }

    .message.bot {
        display: flex !important;
        justify-content: flex-start !important;
    }

    .message.bot .message-content {
        background-color: #1f2937 !important;
        color: #e5e7eb !important;
        padding: 10px 14px !important;
        border-radius: 18px 18px 18px 4px !important;
        max-width: 70% !important;
        margin: 6px 0 !important;
    }

    /* INPUT */
    input, textarea {
        background-color: #111827 !important;
        color: white !important;
        border: 1px solid #374151 !important;
        border-radius: 10px !important;
    }

    /* BUTTON */
    button {
        background-color: #6366f1 !important;
        color: white !important;
        border-radius: 10px !important;
        border: none !important;
    }

    button:hover {
        background-color: #4f46e5 !important;
    }
    """

    js = """
    function createGradioAnimation() {
        var container = document.createElement('div');
        container.innerText = "Welcome to DocuMind 🧠";
        container.style.textAlign = "center";
        container.style.fontSize = "24px";
        container.style.color = "#60a5fa";
        container.style.marginBottom = "10px";

        document.querySelector('.gradio-container')
        .prepend(container);
    }
    """

    with gr.Blocks(
        theme=gr.themes.Citrus(),
        title="DocuMind 🧠",
        css=css,
        js=js
    ) as demo:

        gr.Markdown("## DocuMind 🧠", elem_classes="title")
        gr.Markdown("Your AI-powered document intelligence system", elem_classes="subtitle")

        session_state = gr.State({
            "file_hashes": frozenset(),
            "retriever": None
        })

        with gr.Row():
            with gr.Column():
                example_dropdown = gr.Dropdown(
                    label="Select Example",
                    choices=list(EXAMPLES.keys())
                )

                load_example_btn = gr.Button("Load Example")

                files = gr.Files(label="Upload Documents", file_types=constants.ALLOWED_TYPES)
                question = gr.Textbox(label="Ask your question", lines=3)

                submit_btn = gr.Button("Submit 🚀")

            with gr.Column():
                answer_output = gr.Textbox(label="Answer", interactive=False)
                verification_output = gr.Textbox(label="Verification Report")

        def load_example(example_key: str):
            if not example_key or example_key not in EXAMPLES:
                return [], ""

            ex = EXAMPLES[example_key]
            loaded_files = []

            for path in ex["file_paths"]:
                if os.path.exists(path):
                    loaded_files.append(path)
                else:
                    logger.warning(f"File not found: {path}")

            return loaded_files, ex["question"]

        load_example_btn.click(
            fn=load_example,
            inputs=[example_dropdown],
            outputs=[files, question]
        )

        def process_question(question_text: str, uploaded_files: List, state: Dict):
            try:
                if not question_text.strip():
                    raise ValueError("Question cannot be empty")
                if not uploaded_files:
                    raise ValueError("No documents uploaded")

                current_hashes = _get_file_hashes(uploaded_files)

                if state["retriever"] is None or current_hashes != state["file_hashes"]:
                    chunks = processor.process(uploaded_files)
                    retriever = retriever_builder.build_hybrid_retriever(chunks)

                    state.update({
                        "file_hashes": current_hashes,
                        "retriever": retriever
                    })

                result = workflow.full_pipeline(
                    question=question_text,
                    retriever=state["retriever"]
                )

                return result["draft_answer"], result["verification_report"], state

            except Exception as e:
                logger.error(str(e))
                return f"Error: {str(e)}", "", state

        submit_btn.click(
            fn=process_question,
            inputs=[question, files, session_state],
            outputs=[answer_output, verification_output, session_state]
        )

    demo.launch(
        server_name="127.0.0.1",
        server_port=5000,
        share=True,
        inbrowser=True
    )


def _get_file_hashes(uploaded_files: List) -> frozenset:
    hashes = set()
    for file in uploaded_files:
        with open(file.name, "rb") as f:
            hashes.add(hashlib.sha256(f.read()).hexdigest())
    return frozenset(hashes)


if __name__ == "__main__":
    main()