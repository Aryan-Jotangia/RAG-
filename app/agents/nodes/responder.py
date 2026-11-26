
import logfire

from app.agents.state import AgentState
from app.config import settings
from langchain_openai import ChatOpenAI


# Groq accessed through LiteLLM Gateway
llm = ChatOpenAI(
    model=settings.LITELLM_MODEL,
    api_key=settings.LITELLM_API_KEY,
    base_url=settings.LITELLM_BASE_URL,
    temperature=0.1,
    timeout=60,
    max_retries=2
)


def generate_node(state: AgentState):
    """
    Synthesizes responses using technical documentation
    and conversation history through LiteLLM.
    """

    query = state["current_query"]

    history_str = ""

    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = (
        state["messages"][-1]["content"]
        if state["messages"] else ""
    )

    if query == "CONVERSATIONAL":

        logfire.info("Generating conversational response using memory.")

        prompt = f"""
        You are a friendly and helpful Enterprise AI Assistant.
        Answer the user's latest message using the CONVERSATION HISTORY below.

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        "{user_msg}"
        """

    else:

        logfire.info("Generating technical RAG response.")

        max_context_chars = 25000
        full_context = ""

        for doc in state.get("documents", []):
            if len(full_context) + len(doc) < max_context_chars:
                full_context += doc + "\n\n"
            else:
                logfire.warning("Context truncated.")
                break

        prompt = f"""
        You are a Senior Technical Architect.
        Answer the question using the TECHNICAL CONTEXT provided.

        TECHNICAL CONTEXT:
        {full_context}

        CONVERSATION HISTORY:
        {history_str}

        USER QUESTION:
        "{user_msg}"
        """

    with logfire.span("LLM Synthesis"):

        try:
            response = llm.invoke(prompt)
            content = response.content

            if not isinstance(content, str):
                content = str(content)

            logfire.info("Response generated through Groq via LiteLLM.")

            return {
                "final_answer": content,
                "status": "Response generated.",
                "plan": list(state.get("plan") or [])
                        + ["LLM: Groq via LiteLLM"],
                "messages": [
                    {"role": "assistant", "content": content}
                ]
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed: {e}")
            raise
