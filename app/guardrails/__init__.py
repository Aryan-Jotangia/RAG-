
import logging
from pathlib import Path

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType

from app.config import settings

logger = logging.getLogger(__name__)

GUARDRAILS_DIR = Path(__file__).resolve().parent

_rails = None


def initialize_rails():
    """Load NeMo Guardrails once when FastAPI starts."""
    global _rails

    if _rails is not None:
        return

    config = RailsConfig.from_path(str(GUARDRAILS_DIR))

    # Use the configured LiteLLM address.
    # Locally this is localhost:4000; in Docker it will be litellm:4000.
    for model in config.models or []:
        if getattr(model, "type", None) == "main":
            parameters = dict(model.parameters or {})
            parameters["base_url"] = settings.LITELLM_BASE_URL
            model.parameters = parameters
            break

    _rails = LLMRails(config)

    logger.info("NeMo Guardrails initialized successfully.")


def _get_rails():
    if _rails is None:
        initialize_rails()

    return _rails


def guard(user_input: str) -> tuple[bool, str | None]:
    """Check user input before it reaches LangGraph."""
    try:
        rails = _get_rails()

        result = rails.check(
            messages=[{"role": "user", "content": user_input}],
            rail_types=[RailType.INPUT]
        )

        if result.status == RailStatus.BLOCKED:
            logger.warning("User input blocked by NeMo Guardrails.")
            return True, result.content or "Your request was blocked by the safety policy."

        return False, None

    except Exception:
        logger.exception("NeMo input guardrail check failed.")
        return True, (
            "The safety validation service is currently unavailable. "
            "Please try again later."
        )


def guard_output(bot_response: str) -> tuple[bool, str | None]:
    """Check the generated response before returning it to the user."""
    try:
        rails = _get_rails()

        result = rails.check(
            messages=[{"role": "assistant", "content": bot_response}],
            rail_types=[RailType.OUTPUT]
        )

        if result.status == RailStatus.BLOCKED:
            logger.warning("Assistant response blocked by NeMo Guardrails.")
            return True, result.content or "The generated response was blocked by the safety policy."

        return False, None

    except Exception:
        logger.exception("NeMo output guardrail check failed.")
        return True, (
            "The response could not pass safety validation. "
            "Please try again."
        )
