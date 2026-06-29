# Helper functions (logging, model rotation)
import logging
import sys

# Configure a clean console logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("ReelTranslator")


def safe_execution(func):
    """Decorator to catch exceptions cleanly without blowing up the loop pipeline."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"Execution failed in function '{func.__name__}': {str(e)}")
            return None
    return wrapper


class ModelRotator:
    """
    Manages a pool of model names (all sharing one API key) and rotates
    to the next model when a rate limit is hit on the current one.
    Raises RuntimeError when all models are exhausted.

    Usage:
        rotator = ModelRotator(["gemma-4-fast", "gemma-4-26b", "gemma-4-dense"])
        model = rotator.current()          # get active model name
        rotator.rotate("quota exceeded")   # mark current model as rate-limited, advance
    """

    # Google AI Studio rate-limit signals to watch for
    RATE_LIMIT_SIGNALS = [
        "429",
        "quota",
        "rate limit",
        "resource exhausted",
        "too many requests",
    ]

    def __init__(self, models: list):
        if not models:
            raise ValueError("ModelRotator requires at least one model.")
        self._models = [m for m in models if m and str(m).strip()]
        if not self._models:
            raise ValueError("All provided model names are empty.")
        self._index = 0
        self._exhausted: set = set()
        logger.info(
            f"ModelRotator initialized with {len(self._models)} model(s): "
            f"{self._models}"
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def current(self) -> str:
        """Return the currently active model name."""
        return self._models[self._index]

    def current_label(self) -> str:
        """Human-readable label for logs, e.g. 'Model 2/3 (gemma-4-26b)'."""
        return f"Model {self._index + 1}/{len(self._models)} ({self.current()})"

    def rotate(self, reason: str = "") -> str:
        """
        Mark the current model as rate-limited and advance to the next available one.
        Returns the new active model name.
        Raises RuntimeError if all models are exhausted.
        """
        self._exhausted.add(self._index)
        log_msg = f"Rate limit hit on {self.current_label()}"
        if reason:
            log_msg += f" — {reason}"
        logger.warning(log_msg)

        for offset in range(1, len(self._models) + 1):
            candidate = (self._index + offset) % len(self._models)
            if candidate not in self._exhausted:
                self._index = candidate
                logger.info(f"⚡ Switched to {self.current_label()}. No interruption.")
                return self.current()

        raise RuntimeError(
            "All models have hit their rate limits. "
            "Wait for quota to reset or add more models."
        )

    def is_rate_limit_error(self, error: Exception) -> bool:
        """
        Returns True if the exception looks like a Google AI Studio rate-limit error.
        """
        error_text = f"{type(error).__name__} {str(error)}".lower()
        return any(signal in error_text for signal in self.RATE_LIMIT_SIGNALS)

    def reset(self):
        """Clear exhausted state — useful after a quota wait period."""
        self._exhausted.clear()
        self._index = 0
        logger.info("ModelRotator reset — all models available again.")

    def __repr__(self):
        return (
            f"ModelRotator(total={len(self._models)}, "
            f"active_index={self._index}, "
            f"exhausted={sorted(self._exhausted)})"
        )
