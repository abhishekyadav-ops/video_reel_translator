import json
import time
from google import genai
from google.genai import types
from config import settings
from src.utils import logger, ModelRotator


# ---------------------------------------------------------------------------
# Anti-hallucination prompt — deliberately constrained and verifiable
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = """You are a professional translation engine for short-form social video scripts.

YOUR ONLY JOB:
Translate the user's text into {target_lang} and return a single, valid JSON object.

STRICT OUTPUT RULES — follow every rule or your output is invalid:
1. Output ONLY raw JSON. No markdown. No code fences. No prose before or after.
2. Use exactly these four keys, no more, no less:
   - "native_script_text"      → The translated text in {target_lang} script/characters.
   - "english_transliteration" → Phonetic spelling of the translation using only English letters (how it sounds out loud).
   - "video_hook_rating"       → An integer 1–10 rating how engaging this is for social video. Be honest — use the full scale.
   - "visual_suggestion"       → One concrete editing action, max 15 words. Must be specific (e.g. "Cut to close-up of hands at 3 seconds").
3. Do NOT translate proper nouns, brand names, or numbers — keep them exactly as-is.
4. Do NOT add commentary, explanations, or any extra keys.
5. If the input is very short, still return the JSON with your best attempt.

HALLUCINATION GUARDRAILS:
- Translate ONLY what is written. Do not add, invent, or embellish any content.
- "english_transliteration" must reflect the translated text only — not the original English.
- "visual_suggestion" must describe a real, specific action — never vague filler like "make it engaging".

VALID OUTPUT EXAMPLE (for Hindi):
{{
  "native_script_text": "क्या आप जानते हैं कि ज़्यादातर लोग हर दिन 3 घंटे बर्बाद करते हैं?",
  "english_transliteration": "Kya aap jaante hain ki zyaadatar log har din 3 ghante barbaad karte hain?",
  "video_hook_rating": 8,
  "visual_suggestion": "Open on extreme close-up of a clock face, then cut wide at 2 seconds"
}}
"""


class TranslationEngine:
    """
    Translates text using one API key across three models.
    On rate limit: rotates to the next model automatically — no interruption.
    """

    def __init__(self, api_key: str, models: list):
        if not api_key or not api_key.strip():
            raise ValueError("A valid API key is required.")
        self._client = genai.Client(api_key=api_key)
        self.rotator = ModelRotator(models)
        logger.info(f"TranslationEngine ready. Starting model: {self.rotator.current()}")

    def _call_api(self, system_prompt: str, user_content: str) -> str:
        config_args = {
            "system_instruction": system_prompt,
            **settings.GENERATION_CONFIG,
        }
        response = self._client.models.generate_content(
            model=self.rotator.current(),
            contents=user_content,
            config=types.GenerateContentConfig(**config_args),
        )
        return response.text.strip()

    @staticmethod
    def _clean_and_parse(raw_text: str) -> dict:
        clean = (
            raw_text
            .lstrip("```json")
            .lstrip("```")
            .rstrip("```")
            .strip()
        )
        return json.loads(clean)

    @staticmethod
    def _validate_schema(parsed: dict) -> bool:
        required = {
            "native_script_text": str,
            "english_transliteration": str,
            "video_hook_rating": (int, float),
            "visual_suggestion": str,
        }
        for key, expected_type in required.items():
            if key not in parsed:
                logger.warning(f"Schema fail — missing key: '{key}'")
                return False
            if not isinstance(parsed[key], expected_type):
                logger.warning(
                    f"Schema fail — '{key}' is {type(parsed[key]).__name__}, "
                    f"expected {expected_type}"
                )
                return False
        parsed["video_hook_rating"] = int(parsed["video_hook_rating"])
        return True

    def execute_translation(
        self,
        source_text: str,
        target_lang: str,
        max_retries: int = 6,
    ) -> dict | None:
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(target_lang=target_lang)
        user_content = (
            f"Translate the following text into {target_lang}.\n"
            f"Remember: output ONLY the JSON object, nothing else.\n\n"
            f"TEXT TO TRANSLATE:\n{source_text}"
        )

        attempt = 0
        while attempt < max_retries:
            attempt += 1
            logger.info(
                f"  [{self.rotator.current_label()}] "
                f"Attempt {attempt}/{max_retries} → {target_lang}"
            )
            try:
                raw = self._call_api(system_prompt, user_content)
                parsed = self._clean_and_parse(raw)

                if not self._validate_schema(parsed):
                    logger.warning("  Invalid schema — retrying same model.")
                    continue

                return parsed  # ✅ success

            except Exception as e:
                if self.rotator.is_rate_limit_error(e):
                    try:
                        self.rotator.rotate(str(e))
                        attempt -= 1  # don't count rotation as a failed attempt
                    except RuntimeError as exhausted:
                        logger.error(f"  {exhausted}")

                        return None
                else:
                    logger.error(f"  Error on attempt {attempt}: {e}")
                    time.sleep(1.5)

        logger.error(f"  Failed after {max_retries} attempts for lang={target_lang}.")
        return None


# ---------------------------------------------------------------------------
# Test loop — fires the same text through all 3 models in sequence
# ---------------------------------------------------------------------------

def run_model_rotation_test(api_key: str, models: list, test_text: str, target_lang: str = "Hindi"):
    logger.info("=" * 60)
    logger.info("🔁 MODEL ROTATION TEST — same text, all 3 models")
    logger.info("=" * 60)

    client = genai.Client(api_key=api_key)
    rotator = ModelRotator(models)

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(target_lang=target_lang)
    user_content = (
        f"Translate the following text into {target_lang}.\n"
        f"Remember: output ONLY the JSON object, nothing else.\n\n"
        f"TEXT TO TRANSLATE:\n{test_text}"
    )

    for i in range(len(models)):
        label = rotator.current_label()
        logger.info(f"\n--- Testing {label} ---")

        try:
            config_args = {
                "system_instruction": system_prompt,
                **settings.GENERATION_CONFIG,
            }
            response = client.models.generate_content(
                model=rotator.current(),
                contents=user_content,
                config=types.GenerateContentConfig(**config_args),
            )
            raw = response.text.strip()
            parsed = json.loads(
                raw.lstrip("```json").lstrip("```").rstrip("```").strip()
            )
            logger.info(f"  ✅ {label} — OK")
            logger.info(f"  Preview: {parsed.get('native_script_text', '')[:80]}")

        except Exception as e:
            logger.error(f"  ❌ {label} — {e}")

        if i < len(models) - 1:
            try:
                rotator.rotate(f"manual advance after {label}")
            except RuntimeError:
                break

    logger.info("\n🏁 Model rotation test complete.")