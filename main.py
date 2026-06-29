import os
import json
from config import settings
from src.document_parser import DocumentParser
from src.translator import TranslationEngine, run_model_rotation_test
from src.utils import logger

# ---------------------------------------------------------------------------
# Single API key + 3 model names in fallback order
# Model 1 is used first. Rate limit → Model 2. Rate limit again → Model 3.
# ---------------------------------------------------------------------------
API_KEY = settings.GEMMA_API_KEY

MODELS = [
    settings.MODEL_1,   # Gemma 4 Fast MoE   ← primary
    settings.MODEL_2,   # Gemma 4 Dense       ← fallback
    settings.MODEL_3,   # Gemini 2.5 Flash    ← last resort
]

# ---------------------------------------------------------------------------
# Supported languages — shown in the selector menu
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES = [
    "Hindi",
    "Tamil",
    "Telugu",
    "Marathi",
    "Bengali",
    "Kannada",
    "Malayalam",
    "Gujarati",
    "Punjabi",
]


def select_languages() -> list:
    """Interactive CLI language picker. Returns a list of chosen language names."""
    print("\n" + "=" * 52)
    print("   🌐  SELECT TARGET LANGUAGES")
    print("=" * 52)
    for idx, lang in enumerate(SUPPORTED_LANGUAGES, start=1):
        print(f"   [{idx:2}]  {lang}")
    print("=" * 52)
    print("   Enter numbers separated by commas  e.g. 1,3,4")
    print("   Press Enter to select ALL languages")
    print("=" * 52)

    raw = input("Your selection: ").strip()

    if not raw:
        logger.info("No input — selecting ALL languages.")
        return SUPPORTED_LANGUAGES.copy()

    selected, errors = [], []
    for token in raw.split(","):
        token = token.strip()
        if token.isdigit() and 1 <= int(token) <= len(SUPPORTED_LANGUAGES):
            lang = SUPPORTED_LANGUAGES[int(token) - 1]
            if lang not in selected:
                selected.append(lang)
        else:
            errors.append(token)

    if errors:
        logger.warning(f"Ignored invalid selections: {errors}")
    if not selected:
        logger.warning("No valid languages — defaulting to ALL.")
        return SUPPORTED_LANGUAGES.copy()

    logger.info(f"Selected: {selected}")
    return selected


def execute_translation_workflow(input_file_name: str, target_languages: list):
    """
    Full pipeline: read → chunk → translate (with model rotation) → save JSON.
    """
    logger.info("🎬 Starting Video Reel Translation Pipeline...")
    logger.info(f"   Languages : {target_languages}")

    # ── 1. Parse source file ──────────────────────────────────────────
    input_path = os.path.join("data", "input", input_file_name)
    try:
        raw_content = DocumentParser.read_file(input_path)
        chunks = DocumentParser.split_into_reel_chunks(raw_content)
    except Exception as e:
        logger.critical(f"Pipeline aborted — {e}")
        return

    # ── 2. Build engine (one key, three models, auto-rotation) ────────
    engine = TranslationEngine(api_key=API_KEY, models=MODELS)

    # ── 3. Translate: each language × each chunk ──────────────────────
    for lang in target_languages:
        logger.info(f"\n🌏 Language: [{lang.upper()}]")
        lang_output_dir = os.path.join("data", "output", lang.lower())
        os.makedirs(lang_output_dir, exist_ok=True)

        for index, chunk in enumerate(chunks):
            logger.info(f"  📝 Segment {index + 1}/{len(chunks)}")

            result = engine.execute_translation(source_text=chunk, target_lang=lang)

            if result:
                out_path = os.path.join(lang_output_dir, f"reel_segment_{index + 1}.json")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=4, ensure_ascii=False)
                logger.info(f"  ✨ Saved → {out_path}")
            else:
                logger.warning(f"  ❌ Segment {index + 1} failed — skipped.")

    logger.info("\n🏁 Pipeline complete!")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 52)
    print("   🎬  REEL TRANSLATOR")
    print("=" * 52)
    print("   [1]  Translate")
    print("   [2]  Test all 3 models on same input")
    print("=" * 52)
    mode = input("Select mode [1/2]: ").strip()

    if mode == "2":
        TEST_TEXT = (
            "Did you know most people waste 3 hours a day without realizing it? "
            "Here's the one habit that changed everything for me."
        )
        run_model_rotation_test(
            api_key=API_KEY,
            models=MODELS,
            test_text=TEST_TEXT,
            target_lang="Hindi",
        )
    else:
        chosen = select_languages()
        execute_translation_workflow("sample_script.txt", chosen)