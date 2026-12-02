import logging
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("daily_vocab")

app = FastAPI(title="Daily 10-Vocab Studio")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

DAILY_VOCAB_INSTRUCTIONS = """
You are an expert English-to-Burmese vocabulary teacher designing daily study sets.
Given a CEFR proficiency level (such as A1-A2, B1-B2, or C1-C2), an optional topic/focus, and a list of excluded words:
1. Recommend 10 high-value, distinct English vocabulary words or useful phrases suited to that level.
2. NEVER include any word or phrase from the excluded words list (including trivial plural/tense variants of them).
3. For EACH of the 10 items, provide:
   - term: clean English word or phrase
   - part_of_speech: e.g. noun, verb, adjective, adverb, phrasal verb
   - burmese_meaning: clear, natural Burmese translation
   - burmese_pronunciation: easy-to-read Burmese phonetic guide for the English term
   - simple_meaning: concise, clear English definition for learners
   - examples: a list of EXACTLY 3 natural example sentences for that word, each with:
       * english: natural English sentence fitting the CEFR level
       * burmese: natural Burmese translation of that sentence

Do not use ** markdown formatting inside any field. Avoid repeating the exact same word twice in the 10-item list.
"""


class ExampleItem(BaseModel):
    english: str
    burmese: str


class VocabEntry(BaseModel):
    term: str
    part_of_speech: str
    burmese_meaning: str
    burmese_pronunciation: str
    simple_meaning: str
    examples: list[ExampleItem] = Field(min_length=3, max_length=3)


class DailyVocabRequest(BaseModel):
    level: str = "B1-B2"
    topic: str = ""
    excluded_words: list[str] = Field(default_factory=list)


class DailyVocabResponse(BaseModel):
    level: str
    topic: str
    words: list[VocabEntry] = Field(min_length=10, max_length=10)


@app.get("/")
def home():
    return FileResponse("static/daily_vocab.html")


def _request_batch(level: str, topic: str, banned_terms: list[str]) -> list[VocabEntry]:
    topic_line = f"Focus / Topic: {topic}" if topic else "Focus / Topic: General everyday & practical vocabulary"
    excluded_line = (
        f"Excluded words (DO NOT use any of these): {', '.join(banned_terms[-250:])}"
        if banned_terms
        else "Excluded words: None"
    )
    prompt = (
        f"Generate a daily study set of exactly 10 brand-new English vocabulary words for CEFR level: {level}.\n"
        f"{topic_line}\n"
        f"{excluded_line}\n"
        "Include exactly 3 example sentences (with Burmese translations) for each of the 10 words."
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=DAILY_VOCAB_INSTRUCTIONS,
            response_mime_type="application/json",
            response_schema=DailyVocabResponse,
        ),
    )
    result: DailyVocabResponse = response.parsed
    if result is None or not result.words:
        raise HTTPException(status_code=502, detail="Could not generate a complete 10-word set.")
    return result.words


@app.post("/api/daily-vocab", response_model=DailyVocabResponse)
def generate_daily_vocab(req: DailyVocabRequest):
    level = (req.level or "B1-B2").strip()
    topic = (req.topic or "").strip()

    if not level:
        raise HTTPException(status_code=400, detail="Please choose a vocabulary level.")

    seen = {w.strip().lower() for w in req.excluded_words if w and w.strip()}
    banned_list = [w.strip() for w in req.excluded_words if w and w.strip()]
    unique_words: list[VocabEntry] = []

    try:
        for _attempt in range(2):
            batch = _request_batch(level, topic, banned_list)
            for entry in batch:
                key = entry.term.strip().lower()
                if key in seen or len(entry.examples) < 3:
                    continue
                entry.examples = entry.examples[:3]
                seen.add(key)
                banned_list.append(entry.term.strip())
                unique_words.append(entry)
                if len(unique_words) == 10:
                    break
            if len(unique_words) == 10:
                break

        if len(unique_words) < 10:
            raise HTTPException(status_code=502, detail="Could not find 10 completely new words. Please try again.")

        logger.info(f"/api/daily-vocab | level={level!r} | topic={topic!r} | excluded={len(req.excluded_words)}")
        return DailyVocabResponse(level=level, topic=topic, words=unique_words)
    except HTTPException:
        raise
    except APIError as e:
        logger.error(f"Gemini APIError: {e.code} - {e.message}")
        raise HTTPException(status_code=503, detail="AI service is temporarily busy. Please try again.")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Something went wrong while generating the 10-word set.")