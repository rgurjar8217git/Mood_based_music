"""
MoodSync - CSV-Backed Music Recommendation Module (recommender.py)
==================================================================
This module loads the user's actual song dataset (`song/song.csv`), validates
every record and column, maps DeepFace's 7 predicted facial-expression categories
to the exact mood categories present in the CSV, and supports manual selection
of all CSV mood categories (including 'Feel Alone / Lonely' and 'Motivational').

Important Design Rules:
- Uses ONLY the real records and columns from `song/song.csv` (`song_name`,
  `artist`, `mood`, `language`, `audio_url`, and optional `context`).
- Never invents songs, artists, or mood categories.
- Generates external YouTube Search and Spotify Search URLs that open in the
  user's web browser (songs do not play directly inside MoodSync).
"""

# ============================================================================
# SECTION 1: IMPORTS AND DATASET PATH CONFIGURATION
# ============================================================================

import os
import urllib.parse
import webbrowser
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

# Directory containing `recommender.py`
PROJECT_ROOT_DIR: str = os.path.dirname(os.path.abspath(__file__))

# Candidate project-relative locations for the user's CSV file
CSV_PATH_CANDIDATES: Tuple[str, ...] = (
    os.path.join(PROJECT_ROOT_DIR, "song", "song.csv"),
    os.path.join(PROJECT_ROOT_DIR, "song(2).csv"),
    os.path.join(PROJECT_ROOT_DIR, "song.csv"),
    os.path.join(PROJECT_ROOT_DIR, "assets", "song.csv"),
)

# Required columns that must exist in the CSV file
REQUIRED_CSV_COLUMNS: Tuple[str, ...] = (
    "song_name",
    "artist",
    "mood",
    "language",
)

# ============================================================================
# SECTION 2: EXPRESSION-TO-CSV-CATEGORY MAPPING & MANUAL CATEGORIES
# ============================================================================

# Maps the 7 facial expressions predicted by DeepFace (`emotion_detector.py`)
# to the exact mood category strings verified inside `song/song.csv`:
#   - Happy    -> Happy / Energetic
#   - Surprise -> Happy / Energetic
#   - Sad      -> Depression / Heartbreak
#   - Angry    -> Angry / Frustrated
#   - Disgust  -> Angry / Frustrated
#   - Fear     -> Calm / Relaxed
#   - Neutral  -> Calm / Relaxed
EXPRESSION_TO_CSV_MOOD_MAP: Dict[str, str] = {
    "happy": "Happy / Energetic",
    "surprise": "Happy / Energetic",
    "sad": "Depression / Heartbreak",
    "angry": "Angry / Frustrated",
    "disgust": "Angry / Frustrated",
    "fear": "Calm / Relaxed",
    "neutral": "Calm / Relaxed",
}

# Additional mood categories present in `song/song.csv` that do not map directly
# from the 7 facial expressions, available for manual selection by the user:
ADDITIONAL_MANUAL_CATEGORIES: Tuple[str, ...] = (
    "Feel Alone / Lonely",
    "Motivational",
)

# All 6 mood categories present in `song/song.csv`
ALL_CSV_MOOD_CATEGORIES: Tuple[str, ...] = (
    "Happy / Energetic",
    "Depression / Heartbreak",
    "Angry / Frustrated",
    "Calm / Relaxed",
    "Feel Alone / Lonely",
    "Motivational",
)

# Supported language filter options based on the actual languages in `song/song.csv`
SUPPORTED_LANGUAGES: Tuple[str, ...] = ("All", "Hindi", "English")

# External search URL prefixes (opens search results in browser; does not play audio internally)
YOUTUBE_SEARCH_PREFIX: str = "https://www.youtube.com/results?search_query="
SPOTIFY_SEARCH_PREFIX: str = "https://open.spotify.com/search/"


# ============================================================================
# SECTION 3: EXTERNAL SEARCH LINK GENERATORS (YOUTUBE & SPOTIFY)
# ============================================================================

# Builds a valid YouTube search URL from the CSV's `song_name` and `artist`.
def generate_youtube_search_url(song_name: str, artist: str) -> str:
    """
    Generate a URL-encoded YouTube search link for a song and artist.
    Note: Opens YouTube search results in the user's browser.
    """
    query = f"{song_name.strip()} {artist.strip()}".strip()
    return f"{YOUTUBE_SEARCH_PREFIX}{urllib.parse.quote_plus(query)}"


# Builds a valid Spotify web search URL from the CSV's `song_name` and `artist`.
def generate_spotify_search_url(song_name: str, artist: str) -> str:
    """
    Generate a URL-encoded Spotify search link for a song and artist.
    Note: Opens Spotify search results in the user's browser.
    """
    query = f"{song_name.strip()} {artist.strip()}".strip()
    return f"{SPOTIFY_SEARCH_PREFIX}{urllib.parse.quote(query)}"


# ============================================================================
# SECTION 4: CSV-BACKED MOOD RECOMMENDER CLASS
# ============================================================================

# MoodRecommender loads `song/song.csv`, validates records and mood categories,
# filters by expression or manual category and language, removes duplicate rows,
# and attaches YouTube and Spotify search URLs.
class MoodRecommender:
    """
    Music recommendation engine powered strictly by the records in `song/song.csv`.
    """

    # Initializes the recommender, loads and validates the CSV dataset, and
    # verifies which mood categories and languages exist in the file.
    def __init__(self, csv_path: Optional[str] = None) -> None:
        # Resolve the path to `song/song.csv`
        self.csv_path: str = self._resolve_csv_path(csv_path)

        # Load and clean the CSV records into a list of validated dictionaries
        self.records: List[Dict[str, str]] = []
        self.available_moods: List[str] = []
        self.available_languages: List[str] = ["All"]
        self.skipped_invalid_rows: int = 0

        self._load_and_validate_csv()

        # Cache state for the active recommendation
        self.current_expression: str = "neutral"
        self.current_mood_category: str = EXPRESSION_TO_CSV_MOOD_MAP["neutral"]
        self.current_language_filter: str = "All"
        self.current_recommendation: Dict[str, Any] = self.recommend_songs(
            expression="neutral",
            language_filter="All",
        )

    # ========================================================================
    # SECTION 5: CSV LOADING, VALIDATION & DEDUPLICATION
    # ========================================================================

    # Finds the CSV file in the project directory or raises FileNotFoundError.
    @staticmethod
    def _resolve_csv_path(custom_path: Optional[str] = None) -> str:
        """
        Locate `song/song.csv` using reliable project-relative paths.
        """
        if custom_path is not None:
            abs_path = os.path.abspath(custom_path)
            if os.path.isfile(abs_path):
                return abs_path
            raise FileNotFoundError(f"[CSV Error] File not found at: {abs_path}")

        for candidate in CSV_PATH_CANDIDATES:
            if os.path.isfile(candidate):
                return candidate

        searched = "\n  - ".join(CSV_PATH_CANDIDATES)
        raise FileNotFoundError(
            f"[CSV Error] Could not find 'song.csv' in any expected path:\n  - {searched}"
        )

    # Reads `song/song.csv`, checks required columns, filters out incomplete or
    # duplicate rows, and records the exact mood categories and languages present.
    def _load_and_validate_csv(self) -> None:
        """
        Load `song/song.csv` with Pandas, validate columns and rows, and build
        the in-memory song catalog without inventing or altering records.
        """
        try:
            df = pd.read_csv(self.csv_path)
        except Exception as read_err:
            raise RuntimeError(
                f"[CSV Error] Failed to parse CSV file '{self.csv_path}': {read_err}"
            ) from read_err

        # Normalize column names by stripping accidental whitespace
        df.columns = [str(col).strip() for col in df.columns]

        # Verify all required columns exist
        missing_cols = [
            col for col in REQUIRED_CSV_COLUMNS if col not in df.columns
        ]
        if missing_cols:
            raise ValueError(
                f"[CSV Error] Missing required columns {missing_cols} in {self.csv_path}. "
                f"Found columns: {list(df.columns)}"
            )

        cleaned_records: List[Dict[str, str]] = []
        seen_keys: set[Tuple[str, str, str]] = set()
        skipped_count = 0

        for _, row in df.iterrows():
            song_name = str(row.get("song_name", "")).strip()
            artist = str(row.get("artist", "")).strip()
            mood = str(row.get("mood", "")).strip()
            language = str(row.get("language", "")).strip()

            # Handle missing or NaN values in required fields
            if (
                not song_name
                or not artist
                or not mood
                or not language
                or song_name.lower() == "nan"
                or artist.lower() == "nan"
                or mood.lower() == "nan"
                or language.lower() == "nan"
            ):
                skipped_count += 1
                continue

            # Optional columns from the CSV (`audio_url` and `context` if present)
            audio_url_raw = row.get("audio_url", "")
            audio_url = (
                ""
                if pd.isna(audio_url_raw)
                else str(audio_url_raw).strip()
            )

            context_raw = row.get("context", "")
            context_val = (
                ""
                if pd.isna(context_raw)
                else str(context_raw).strip()
            )

            # Avoid duplicate recommendations within the same mood category
            dedup_key = (song_name.lower(), artist.lower(), mood.lower())
            if dedup_key in seen_keys:
                skipped_count += 1
                continue
            seen_keys.add(dedup_key)

            cleaned_records.append(
                {
                    "title": song_name,
                    "song_name": song_name,
                    "artist": artist,
                    "mood": mood,
                    "language": language,
                    "context": context_val,
                    "audio_url": audio_url,
                    "youtube_url": generate_youtube_search_url(song_name, artist),
                    "spotify_url": generate_spotify_search_url(song_name, artist),
                }
            )

        self.records = cleaned_records
        self.skipped_invalid_rows = skipped_count

        # Record the exact mood categories and languages present in the CSV
        self.available_moods = []
        for rec in self.records:
            if rec["mood"] not in self.available_moods:
                self.available_moods.append(rec["mood"])

        detected_langs: List[str] = []
        for rec in self.records:
            if rec["language"] not in detected_langs:
                detected_langs.append(rec["language"])
        self.available_languages = ["All"] + detected_langs

    # ========================================================================
    # SECTION 6: EXPRESSION & MANUAL CATEGORY RECOMMENDATION LOGIC
    # ========================================================================

    # Recommends songs either from a predicted facial expression (e.g., 'happy')
    # OR from a manually chosen CSV mood category (e.g., 'Feel Alone / Lonely'
    # or 'Motivational').
    def recommend_songs(
        self,
        expression: str = "neutral",
        language_filter: str = "All",
        max_songs: Optional[int] = None,
        force_shuffle: bool = False,
        manual_category: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Retrieve deduplicated song recommendations from `song/song.csv`.

        How Recommendation Mapping Works:
        1. If `manual_category` is provided (such as `'Feel Alone / Lonely'` or
           `'Motivational'`), we filter the CSV directly for that mood category.
        2. Otherwise, we map the predicted facial `expression` using
           `EXPRESSION_TO_CSV_MOOD_MAP`:
             - Happy / Surprise -> 'Happy / Energetic'
             - Sad              -> 'Depression / Heartbreak'
             - Angry / Disgust  -> 'Angry / Frustrated'
             - Fear / Neutral   -> 'Calm / Relaxed'
        3. Verify that the target mood category exists in `self.available_moods`.
        4. Filter by `language_filter` ('All', 'Hindi', or 'English').
        5. Return all matching CSV records (preserving original dataset records
           without inventing any songs) along with YouTube and Spotify search URLs.
        """
        # Step 1: Determine target CSV mood category
        if manual_category and manual_category.strip() in self.available_moods:
            target_mood_category = manual_category.strip()
            source_label = f"Manual: {target_mood_category}"
            normalized_expr = manual_category.strip().lower()
        else:
            normalized_expr = expression.strip().lower()
            target_mood_category = EXPRESSION_TO_CSV_MOOD_MAP.get(
                normalized_expr, "Calm / Relaxed"
            )
            source_label = f"Expression: {normalized_expr.capitalize()}"

        # Verify the mapped category actually exists in the loaded CSV
        category_exists_in_csv = target_mood_category in self.available_moods

        # Step 2: Normalize language filter ('All', 'Hindi', 'English')
        cleaned_lang = language_filter.strip()
        if cleaned_lang.lower() in ("all", "all languages", ""):
            cleaned_lang = "All"
        else:
            # Match case-insensitively against available CSV languages
            for avail_lang in self.available_languages:
                if avail_lang.lower() == cleaned_lang.lower():
                    cleaned_lang = avail_lang
                    break

        # Step 3: Filter CSV records by the target mood category
        category_songs: List[Dict[str, str]] = [
            dict(rec)
            for rec in self.records
            if rec["mood"].lower() == target_mood_category.lower()
        ]

        # Step 4: Apply language filter ('Hindi', 'English', or 'All')
        # Identify which languages actually have songs for this category in song.csv
        category_langs: List[str] = []
        for rec in category_songs:
            if rec["language"] not in category_langs:
                category_langs.append(rec["language"])

        filter_notice: str = ""
        if cleaned_lang == "All":
            filtered_songs = category_songs
        else:
            filtered_songs = [
                rec
                for rec in category_songs
                if rec["language"].lower() == cleaned_lang.lower()
            ]
            if not filtered_songs and category_songs:
                avail_str = ", ".join(category_langs) if category_langs else "other languages"
                filter_notice = (
                    f"No {cleaned_lang} songs are available in song.csv for "
                    f"'{target_mood_category}' ({len(category_songs)} {avail_str} "
                    f"song(s) available). You can switch the filter to 'All' or 'Hindi'."
                )

        # Ensure no duplicate `(title, artist)` pairs appear in the returned list
        unique_songs: List[Dict[str, str]] = []
        seen_pairs: set[Tuple[str, str]] = set()
        for song in filtered_songs:
            pair = (song["title"].lower(), song["artist"].lower())
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique_songs.append(song)

        if max_songs is not None and max_songs > 0:
            unique_songs = unique_songs[:max_songs]

        # Build the required debugging trace line:
        # "Detected Expression → Mapped Mood Category → Matching Songs Count"
        expr_display = (
            f"Manual ({target_mood_category})"
            if (manual_category and manual_category.strip() in self.available_moods)
            else normalized_expr.capitalize()
        )
        debug_trace_line = (
            f"Detected Expression: {expr_display}  →  "
            f"Mapped Mood Category: {target_mood_category}  →  "
            f"Matching Songs Count: {len(unique_songs)}"
        )

        # Build human-readable description note
        description_text = (
            filter_notice
            if filter_notice
            else (
                f"Showing {len(unique_songs)} song(s) from song.csv for "
                f"'{target_mood_category}' (Filter: {cleaned_lang}). "
                "Links open external YouTube/Spotify searches in your browser."
            )
        )

        self.current_expression = normalized_expr
        self.current_mood_category = target_mood_category
        self.current_language_filter = cleaned_lang
        self.current_recommendation = {
            "expression": normalized_expr,
            "source_label": source_label,
            "category_name": target_mood_category,
            "category_exists_in_csv": category_exists_in_csv,
            "description": description_text,
            "debug_trace": debug_trace_line,
            "language_filter": cleaned_lang,
            "total_category_songs": len(category_songs),
            "available_category_languages": category_langs,
            "songs": unique_songs,
        }
        return self.current_recommendation

    # Clears the active recommendation state (used on startup before any snapshot
    # is captured, when 'CAPTURE AGAIN' resets the result, or when a capture is uncertain).
    def clear_recommendations(self) -> Dict[str, Any]:
        """
        Clear the current recommendation state so no stale songs remain displayed.
        """
        self.current_expression = ""
        self.current_mood_category = ""
        self.current_recommendation = {
            "expression": "",
            "source_label": "Awaiting Snapshot",
            "category_name": "None (Capture Your Expression)",
            "category_exists_in_csv": False,
            "description": (
                "Click 'CAPTURE MY EXPRESSION' to analyze your facial expression "
                "and load matching songs from song.csv."
            ),
            "debug_trace": (
                "Detected Expression: None  →  "
                "Mapped Mood Category: None  →  "
                "Matching Songs Count: 0"
            ),
            "language_filter": self.current_language_filter,
            "total_category_songs": 0,
            "available_category_languages": [],
            "songs": [],
        }
        return self.current_recommendation

    # Convenience method to recommend directly by any CSV mood category name
    # (including 'Feel Alone / Lonely' and 'Motivational').
    def recommend_by_category(
        self,
        mood_category: str,
        language_filter: str = "All",
    ) -> Dict[str, Any]:
        """
        Recommend songs by selecting a CSV mood category directly.
        """
        return self.recommend_songs(
            manual_category=mood_category,
            language_filter=language_filter,
        )

    # Opens a song's external YouTube or Spotify search link in the default browser.
    @staticmethod
    def open_external_search_link(url: str) -> bool:
        """
        Open an external YouTube or Spotify search URL in the user's browser.
        """
        if url and url.startswith(("https://", "http://")):
            webbrowser.open(url)
            return True
        return False


# ============================================================================
# SECTION 7: STANDALONE CSV VERIFICATION & SELF-TEST
# ============================================================================

def run_csv_recommender_verification() -> None:
    """
    Verify that `song/song.csv` loads all 20 original records, check all mapped
    and manual categories, and test Hindi/English language filtering.
    """
    print("=" * 74)
    print("MoodSync - Verifying CSV-Backed Music Recommendation Module")
    print("=" * 74)

    rec = MoodRecommender()
    print(f"[OK] Loaded CSV path       : {rec.csv_path}")
    print(f"[OK] Total valid records   : {len(rec.records)} (Skipped invalid/dup: {rec.skipped_invalid_rows})")
    print(f"[OK] CSV Mood Categories   : {rec.available_moods}")
    print(f"[OK] CSV Languages         : {rec.available_languages}")

    print("\n1. Checking Expression-to-CSV-Category Mapping:")
    for expr, expected_mood in EXPRESSION_TO_CSV_MOOD_MAP.items():
        bundle = rec.recommend_songs(expression=expr, language_filter="All")
        exists = bundle["category_exists_in_csv"]
        titles = [
            f"{s['title']} ({s['artist']} - {s['language']})"
            for s in bundle["songs"]
        ]
        print(
            f"  - {expr.capitalize():<9} -> {expected_mood:<24} "
            f"[In CSV: {exists}] ({len(titles)} songs): {', '.join(titles)}"
        )

    print("\n2. Checking Additional Manual CSV Categories:")
    for manual_cat in ADDITIONAL_MANUAL_CATEGORIES:
        bundle = rec.recommend_by_category(manual_cat, language_filter="All")
        titles = [
            f"{s['title']} ({s['artist']} - {s['language']})"
            for s in bundle["songs"]
        ]
        print(
            f"  - Manual: {manual_cat:<24} "
            f"[In CSV: {bundle['category_exists_in_csv']}] ({len(titles)} songs): {', '.join(titles)}"
        )

    print("\n3. Checking Language Filtering (English vs Hindi):")
    en_angry = rec.recommend_songs(expression="angry", language_filter="English")
    en_calm = rec.recommend_songs(expression="neutral", language_filter="English")
    en_happy = rec.recommend_songs(expression="happy", language_filter="English")
    print(
        f"  - Angry (English)  : {[s['title'] for s in en_angry['songs']]}"
    )
    print(
        f"  - Neutral (English): {[s['title'] for s in en_calm['songs']]}"
    )
    print(
        f"  - Happy (English)  : {[s['title'] for s in en_happy['songs']]} "
        f"(Notice: '{en_happy['description']}')"
    )

    sample_song = rec.records[0]
    print("\n4. Sample External Search Links (Row 1):")
    print(f"  - Song    : {sample_song['title']} by {sample_song['artist']} [{sample_song['language']}]")
    print(f"  - YouTube : {sample_song['youtube_url']}")
    print(f"  - Spotify : {sample_song['spotify_url']}")
    print("=" * 74)


if __name__ == "__main__":
    run_csv_recommender_verification()
