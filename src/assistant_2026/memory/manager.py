"""Core memory engine for 2026: capture, storage, consolidation, and retrieval."""

import asyncio
import datetime
import json
import logging
import os
import random
import re
from difflib import SequenceMatcher
from typing import Optional

import aiosqlite

from .graph_gnn import RelationalGraphEngine
from .permanent import permanent_facts, render_block

logger = logging.getLogger("2026.memory")


# ─────────────────────────────────────────────────────────────────────────────
# SQL SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS episodic_memory (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT    NOT NULL,
    timestamp    TEXT    NOT NULL,
    role         TEXT    NOT NULL CHECK(role IN ('user', '2026')),
    content      TEXT    NOT NULL,
    consolidated INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_epi_session     ON episodic_memory(session_id);
CREATE INDEX IF NOT EXISTS idx_epi_consol      ON episodic_memory(consolidated);

CREATE TABLE IF NOT EXISTS semantic_memory (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    fact           TEXT    NOT NULL,
    category       TEXT    NOT NULL DEFAULT 'other',
    importance     INTEGER NOT NULL DEFAULT 5 CHECK(importance BETWEEN 1 AND 10),
    source_session TEXT    NOT NULL,
    created_at     TEXT    NOT NULL,
    last_accessed  TEXT    NOT NULL,
    access_count   INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_sem_importance ON semantic_memory(importance DESC);
CREATE INDEX IF NOT EXISTS idx_sem_accessed   ON semantic_memory(last_accessed DESC);

CREATE TABLE IF NOT EXISTS session_index (
    session_id TEXT    PRIMARY KEY,
    started_at TEXT    NOT NULL,
    ended_at   TEXT,
    turn_count INTEGER NOT NULL DEFAULT 0,
    summary    TEXT,
    mood       TEXT,
    topics     TEXT
);

CREATE TABLE IF NOT EXISTS procedural_memory (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT    NOT NULL,
    steps          TEXT    NOT NULL,
    trigger_phrase TEXT,
    source_session TEXT    NOT NULL,
    created_at     TEXT    NOT NULL,
    use_count      INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS preference_rules (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    rule           TEXT    NOT NULL,
    importance     INTEGER NOT NULL DEFAULT 7,
    source_session TEXT    NOT NULL,
    created_at     TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS failure_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_message   TEXT    NOT NULL,
    tool           TEXT    NOT NULL,
    reason         TEXT    NOT NULL,
    args_json      TEXT,
    session_id     TEXT    NOT NULL,
    created_at     TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fail_session ON failure_log(session_id);
CREATE INDEX IF NOT EXISTS idx_fail_created ON failure_log(created_at DESC);

CREATE TABLE IF NOT EXISTS memory_nodes (
    node_id      TEXT PRIMARY KEY,
    node_type    TEXT NOT NULL CHECK(node_type IN ('fact', 'entity', 'session', 'topic', 'preference', 'procedure', 'failure')),
    ref_table    TEXT,
    ref_id       TEXT,
    label        TEXT NOT NULL,
    category     TEXT NOT NULL DEFAULT 'other',
    importance   REAL NOT NULL DEFAULT 5.0,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_gnodes_type ON memory_nodes(node_type);

CREATE TABLE IF NOT EXISTS memory_edges (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    src_node   TEXT NOT NULL,
    dst_node   TEXT NOT NULL,
    relation   TEXT NOT NULL,
    weight     REAL NOT NULL DEFAULT 1.0,
    session_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(src_node, dst_node, relation)
);

CREATE INDEX IF NOT EXISTS idx_gedges_src ON memory_edges(src_node);
CREATE INDEX IF NOT EXISTS idx_gedges_dst ON memory_edges(dst_node);
"""

# ─────────────────────────────────────────────────────────────────────────────
# CONSOLIDATION PROMPT
# ─────────────────────────────────────────────────────────────────────────────

CONSOLIDATION_PROMPT = """\
You are 2026's memory consolidator. Analyze the conversation and extract EVERY \
detail that 2026 should permanently remember about the user and their life.

Output ONLY valid JSON — no markdown fences, no explanation, no preamble. \
Start your response with '{' and end with '}'.

{
  "summary": "2-3 sentences describing what happened in this conversation",
  "mood": "one word: happy | sad | excited | serious | playful | mixed | neutral",
  "topics": ["topic1", "topic2"],
  "facts": [
    {
      "text": "concise fact in present tense (e.g. User's name is Arjun)",
      "category": "preference|person|event|topic|emotion|relationship|habit|goal|other",
      "importance": 8
    }
  ],
  "procedures": [
    {
      "name": "short name e.g. morning routine",
      "trigger_phrase": "when user says X",
      "steps": "step 1, then step 2, ..."
    }
  ],
  "preferences": [
    {
      "rule": "e.g. Keep responses extra short late at night",
      "importance": 8
    }
  ]
}

EXTRACTION RULES:
1. Extract EVERYTHING — names, nicknames, ages, locations, family members, pets,
   jobs, hobbies, likes, dislikes, opinions, plans, dreams, fears, jokes shared,
   things user asked 2026 to remember, stories told, emotions expressed.
2. Be AGGRESSIVE. Over-extract rather than under-extract. Even small details matter.
3. Handle Hindi, Hinglish, English, and Japanese. Extract facts from ALL languages present.
4. Importance scale:
   - 10: Name, identity, critical relationships (parent, partner, best friend)
   - 8-9: Major preferences, life events, important goals
   - 6-7: Regular preferences, habits, people in their life
   - 4-5: Context details, topics discussed
   - 1-3: Minor passing details
5. If user said "remember this" or "don't forget", set importance >= 9.
6. Write facts as short, clear statements, not sentences from the transcript.
7. Deduplicate — include each fact only once.
8. If user's name was stated, ALWAYS include it as importance 10.
9. Extract procedures when user describes repeatable workflows (deploy, backup, morning routine).
10. Extract preference rules when user states how 2026 should behave.

CONVERSATION TRANSCRIPT:
{transcript}
"""


def _similarity(a: str, b: str) -> float:
    """Return 0.0–1.0 similarity between two strings (case-insensitive)."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _clean_json(raw: str) -> str:
    """Strip markdown fences and leading/trailing garbage from LLM JSON output."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start : end + 1]
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# MEMORY MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class MemoryManager:
    """
    Handles all persistent memory for 2026.

    Usage:
        mem = MemoryManager("data/memory_2026.db", session_id)
        await mem.initialize()
        # ... session runs, capture_turn() called ...
        await mem.consolidate_session()
        await mem.close()
    """

    SIMILARITY_THRESHOLD = 0.82  # facts above this are considered duplicates

    def __init__(
        self,
        db_path: str,
        session_id: str,
        *,
        graph_model_path: Optional[str] = None,
        enable_graph: bool = True,
    ) -> None:
        self.db_path = db_path
        self.session_id = session_id
        self.db: Optional[aiosqlite.Connection] = None
        self._captured_turns: list[tuple[str, str]] = []
        self._pending_tasks: list[asyncio.Task] = []
        self._closed = False
        self.enable_graph = enable_graph
        default_weights = (
            graph_model_path
            if graph_model_path is not None
            else os.path.splitext(db_path)[0] + "_mixhop.pt"
        )
        self.graph_engine: Optional[RelationalGraphEngine] = (
            RelationalGraphEngine(default_weights) if enable_graph else None
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def initialize(self) -> None:
        """Open DB connection, create tables, register this session."""
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self.db = await aiosqlite.connect(self.db_path)
        self.db.row_factory = aiosqlite.Row
        await self.db.executescript(_SCHEMA)
        now = _now()
        await self.db.execute(
            "INSERT OR IGNORE INTO session_index (session_id, started_at) VALUES (?, ?)",
            (self.session_id, now),
        )
        await self.db.commit()
        await self._seed_permanent_facts()
        if self.enable_graph:
            await self._backfill_graph_if_needed()
        logger.info("Memory DB ready at %s (session %s)", self.db_path, self.session_id[:8])

    async def _seed_permanent_facts(self) -> None:
        """Re-insert code-backed permanent facts so a rebuilt DB heals itself."""
        if self.db is None:
            return
        facts = permanent_facts()
        if not facts:
            return
        now = _now()
        try:
            cursor = await self.db.execute(
                "SELECT fact FROM semantic_memory WHERE category = 'permanent'"
            )
            known = {row["fact"] for row in await cursor.fetchall()}
            for _, text in facts:
                if text in known:
                    continue
                await self.db.execute(
                    """INSERT INTO semantic_memory
                       (fact, category, importance, source_session,
                        created_at, last_accessed, access_count)
                       VALUES (?, 'permanent', 10, ?, ?, ?, 1)""",
                    (text, self.session_id, now, now),
                )
            await self.db.commit()
        except Exception as e:
            logger.warning("Could not seed permanent facts: %s", e)

    async def close(self) -> None:
        """Close DB connection. Safe to call multiple times."""
        if self._closed:
            return
        self._closed = True
        if self.db:
            try:
                await self.db.close()
            except Exception:
                pass
            self.db = None

    async def __aenter__(self) -> "MemoryManager":
        await self.initialize()
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    # ── Turn Capture ──────────────────────────────────────────────────────────

    async def capture_turn(self, role: str, content: str) -> None:
        """
        Save one conversation turn to episodic memory.
        Safe to call even if DB is closed (will silently skip).
        """
        if self._closed or self.db is None:
            return
        content = content.strip()
        if not content:
            return

        # Deduplicate consecutive identical turns (echo artifacts)
        if self._captured_turns and self._captured_turns[-1] == (role, content):
            return

        self._captured_turns.append((role, content))
        try:
            await self.db.execute(
                "INSERT INTO episodic_memory (session_id, timestamp, role, content) "
                "VALUES (?, ?, ?, ?)",
                (self.session_id, _now(), role, content),
            )
            await self.db.commit()
        except Exception as e:
            logger.warning("capture_turn failed: %s", e)

    def schedule_capture(self, role: str, content: str) -> None:
        """
        Thread-safe, fire-and-forget version of capture_turn.
        Use this from synchronous event callbacks.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("schedule_capture called without a running event loop")
            return
        try:
            task = loop.create_task(self.capture_turn(role, content))
            self._pending_tasks.append(task)
            task.add_done_callback(self._discard_pending)
        except Exception as e:
            logger.warning("schedule_capture failed: %s", e)

    def _discard_pending(self, task: asyncio.Task) -> None:
        """Remove a finished capture task without raising if already drained."""
        try:
            self._pending_tasks.remove(task)
        except ValueError:
            pass

    async def drain_pending(self) -> None:
        """Wait for all in-flight capture tasks to finish before consolidation."""
        if self._pending_tasks:
            await asyncio.gather(*self._pending_tasks, return_exceptions=True)
        await asyncio.sleep(0.1)

    # ── Consolidation ─────────────────────────────────────────────────────────

    async def consolidate_session(self) -> None:
        """
        Run post-session consolidation:
        1. Build transcript from captured turns
        2. Try Gemini Flash (text) to extract facts + summary
        3. Fall back to local extraction if API is unavailable/quota exceeded
        4. Upsert facts into semantic_memory
        5. Write session summary to session_index
        """
        if self.db is None:
            return

        if not self._captured_turns:
            logger.info("No turns to consolidate for session %s", self.session_id[:8])
            await self.db.execute(
                "DELETE FROM session_index WHERE session_id = ?", (self.session_id,)
            )
            await self.db.commit()
            return

        logger.info(
            "Consolidating session %s (%d turns)...",
            self.session_id[:8],
            len(self._captured_turns),
        )

        transcript = self._build_transcript()

        result = await self._call_consolidation_llm(transcript)
        if result is None:
            logger.info("AI consolidation unavailable — using local fallback")
            result = self._local_consolidation(transcript)

        await self._save_facts(result.get("facts", []))
        await self._save_procedures(result.get("procedures", []))
        await self._save_preferences(result.get("preferences", []))
        await self._close_session_record(
            summary=result.get("summary", ""),
            mood=result.get("mood", ""),
            topics=result.get("topics", []),
        )
        await self._mark_turns_consolidated()
        if self.enable_graph:
            await self._sync_session_graph(
                summary=result.get("summary", ""),
                mood=result.get("mood", ""),
                topics=result.get("topics", []),
            )
        logger.info("Consolidation complete for session %s", self.session_id[:8])

    def _build_transcript(self) -> str:
        lines = []
        for role, content in self._captured_turns:
            label = "User" if role == "user" else "2026"
            lines.append(f"{label}: {content}")
        return "\n".join(lines)

    def _local_consolidation(self, transcript: str) -> dict:
        """
        Local fallback consolidation — works without any API calls.
        Extracts basic facts using regex patterns and heuristics.
        """
        user_turns = [c for r, c in self._captured_turns if r == "user"]
        all_text = ". ".join(t.rstrip(".!?") for t in user_turns)

        now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
        turn_count = len(self._captured_turns)
        summary = f"Conversation with {turn_count} messages on {now_str}."
        if user_turns:
            last = user_turns[-1][:80]
            summary += f' Last thing user said: "{last}"'

        facts = []
        seen_texts = set()

        def add_fact(text: str, category: str, importance: int) -> None:
            key = text.lower().strip()
            if key and key not in seen_texts:
                seen_texts.add(key)
                facts.append({"text": text, "category": category, "importance": importance})

        _STOP = {
            "and", "i", "my", "the", "a", "an", "to", "for", "with",
            "in", "on", "at", "of", "it", "is", "me", "you",
        }

        def _clean_word(w: str) -> str:
            w = w.strip().rstrip(".,!?:;")
            return w if w.lower() not in _STOP else ""

        # Name extraction
        name_patterns = [
            r"(?:my name is|i'm|i am|call me)\s+(\w+)",
            r"(?:name'?s)\s+(\w+)",
        ]
        for pat in name_patterns:
            m = re.search(pat, all_text, re.IGNORECASE)
            if m:
                name = m.group(1).strip().rstrip(".,!?")
                if name.lower() not in ("2026", "user"):
                    add_fact(f"User's name is {name}", "person", 10)

        # Preferences: like/love/enjoy/hate/dislike
        pref_matches = re.finditer(
            r"(?:i|user)\s+(?:really\s+)?(like|love|enjoy|adore|hate|dislike|don't\s+like|can't\s+stand)\s+(\w+(?:\s+\w+)?)",
            all_text,
            re.IGNORECASE,
        )
        for m in pref_matches:
            verb = m.group(1).lower()
            thing = _clean_word(m.group(2))
            if thing:
                if verb in ("hate", "dislike", "don't like", "can't stand"):
                    add_fact(f"User dislikes {thing}", "preference", 7)
                else:
                    add_fact(f"User likes {thing}", "preference", 7)

        # Possessions: I have a/an/my
        poss_matches = re.finditer(
            r"(?:(?:i have|i've got)\s+(?:a|an|my)?\s*|my\s+)(\w+(?:\s+\w+)?(?:named?\s+\w+)?)",
            all_text,
            re.IGNORECASE,
        )
        for m in poss_matches:
            thing = m.group(1).strip().rstrip(".,!?")
            cleaned = _clean_word(thing.split()[0])
            if (
                cleaned
                and cleaned not in ("name",)
                and len(thing) > 2
                and not thing.lower().startswith("name is")
            ):
                add_fact(f"User has {thing}", "other", 6)

        # Location
        loc_matches = re.finditer(
            r"(?:i live in|i'm from|i am from|i am located in|i stay in)\s+(\w+)",
            all_text,
            re.IGNORECASE,
        )
        for m in loc_matches:
            loc = _clean_word(m.group(1))
            if loc and loc.lower() not in ("it", "here", "there"):
                add_fact(f"User is from {loc}", "other", 7)

        # Age
        age_matches = re.finditer(
            r"(?:i'?m?|i am)\s+(\d+)\s*(?:years?\s*old|yo)",
            all_text,
            re.IGNORECASE,
        )
        for m in age_matches:
            add_fact(f"User is {m.group(1)} years old", "person", 8)

        # Explicit remember requests
        if re.search(r"(?:remember|don't forget|note that|keep in mind)", all_text, re.IGNORECASE):
            sentences = re.split(r"[.!?]+", all_text)
            for sent in sentences:
                if re.search(r"(?:remember|don't forget)", sent, re.IGNORECASE):
                    sent = sent.strip()
                    if sent and len(sent) > 10:
                        add_fact(sent[:120], "other", 9)

        # Save user statements as topic facts if we have very few facts
        if len(facts) < 3:
            for turn in user_turns:
                turn = turn.strip()
                if len(turn) > 15 and turn.lower() not in [f["text"].lower() for f in facts]:
                    add_fact(turn[:100], "topic", 3)
                    if len(facts) >= 5:
                        break

        # Mood detection
        mood = "neutral"
        happy_words = ["happy", "great", "awesome", "nice", "love", "wonderful", "amazing", "good"]
        sad_words = ["sad", "bad", "terrible", "awful", "hate", "horrible", "depressed"]
        excited_words = ["excited", "amazing", "incredible", "wow", "awesome", "cool"]
        text_lower = all_text.lower()
        if any(w in text_lower for w in excited_words):
            mood = "excited"
        elif any(w in text_lower for w in happy_words):
            mood = "happy"
        elif any(w in text_lower for w in sad_words):
            mood = "sad"

        return {
            "summary": summary,
            "mood": mood,
            "topics": [f["category"] for f in facts[:5]],
            "facts": facts,
        }

    async def _call_consolidation_llm(self, transcript: str) -> Optional[dict]:
        """Call Gemini Flash (text API) to consolidate the transcript."""
        from google import genai
        from google.genai import types as gtypes

        api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            logger.warning("No Gemini API key configured — skipping consolidation LLM")
            return None

        attempts = 3
        delays = (0.75, 2.0)
        last_error = "unknown error"

        client = genai.Client(api_key=api_key)
        prompt = CONSOLIDATION_PROMPT.replace("{transcript}", transcript)

        for attempt in range(1, attempts + 1):
            try:
                response = await client.aio.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=gtypes.GenerateContentConfig(
                        temperature=0.1,
                        max_output_tokens=8192,
                    ),
                )
                raw = response.text or ""
                return json.loads(_clean_json(raw))

            except json.JSONDecodeError as e:
                last_error = f"JSON parse failed: {e}"
            except Exception as e:
                last_error = str(e) or e.__class__.__name__

            if attempt < attempts:
                wait = delays[min(attempt - 1, len(delays) - 1)] + random.uniform(0, 0.3)
                logger.warning(
                    "Consolidation attempt %d/%d failed (%s) — retrying in %.1fs",
                    attempt,
                    attempts,
                    last_error[:120],
                    wait,
                )
                await asyncio.sleep(wait)

        logger.error(
            "Consolidation LLM call failed after %d attempts: %s", attempts, last_error
        )
        return None

    async def _save_facts(self, facts: list[dict]) -> None:
        """Upsert facts into semantic_memory with fuzzy deduplication."""
        if not facts or self.db is None:
            return

        cursor = await self.db.execute("SELECT id, fact, importance FROM semantic_memory")
        existing = [dict(row) for row in await cursor.fetchall()]

        now = _now()
        for fact_data in facts:
            fact_text = (fact_data.get("text") or "").strip()
            if not fact_text:
                continue
            category = fact_data.get("category", "other")
            importance = max(1, min(10, int(fact_data.get("importance", 5))))

            matched_id = None
            matched_importance = 0
            for row in existing:
                if _similarity(fact_text, row["fact"]) >= self.SIMILARITY_THRESHOLD:
                    matched_id = row["id"]
                    matched_importance = row["importance"]
                    break

            try:
                if matched_id is None:
                    await self.db.execute(
                        """INSERT INTO semantic_memory
                           (fact, category, importance, source_session,
                            created_at, last_accessed, access_count)
                           VALUES (?, ?, ?, ?, ?, ?, 1)""",
                        (fact_text, category, importance, self.session_id, now, now),
                    )
                    new_id = (
                        await (await self.db.execute("SELECT last_insert_rowid()")).fetchone()
                    )[0]
                    existing.append({"id": new_id, "fact": fact_text, "importance": importance})
                else:
                    new_importance = max(matched_importance, importance)
                    await self.db.execute(
                        """UPDATE semantic_memory
                           SET importance = ?, last_accessed = ?, access_count = access_count + 1
                           WHERE id = ?""",
                        (new_importance, now, matched_id),
                    )
            except Exception as e:
                logger.warning("Failed to save fact '%s': %s", fact_text[:40], e)

        await self.db.commit()

    async def _close_session_record(
        self,
        summary: Optional[str],
        mood: str = "",
        topics: Optional[list] = None,
    ) -> None:
        if self.db is None:
            return
        if not summary:
            date_str = _now()[:10]
            summary = f"Conversation with {len(self._captured_turns)} messages on {date_str}."
        topics_json = json.dumps(topics or [], ensure_ascii=False)
        now = _now()
        await self.db.execute(
            """UPDATE session_index
               SET ended_at = ?, turn_count = ?, summary = ?, mood = ?, topics = ?
               WHERE session_id = ?""",
            (now, len(self._captured_turns), summary, mood, topics_json, self.session_id),
        )
        await self.db.commit()

    async def _mark_turns_consolidated(self) -> None:
        if self.db is None:
            return
        await self.db.execute(
            "UPDATE episodic_memory SET consolidated = 1 WHERE session_id = ?",
            (self.session_id,),
        )
        await self.db.commit()

    # ── Retrieval ─────────────────────────────────────────────────────────────

    async def retrieve_context(self, query: str = "") -> dict:
        """
        Fetch everything 2026 needs to remember at the start of a session:
        - Last 5 session summaries
        - Top 50 facts (by importance, then recency, refined by MixHop/N-GCN)
        - Last 12 turns from the most recent previous session
        - Top 10 learned procedures
        - Top 15 preference rules
        - Last 8 failures
        - Multi-hop relational graph insights & stats
        """
        ctx: dict = {
            "session_summaries": [],
            "facts": [],
            "recent_turns": [],
            "procedures": [],
            "preferences": [],
            "failures": [],
            "graph_insights": [],
            "graph_stats": {"nodes": 0, "edges": 0, "hop_profile": {}},
        }
        if self.db is None:
            return ctx
        try:
            ctx["session_summaries"] = await self._get_session_summaries(limit=5)
            ctx["facts"] = await self._get_top_facts(limit=50)
            ctx["recent_turns"] = await self._get_recent_turns(limit=12)
            ctx["procedures"] = await self._get_procedures(limit=10)
            ctx["preferences"] = await self._get_preferences(limit=15)
            ctx["failures"] = await self._get_recent_failures(limit=8)
            if self.enable_graph and self.graph_engine is not None:
                await self._apply_graph_ranking(ctx, query)
        except Exception as e:
            logger.error("retrieve_context failed: %s", e)
        return ctx

    async def _get_session_summaries(self, limit: int) -> list[dict]:
        cursor = await self.db.execute(
            """SELECT session_id, started_at, summary, mood, topics
               FROM session_index
               WHERE session_id != ? AND summary IS NOT NULL AND summary != ''
               ORDER BY started_at DESC
               LIMIT ?""",
            (self.session_id, limit),
        )
        rows = await cursor.fetchall()
        result = []
        for row in rows:
            try:
                topics = json.loads(row["topics"]) if row["topics"] else []
            except Exception:
                topics = []
            result.append({
                "date": (row["started_at"] or "")[:10],
                "summary": row["summary"] or "",
                "mood": row["mood"] or "",
                "topics": topics,
            })
        return result

    async def _get_top_facts(self, limit: int) -> list[dict]:
        cursor = await self.db.execute(
            """SELECT id, fact, category, importance, last_accessed
               FROM semantic_memory
               WHERE category != 'permanent'
               ORDER BY importance DESC, last_accessed DESC
               LIMIT ?""",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {
                "id": row["id"],
                "text": row["fact"],
                "category": row["category"],
                "importance": row["importance"],
            }
            for row in rows
        ]

    async def _get_recent_turns(self, limit: int) -> list[dict]:
        """Get the last N turns from the most recent completed session."""
        cursor = await self.db.execute(
            """SELECT session_id FROM session_index
               WHERE session_id != ? AND summary IS NOT NULL AND summary != ''
               ORDER BY started_at DESC LIMIT 1""",
            (self.session_id,),
        )
        row = await cursor.fetchone()
        if not row:
            return []
        prev_session_id = row["session_id"]

        cursor = await self.db.execute(
            """SELECT role, content FROM episodic_memory
               WHERE session_id = ?
               ORDER BY id DESC LIMIT ?""",
            (prev_session_id, limit),
        )
        rows = await cursor.fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    # ── Failure logging (decision layer) ────────────────────────────────────

    async def record_failure(
        self,
        user_message: str,
        tool: str,
        reason: str,
        args: dict | None = None,
    ) -> None:
        if self._closed or self.db is None:
            return
        try:
            now = _now()
            cursor = await self.db.execute(
                """INSERT INTO failure_log
                   (user_message, tool, reason, args_json, session_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    user_message[:500],
                    tool,
                    reason[:500],
                    json.dumps(args or {}, ensure_ascii=False),
                    self.session_id,
                    now,
                ),
            )
            failure_id = cursor.lastrowid
            if self.enable_graph and failure_id is not None:
                f_node = f"failure:{failure_id}"
                t_node = f"topic:{_slug(tool or 'unknown')}"
                s_node = f"session:{self.session_id}"
                await self._upsert_graph_node(
                    f_node,
                    "failure",
                    f"Wrong tool {tool}: {reason[:120]}",
                    ref_table="failure_log",
                    ref_id=str(failure_id),
                    importance=8.0,
                    now=now,
                )
                await self._upsert_graph_node(
                    t_node, "topic", tool or "tool", importance=6.0, now=now
                )
                await self._upsert_graph_node(
                    s_node, "session", f"Session {self.session_id[:8]}", importance=5.0, now=now
                )
                await self._upsert_graph_edge(f_node, t_node, "FAILED_ON", 1.0, self.session_id, now)
                await self._upsert_graph_edge(f_node, s_node, "FAILED_IN", 1.0, self.session_id, now)
            await self.db.commit()
        except Exception as e:
            logger.warning("record_failure failed: %s", e)

    async def _save_procedures(self, procedures: list[dict]) -> None:
        if not procedures or self.db is None:
            return
        now = _now()
        for proc in procedures:
            name = (proc.get("name") or "").strip()
            steps = (proc.get("steps") or "").strip()
            if not name or not steps:
                continue
            trigger = (proc.get("trigger_phrase") or "").strip()
            try:
                await self.db.execute(
                    """INSERT INTO procedural_memory
                       (name, steps, trigger_phrase, source_session, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (name, steps, trigger, self.session_id, now),
                )
            except Exception as e:
                logger.warning("Failed to save procedure '%s': %s", name[:30], e)
        await self.db.commit()

    async def _save_preferences(self, preferences: list[dict]) -> None:
        if not preferences or self.db is None:
            return
        now = _now()
        for pref in preferences:
            rule = (pref.get("rule") or "").strip()
            if not rule:
                continue
            importance = max(1, min(10, int(pref.get("importance", 7))))
            try:
                await self.db.execute(
                    """INSERT INTO preference_rules
                       (rule, importance, source_session, created_at)
                       VALUES (?, ?, ?, ?)""",
                    (rule, importance, self.session_id, now),
                )
            except Exception as e:
                logger.warning("Failed to save preference: %s", e)
        await self.db.commit()

    async def _get_procedures(self, limit: int) -> list[dict]:
        cursor = await self.db.execute(
            """SELECT name, steps, trigger_phrase FROM procedural_memory
               ORDER BY use_count DESC, created_at DESC LIMIT ?""",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {"name": r["name"], "steps": r["steps"], "trigger": r["trigger_phrase"] or ""}
            for r in rows
        ]

    async def _get_preferences(self, limit: int) -> list[dict]:
        cursor = await self.db.execute(
            """SELECT rule, importance FROM preference_rules
               ORDER BY importance DESC, created_at DESC LIMIT ?""",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [{"rule": r["rule"], "importance": r["importance"]} for r in rows]

    async def _get_recent_failures(self, limit: int) -> list[dict]:
        cursor = await self.db.execute(
            """SELECT user_message, tool, reason, created_at FROM failure_log
               ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {
                "user_message": r["user_message"],
                "tool": r["tool"],
                "reason": r["reason"],
                "date": (r["created_at"] or "")[:10],
            }
            for r in rows
        ]

    # ── Context Block Builder ─────────────────────────────────────────────────

    def build_memory_block(self, context: dict) -> str:
        """
        Format retrieved context as a structured memory block
        to prepend to 2026's system instructions.
        """
        permanent = render_block()
        lines = [
            "+========================================+",
            "|       2026'S PERSISTENT MEMORY         |",
            "+========================================+",
            "",
        ]

        summaries = context.get("session_summaries", [])
        if summaries:
            lines.append(">> PREVIOUS SESSIONS")
            for s in summaries:
                mood = f" [{s['mood']}]" if s.get("mood") else ""
                lines.append(f"  {s['date']}{mood}: {s['summary']}")
            lines.append("")
        else:
            lines.append(">> This is our first conversation - no previous memory.")
            lines.append("")

        facts = context.get("facts", [])
        if facts:
            lines.append(">> EVERYTHING 2026 KNOWS ABOUT THE USER")
            category_order = [
                "person", "preference", "relationship",
                "goal", "habit", "emotion", "event", "topic", "other",
            ]
            category_labels = {
                "person": "People & Identity",
                "preference": "Likes & Dislikes",
                "relationship": "Relationships",
                "goal": "Goals & Dreams",
                "habit": "Habits & Routines",
                "emotion": "Emotions & Feelings",
                "event": "Events & Experiences",
                "topic": "Topics of Interest",
                "other": "Other Details",
            }
            grouped: dict[str, list[str]] = {}
            for f in facts:
                cat = f.get("category", "other")
                grouped.setdefault(cat, []).append(f["text"])

            for cat in category_order:
                if cat in grouped:
                    lines.append(f"  [{category_labels.get(cat, cat.title())}]")
                    for text in grouped[cat]:
                        lines.append(f"    - {text}")
            lines.append("")

        recent = context.get("recent_turns", [])
        if recent:
            lines.append(">> WHERE WE LEFT OFF (last conversation ending)")
            for t in recent:
                label = "User" if t["role"] == "user" else "2026"
                lines.append(f"  {label}: {t['content']}")
            lines.append("")

        prefs = context.get("preferences", [])
        if prefs:
            lines.append(">> THE USER'S RULES FOR HOW I SHOULD BEHAVE")
            for p in prefs:
                lines.append(f"  - {p['rule']}")
            lines.append("")

        procedures = context.get("procedures", [])
        if procedures:
            lines.append(">> LEARNED WORKFLOWS (use when triggered)")
            for proc in procedures:
                trigger = f" (when: {proc['trigger']})" if proc.get("trigger") else ""
                lines.append(f"  [{proc['name']}]{trigger}: {proc['steps']}")
            lines.append("")

        failures = context.get("failures", [])
        if failures:
            lines.append(">> PAST MISTAKES — DO NOT REPEAT")
            for f in failures[:5]:
                lines.append(
                    f"  - Wrong tool '{f['tool']}' for: \"{f['user_message'][:60]}\" "
                    f"→ {f['reason'][:80]}"
                )
            lines.append("")

        insights = context.get("graph_insights", [])
        if insights:
            lines.append(">> MULTI-HOP RELATIONAL CONTEXT (MixHop / N-GCN)")
            for ins in insights[:6]:
                hop_tag = f"{ins['hop']}-hop" if ins.get("hop") else "graph"
                lines.append(f"  - [{hop_tag} | {ins['node_type']}] {ins['label']}")
            lines.append("")

        lines.append("Use ALL of the above naturally in conversation.")
        lines.append("Never say 'according to my memory' - just know it.")
        lines.append("=" * 42)

        body = "\n".join(lines)
        MAX_MEMORY_CHARS = 12000
        suffix = "\n[...older memory trimmed to fit the prompt budget]"

        if permanent:
            budget = MAX_MEMORY_CHARS - len(permanent) - 2
            if budget < 0:
                return permanent
            if len(body) > budget:
                body = body[: max(0, budget - len(suffix))].rsplit("\n", 1)[0]
                body += suffix
            return f"{permanent}\n\n{body}"

        if len(body) > MAX_MEMORY_CHARS:
            body = body[: max(0, MAX_MEMORY_CHARS - len(suffix))].rsplit("\n", 1)[0]
            body += suffix
        return body

    # ── Relational Knowledge Graph (MixHop & N-GCN) ───────────────────────────

    async def _upsert_graph_node(
        self,
        node_id: str,
        node_type: str,
        label: str,
        *,
        ref_table: str = "",
        ref_id: str = "",
        category: str = "other",
        importance: float = 5.0,
        now: str | None = None,
    ) -> None:
        if self.db is None or not label.strip():
            return
        ts = now or _now()
        await self.db.execute(
            """INSERT INTO memory_nodes
                   (node_id, node_type, ref_table, ref_id, label, category, importance, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(node_id) DO UPDATE SET
                   label = excluded.label,
                   category = excluded.category,
                   importance = MAX(memory_nodes.importance, excluded.importance),
                   updated_at = excluded.updated_at""",
            (node_id, node_type, ref_table, ref_id, label.strip(), category, float(importance), ts, ts),
        )

    async def _upsert_graph_edge(
        self,
        src_node: str,
        dst_node: str,
        relation: str,
        weight: float,
        session_id: str,
        now: str | None = None,
    ) -> None:
        if self.db is None or src_node == dst_node:
            return
        ts = now or _now()
        await self.db.execute(
            """INSERT INTO memory_edges (src_node, dst_node, relation, weight, session_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(src_node, dst_node, relation) DO UPDATE SET
                   weight = MAX(memory_edges.weight, excluded.weight)""",
            (src_node, dst_node, relation, float(weight), session_id, ts),
        )

    async def _backfill_graph_if_needed(self) -> None:
        """Migrate pre-existing flat SQLite memory rows into the relational graph."""
        if self.db is None:
            return
        count_row = await (await self.db.execute("SELECT COUNT(*) AS n FROM memory_nodes")).fetchone()
        if count_row and count_row["n"] > 0:
            return

        now = _now()
        sessions = await (
            await self.db.execute(
                "SELECT session_id, summary, mood, topics FROM session_index WHERE summary IS NOT NULL AND summary != ''"
            )
        ).fetchall()
        for s in sessions:
            s_node = f"session:{s['session_id']}"
            await self._upsert_graph_node(
                s_node,
                "session",
                s["summary"] or f"Session {s['session_id'][:8]}",
                ref_table="session_index",
                ref_id=s["session_id"],
                category=s["mood"] or "neutral",
                importance=6.0,
                now=now,
            )
            try:
                topics = json.loads(s["topics"]) if s["topics"] else []
            except Exception:
                topics = []
            for topic in topics:
                t_clean = str(topic).strip()
                if not t_clean:
                    continue
                t_node = f"topic:{_slug(t_clean)}"
                await self._upsert_graph_node(t_node, "topic", t_clean, importance=6.0, now=now)
                await self._upsert_graph_edge(s_node, t_node, "HAS_TOPIC", 0.9, s["session_id"], now)

        facts = await (
            await self.db.execute(
                "SELECT id, fact, category, importance, source_session FROM semantic_memory WHERE category != 'permanent'"
            )
        ).fetchall()
        for f in facts:
            f_node = f"fact:{f['id']}"
            await self._upsert_graph_node(
                f_node,
                "fact",
                f["fact"],
                ref_table="semantic_memory",
                ref_id=str(f["id"]),
                category=f["category"],
                importance=float(f["importance"]),
                now=now,
            )
            s_node = f"session:{f['source_session']}"
            await self._upsert_graph_edge(f_node, s_node, "MENTIONED_IN", 1.0, f["source_session"], now)
            for ent in _extract_entities(f["fact"]):
                e_node = f"entity:{_slug(ent)}"
                await self._upsert_graph_node(e_node, "entity", ent, importance=7.0, now=now)
                await self._upsert_graph_edge(f_node, e_node, "ABOUT_ENTITY", 1.0, f["source_session"], now)

        await self.db.commit()

    async def _sync_session_graph(
        self,
        summary: str = "",
        mood: str = "",
        topics: Optional[list] = None,
    ) -> None:
        """Materialize session facts, entities, preferences, and procedures into graph tables."""
        if self.db is None:
            return
        now = _now()
        s_node = f"session:{self.session_id}"
        await self._upsert_graph_node(
            s_node,
            "session",
            summary or f"Session {self.session_id[:8]}",
            ref_table="session_index",
            ref_id=self.session_id,
            category=mood or "neutral",
            importance=6.0,
            now=now,
        )

        # Link sequential sessions for multi-hop temporal continuity
        prev_row = await (
            await self.db.execute(
                """SELECT session_id FROM session_index
                   WHERE session_id != ? AND summary IS NOT NULL AND summary != ''
                   ORDER BY started_at DESC LIMIT 1""",
                (self.session_id,),
            )
        ).fetchone()
        if prev_row:
            await self._upsert_graph_edge(
                f"session:{prev_row['session_id']}", s_node, "NEXT_SESSION", 0.7, self.session_id, now
            )

        topic_nodes: list[str] = []
        for topic in topics or []:
            t_clean = str(topic).strip()
            if not t_clean:
                continue
            t_node = f"topic:{_slug(t_clean)}"
            topic_nodes.append(t_node)
            await self._upsert_graph_node(t_node, "topic", t_clean, importance=6.0, now=now)
            await self._upsert_graph_edge(s_node, t_node, "HAS_TOPIC", 0.9, self.session_id, now)

        anchor_nodes: list[str] = [s_node, *topic_nodes]

        # Link facts from this session (and detect entity overlaps / contrasts)
        fact_rows = await (
            await self.db.execute(
                """SELECT id, fact, category, importance FROM semantic_memory
                   WHERE source_session = ? AND category != 'permanent'""",
                (self.session_id,),
            )
        ).fetchall()

        for row in fact_rows:
            f_node = f"fact:{row['id']}"
            anchor_nodes.append(f_node)
            await self._upsert_graph_node(
                f_node,
                "fact",
                row["fact"],
                ref_table="semantic_memory",
                ref_id=str(row["id"]),
                category=row["category"],
                importance=float(row["importance"]),
                now=now,
            )
            await self._upsert_graph_edge(f_node, s_node, "MENTIONED_IN", 1.0, self.session_id, now)
            for t_node in topic_nodes[:3]:
                await self._upsert_graph_edge(f_node, t_node, "IN_TOPIC", 0.75, self.session_id, now)

            for ent in _extract_entities(row["fact"]):
                e_node = f"entity:{_slug(ent)}"
                anchor_nodes.append(e_node)
                await self._upsert_graph_node(e_node, "entity", ent, importance=7.0, now=now)
                await self._upsert_graph_edge(f_node, e_node, "ABOUT_ENTITY", 1.0, self.session_id, now)

                # Connect contrasting facts sharing the same entity for MixHop delta reasoning
                prior_links = await (
                    await self.db.execute(
                        """SELECT mn.node_id, mn.label FROM memory_edges me
                           JOIN memory_nodes mn ON mn.node_id = me.src_node
                           WHERE me.dst_node = ? AND me.src_node != ? AND mn.node_type = 'fact'
                           LIMIT 10""",
                        (e_node, f_node),
                    )
                ).fetchall()
                for prior in prior_links:
                    if _has_contrasting_polarity(row["fact"], prior["label"]):
                        await self._upsert_graph_edge(
                            f_node, prior["node_id"], "CONTRASTS_WITH", 0.95, self.session_id, now
                        )

        # Link preference rules from this session
        pref_rows = await (
            await self.db.execute(
                "SELECT id, rule, importance FROM preference_rules WHERE source_session = ?",
                (self.session_id,),
            )
        ).fetchall()
        for row in pref_rows:
            p_node = f"pref:{row['id']}"
            anchor_nodes.append(p_node)
            await self._upsert_graph_node(
                p_node,
                "preference",
                row["rule"],
                ref_table="preference_rules",
                ref_id=str(row["id"]),
                importance=float(row["importance"]),
                now=now,
            )
            await self._upsert_graph_edge(p_node, s_node, "PREFERENCE_IN", 1.0, self.session_id, now)
            for ent in _extract_entities(row["rule"]):
                e_node = f"entity:{_slug(ent)}"
                await self._upsert_graph_node(e_node, "entity", ent, importance=7.0, now=now)
                await self._upsert_graph_edge(p_node, e_node, "ABOUT_ENTITY", 0.9, self.session_id, now)

        # Link procedural workflows from this session
        proc_rows = await (
            await self.db.execute(
                "SELECT id, name, steps, trigger_phrase FROM procedural_memory WHERE source_session = ?",
                (self.session_id,),
            )
        ).fetchall()
        for row in proc_rows:
            pr_node = f"proc:{row['id']}"
            anchor_nodes.append(pr_node)
            label = f"{row['name']}: {row['steps']}"
            await self._upsert_graph_node(
                pr_node,
                "procedure",
                label,
                ref_table="procedural_memory",
                ref_id=str(row["id"]),
                importance=8.0,
                now=now,
            )
            await self._upsert_graph_edge(pr_node, s_node, "LEARNED_IN", 1.0, self.session_id, now)
            for ent in _extract_entities(f"{row['name']} {row['trigger_phrase'] or ''}"):
                e_node = f"entity:{_slug(ent)}"
                await self._upsert_graph_node(e_node, "entity", ent, importance=7.0, now=now)
                await self._upsert_graph_edge(pr_node, e_node, "TRIGGERS_ON", 0.9, self.session_id, now)

        await self.db.commit()

        # Run incremental inductive MixHop + N-GCN adaptation on updated graph
        if self.graph_engine is not None:
            nodes, edges = await self._load_graph_tensors_source()
            loss = await asyncio.to_thread(
                self.graph_engine.fit_incremental, nodes, edges, anchor_nodes
            )
            if loss > 0:
                logger.info(
                    "MixHop+N-GCN inductive update: loss=%.4f | nodes=%d edges=%d | hops=%s",
                    loss,
                    len(nodes),
                    len(edges),
                    self.graph_engine.model.hop_importance_profile(),
                )

    async def _load_graph_tensors_source(self) -> tuple[list[dict], list[dict]]:
        if self.db is None:
            return [], []
        n_rows = await (
            await self.db.execute(
                "SELECT node_id, node_type, ref_table, ref_id, label, category, importance FROM memory_nodes"
            )
        ).fetchall()
        e_rows = await (
            await self.db.execute(
                "SELECT src_node, dst_node, relation, weight FROM memory_edges"
            )
        ).fetchall()
        nodes = [dict(r) for r in n_rows]
        edges = [dict(r) for r in e_rows]
        return nodes, edges

    async def _apply_graph_ranking(self, ctx: dict, query: str) -> None:
        if self.graph_engine is None:
            return
        nodes, edges = await self._load_graph_tensors_source()
        if not nodes:
            return

        effective_query = query.strip()
        if not effective_query:
            recent_texts = [t["content"] for t in ctx.get("recent_turns", [])[-4:]]
            if not recent_texts and ctx.get("session_summaries"):
                recent_texts = [ctx["session_summaries"][0]["summary"]]
            effective_query = " ".join(recent_texts).strip()

        rank_res = await asyncio.to_thread(
            self.graph_engine.rank_nodes, nodes, edges, query_text=effective_query
        )
        ctx["graph_stats"] = {
            "nodes": rank_res.node_count,
            "edges": rank_res.edge_count,
            "hop_profile": rank_res.hop_profile,
        }

        # Re-rank facts by blending normalized importance with MixHop relational score
        for fact in ctx["facts"]:
            fid = fact.get("id")
            nid = f"fact:{fid}" if fid is not None else ""
            g_score = rank_res.node_scores.get(nid, 0.0)
            fact["graph_score"] = g_score
            if nid in rank_res.hop_distances:
                fact["hop"] = rank_res.hop_distances[nid]

        ctx["facts"].sort(
            key=lambda f: (
                0.65 * (float(f.get("importance", 5)) / 10.0) + 0.35 * float(f.get("graph_score", 0.0))
            ),
            reverse=True,
        )

        # Surface multi-hop associative insights (prioritizing 2-hop+ relational bridges)
        node_lookup = {n["node_id"]: n for n in nodes}
        insights: list[dict] = []
        for nid, score in sorted(rank_res.node_scores.items(), key=lambda kv: kv[1], reverse=True):
            node = node_lookup.get(nid)
            if not node or node["node_type"] in ("session",):
                continue
            hop = rank_res.hop_distances.get(nid)
            if hop is not None and hop >= 2 or (hop is None and node["node_type"] in ("fact", "preference", "procedure")):
                insights.append(
                    {
                        "node_id": nid,
                        "node_type": node["node_type"],
                        "label": node["label"],
                        "score": score,
                        "hop": hop or 2,
                    }
                )
            if len(insights) >= 6:
                break
        ctx["graph_insights"] = insights

    async def query_graph(self, query_text: str, *, limit: int = 10) -> dict:
        """Inductively query the MixHop+N-GCN relational memory graph."""
        if self.db is None or not self.enable_graph or self.graph_engine is None:
            return {"results": [], "hop_profile": {}, "node_count": 0, "edge_count": 0}
        nodes, edges = await self._load_graph_tensors_source()
        rank_res = await asyncio.to_thread(
            self.graph_engine.rank_nodes, nodes, edges, query_text=query_text
        )
        node_lookup = {n["node_id"]: n for n in nodes}
        ranked = []
        for nid, score in sorted(rank_res.node_scores.items(), key=lambda kv: kv[1], reverse=True):
            node = node_lookup.get(nid)
            if not node:
                continue
            ranked.append(
                {
                    "node_id": nid,
                    "node_type": node["node_type"],
                    "label": node["label"],
                    "importance": node["importance"],
                    "score": score,
                    "hop": rank_res.hop_distances.get(nid),
                }
            )
            if len(ranked) >= limit:
                break
        return {
            "results": ranked,
            "hop_profile": rank_res.hop_profile,
            "node_count": rank_res.node_count,
            "edge_count": rank_res.edge_count,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_ENTITY_STOPWORDS = frozenset(
    {
        "user", "users", "2026", "name", "likes", "loves", "dislikes", "hates",
        "lives", "from", "with", "that", "this", "they", "their", "have", "always",
        "never", "about", "years", "very", "really", "also", "when", "then",
        "what", "where", "which", "would", "could", "should", "short", "reply",
        "replies", "keep", "friend", "today", "night", "morning", "weekend",
    }
)


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\u0900-\u097f]+", "_", text.strip().lower()).strip("_")
    return cleaned or "unknown"


def _extract_entities(text: str) -> list[str]:
    """Extract lightweight entities and salient concepts for graph linking."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()

    def add(candidate: str) -> None:
        c = candidate.strip(".,!?:;\"'()[]{}").strip()
        key = c.lower()
        if len(c) >= 3 and key not in _ENTITY_STOPWORDS and key not in seen:
            seen.add(key)
            found.append(c)

    # Capitalized proper nouns / names / places
    for m in re.finditer(r"\b([A-Z][a-zA-Z0-9_-]{2,})\b", text):
        add(m.group(1))

    # Multi-word or salient keywords (English + Hinglish + Devanagari)
    for tok in re.findall(r"[a-zA-Z\u0900-\u097f]{4,}", text):
        add(tok.lower())

    return found[:6]


def _has_contrasting_polarity(text_a: str, text_b: str) -> bool:
    """Detect opposing sentiment/preference cues for MixHop delta edges."""
    pos = ("like", "love", "enjoy", "prefer", "pasand", "favorite")
    neg = ("dislike", "hate", "avoid", "stop", "no longer", "not ", "never", "nafrat")
    a_l, b_l = text_a.lower(), text_b.lower()
    a_pos = any(w in a_l for w in pos)
    a_neg = any(w in a_l for w in neg)
    b_pos = any(w in b_l for w in pos)
    b_neg = any(w in b_l for w in neg)
    return (a_pos and b_neg) or (a_neg and b_pos)


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
