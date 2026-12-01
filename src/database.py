import json
import math
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pauses
import schedules
import task_changes
from config import DAY_STARTS_AT_HOUR, RECALL_MIN_DF, RRF_K, db_path

# Taken from config.db_path() at import; the db test fixture repoints it (and
# MILES_DB_PATH with it) per test.
DB_PATH = db_path()


# ── Schema migrations ──
# Each entry is (version, function). init_db() runs any migration whose
# version is greater than what is recorded in schema_version, in order,
# once. Add new schema changes by appending a new (version, function) pair
# here rather than hand running ALTER TABLE on the Pi.

def _migration_001_memories_v2(conn):
    """Replace the v1 memories table (content/source/created_at/last_referenced/
    relevance_score only) with the richer schema. The table is empty in
    production as of this migration, so drop and recreate instead of
    migrating data."""
    conn.execute("DROP TABLE IF EXISTS memories")
    conn.execute("""
        CREATE TABLE memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            category TEXT,
            source TEXT NOT NULL DEFAULT 'explicit',
            created_at TEXT NOT NULL,
            references_date TEXT,
            volatile INTEGER NOT NULL DEFAULT 0,
            confidence TEXT NOT NULL DEFAULT 'high',
            status TEXT NOT NULL DEFAULT 'active',
            superseded_by INTEGER,
            last_referenced TEXT,
            relevance_score REAL NOT NULL DEFAULT 1.0
        )
    """)


def _migration_002_verification_log_v2(conn):
    """Add embedded_duration_seconds, wake_confidence, and turn_type to
    verification_log. The table has zero rows in production as of this
    migration (Phase 1 logging just went live and hasn't logged an
    attempt yet), so drop and recreate instead of migrating data."""
    conn.execute("DROP TABLE IF EXISTS verification_log")
    conn.execute("""
        CREATE TABLE verification_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            similarity REAL NOT NULL,
            accepted INTEGER NOT NULL,
            threshold_used REAL NOT NULL,
            transcript TEXT,
            duration_seconds REAL NOT NULL,
            embedded_duration_seconds REAL NOT NULL,
            wake_confidence REAL,
            turn_type TEXT NOT NULL
        )
    """)


def _migration_003_verification_outcome(conn):
    """Add an outcome column so attempts that never produced a real embedding
    are separable from genuine accept/reject decisions.

    A clip that trims to no voiced audio still yields a similarity score, and
    that score is meaningless: one such row scored 0.426 and was the only
    rejection in the first ten attempts, which made the sample look like a
    false rejection problem when it was not.

    ALTER rather than recreate, since this table now holds real collected
    data. Existing rows predate the guard and were all genuinely scored."""
    conn.execute(
        "ALTER TABLE verification_log ADD COLUMN outcome TEXT NOT NULL DEFAULT 'scored'"
    )


def _migration_004_acoustic_measures(conn):
    """Log the acoustic correlates of each attempt so distance, loudness, and
    vocal effort can be separated by regression instead of by block labels,
    which depend on reproducing "projecting" consistently by feel.

    snr_db is the one that matters most: simulation puts embedding cosine at
    0.98 for 25dB SNR and 0.68 for 10dB, which is the whole observed score
    range. spectral_tilt is the production side marker, since a close normal
    voice and a far projected voice can arrive at the same level but not with
    the same tilt."""
    for column in ("rms_dbfs REAL", "snr_db REAL", "spectral_tilt REAL"):
        conn.execute(f"ALTER TABLE verification_log ADD COLUMN {column}")


def _migration_005_timing_log(conn):
    """Per turn stage timings.

    The existing "(Total: 5.14s)" print starts after recording ends, so it
    cannot see the endpointing delay, which the user experiences as part of
    the wait. Everything here is measured from the moment the user stopped
    talking instead.

    Every stage column is nullable: an action turn has an action_ms and a
    plain turn does not, a turn that never reaches TTS has no perceived
    latency, and a stage that errors leaves its column empty rather than
    dropping the whole row."""
    conn.execute("""
        CREATE TABLE timing_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            turn_type TEXT NOT NULL,
            action_fired INTEGER NOT NULL DEFAULT 0,
            transcript TEXT,
            speech_end_to_endpoint_ms REAL,
            transcribe_ms REAL,
            verify_ms REAL,
            claude_ttft_ms REAL,
            claude_total_ms REAL,
            tts_ttfb_ms REAL,
            tts_first_audio_ms REAL,
            action_ms REAL,
            total_perceived_ms REAL
        )
    """)


def _migration_006_timing_model(conn):
    """Record which model served each turn, and what it said.

    model supports the TTFT comparison. response is here so answer quality can
    be judged by reading: conversation_history has the text but carries no
    model attribution, so without this column there is no way to tell which
    arm produced a given answer."""
    for column in ("model TEXT", "response TEXT"):
        conn.execute(f"ALTER TABLE timing_log ADD COLUMN {column}")


def _migration_007_response_length_and_cache(conn):
    """Response word count, cache effectiveness, and the sentence assembly gap.

    response_words makes the prompt length change measurable instead of a
    matter of feel. Baseline before the change: median 76 words, p90 117,
    max 120, which is roughly thirty seconds of speech per turn.

    cache_read_tokens exists because prompt caching fails silently. Below the
    model's minimum cacheable prefix the API caches nothing, reports nothing,
    and raises nothing, so a zero here is the only signal.

    first_sentence_ms closes the instrumentation gap that showed up as 754ms
    of unaccounted time: the wait between Claude's first token and the first
    complete sentence reaching the TTS queue."""
    for column in ("response_words INTEGER", "cache_read_tokens INTEGER",
                   "cache_creation_tokens INTEGER", "first_sentence_ms REAL"):
        conn.execute(f"ALTER TABLE timing_log ADD COLUMN {column}")


def _migration_008_max_pause(conn):
    """Longest pause the speaker took mid utterance and then spoke through.

    SILENCE_LIMIT has to clear this value or turns end on hesitation rather
    than on a finished thought. The 0.63s figure it was set against came from
    reading a scripted enrollment phrase, and spontaneous speech pauses longer
    than read speech, so the constant needs tuning from real conversation."""
    conn.execute("ALTER TABLE timing_log ADD COLUMN max_pause_ms REAL")


def _migration_009_recording_path(conn):
    """Where the archived copy of this recording lives.

    command.wav is overwritten every turn, so audio decisions have had to be
    validated against enrollment recordings rather than real commands. This
    links each logged attempt, with its SNR and transcript, back to the audio
    that produced it."""
    conn.execute("ALTER TABLE verification_log ADD COLUMN recording_path TEXT")


def _migration_010_tool_use(conn):
    """Tool call timing on timing_log, plus a log of the calls themselves.

    tool_ms is the tool's own execution: the HTTP round trips for weather, the
    thread spawn for a timer. second_ttft_ms is time to first token on the
    follow up call that speaks about the result, which only happens for tools
    with returns_to_model set. Separating them answers the question the old
    single action_ms could not: when an action turn feels slow, was it the tool
    or was it Claude reading the result back.

    tool_call_log is a sibling of verification_log and timing_log, one row per
    call. Tool results are neither conversation nor memory: putting them in
    conversation_history would replay last Tuesday's weather into the prompt as
    context, and putting them in memories would mix facts about the world at one
    instant with facts about Lethanial. They are here for the same reason the
    other two logs exist, to make a subsystem tunable from data rather than
    from feel.

    arguments and result are stored as text. result is truncated on write; the
    full payload is not worth keeping and a calendar entry or a workout log is
    personal data that should not accumulate without a reason."""
    for column in ("tool_ms REAL", "second_ttft_ms REAL"):
        conn.execute(f"ALTER TABLE timing_log ADD COLUMN {column}")

    conn.execute("""
        CREATE TABLE tool_call_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            arguments TEXT,
            result TEXT,
            is_error INTEGER NOT NULL DEFAULT 0,
            duration_ms REAL,
            model TEXT
        )
    """)


def _migration_011_alert_log(conn):
    """Timer and reminder alerts, and how they got delivered.

    Alerts were the one thing in the system with no record at all. There was no
    way to tell how often one collided with speech, or how late a deferred one
    would be, which meant the delay threshold could only ever be tuned by feel.

    delay_ms is the gap between the alert firing and Lethanial hearing it.
    mode is 'folded' when Nova worked it into a response she was already
    giving, 'spoken' when it was announced on its own."""
    conn.execute("""
        CREATE TABLE alert_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            kind TEXT NOT NULL,
            content TEXT,
            fired_at TEXT,
            delivered_at TEXT NOT NULL,
            delay_ms REAL,
            mode TEXT NOT NULL
        )
    """)


def _migration_012_pronunciations(conn):
    """How to say words the synthesizer gets wrong.

    ElevenLabs reads "Lethanial" as spelled, which is not how it sounds. The
    alias is a respelling fed to the synthesizer in place of the real word.

    ipa and arpabet were stored but unused when this was written, because phoneme
    tags only worked on some models. arpabet is live now: TTS_PHONEME_TAGS in
    config.py sends it, first on flash v2 and since Sep 13 2026 on eleven_v3,
    which keeps the tag. Recording them up front is what made that possible
    without a second migration.

    verified marks aliases actually listened to. An unverified alias is a guess,
    and a wrong guess sounds worse than the original spelling."""
    conn.execute("""
        CREATE TABLE pronunciations (
            id INTEGER PRIMARY KEY,
            grapheme TEXT NOT NULL UNIQUE,
            alias TEXT NOT NULL,
            ipa TEXT,
            arpabet TEXT,
            verified INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    now = datetime.now().isoformat()
    conn.execute(
        """INSERT INTO pronunciations
           (grapheme, alias, ipa, arpabet, verified, created_at, updated_at)
           VALUES (?, ?, ?, ?, 1, ?, ?)""",
        ("Lethanial", "Luhthanyul", "l\u0259\u02c8\u03b8\u00e6nj\u0259l",
         "L AH0 TH AE1 N Y AH0 L", now, now)
    )


def _migration_013_supersede_and_expiry(conn):
    """Make correction and shelf life real.

    Three columns describing this already existed and none of them did anything.
    superseded_by was declared and never written, volatile and references_date
    were written and never read. So the store was append only in practice: a
    memory recorded wrong stayed wrong, and the only remedy was deleting the row
    and losing the fact that it ever changed.

    No new columns are needed for supersede. status is free text and every
    retrieval already filters on 'active', so retiring a row to 'superseded' or
    'expired' removes it from the prompt with no query changes.

    superseded_at is added for the audit trail: superseded_by says what replaced
    a fact, and this says when, which is what makes a chain readable later."""
    conn.execute("ALTER TABLE memories ADD COLUMN superseded_at TEXT")


def _migration_014_memory_tiers_and_search(conn):
    """Split the corpus into what is always in the prompt and what is looked up.

    The corpus outgrew the prompt. Not on cost or latency, both of which were
    measured and are fine well past a thousand memories, but on two things that
    degrade much earlier: the remember tool decides store versus supersede by
    reading the whole list, and that judgment falls apart long before the
    context window does; and a model holding two hundred facts volunteers the
    irrelevant ones.

    tier 1 is resident, tier 2 is retrievable. Everything defaults to 1, so this
    migration changes nothing on its own. A memory only leaves the prompt when
    something deliberately demotes it, because a migration that silently removed
    facts from Nova's context would be a miserable thing to debug.

    The index is FTS5 in external content mode: memories_fts holds the inverted
    index and reaches back into memories by rowid rather than storing a second
    copy of every fact. That costs more careful triggers and buys exactly one
    place where the text lives, which is worth it for a store whose contents are
    personal enough to have been the subject of a history rewrite.

    Triggers cover all three mutations. The delete form is FTS5's, where you
    insert a 'delete' command carrying the old values rather than issuing a
    DELETE, because an external content table cannot read a row that is already
    gone. Getting this wrong leaves the index quietly stale, so if it is ever
    suspect, INSERT INTO memories_fts(memories_fts) VALUES('rebuild') is the
    recovery.

    Nothing filters on status here. Search joins back to memories and filters
    there, which keeps one definition of what active means."""
    conn.execute("ALTER TABLE memories ADD COLUMN tier INTEGER NOT NULL DEFAULT 1")

    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            content='memories',
            content_rowid='id'
        )""")

    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS memories_fts_insert
        AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
        END""")
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS memories_fts_delete
        AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content)
            VALUES ('delete', old.id, old.content);
        END""")
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS memories_fts_update
        AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content)
            VALUES ('delete', old.id, old.content);
            INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
        END""")

    # Backfill. The triggers only see mutations from here on, so every row that
    # already exists has to be indexed once by hand.
    conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")


def _migration_015_retrieval_log(conn):
    """Log every retrieval so the decision about embeddings can be made on data.

    A miss cannot be logged directly, because it is invisible: an empty result
    means either the question was not about him or the words did not line up,
    and nothing in the query distinguishes those. So every retrieval is
    recorded and judged afterwards by hand.

    terms is stored separately from query because both retrieval bugs so far
    were visible in the terms before they were visible in the results. Seeing
    ['did', 'build', 'accelerometer'] explains the wrong answer immediately.

    verdict stays null until a human fills it in. Once enough rows are labelled
    this stops being a log and becomes an eval set built from real questions,
    which is what turns 'add a vector store' from a guess into a measurement."""
    conn.execute("""
        CREATE TABLE retrieval_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            query TEXT NOT NULL,
            terms TEXT NOT NULL,
            returned_ids TEXT NOT NULL,
            scores TEXT,
            hit_count INTEGER NOT NULL,
            verdict TEXT,
            note TEXT
        )
    """)


def _migration_016_memory_embeddings(conn):
    """Vectors for semantic retrieval, one row per memory per model.

    model is part of the key rather than metadata. Embeddings from two
    different models occupy unrelated spaces, so mixing them produces cosine
    scores that are well formed and meaningless. Keying on it means changing
    the model re embeds instead of silently corrupting the ranking.

    Stored as a float32 blob rather than through a vector extension. At 384
    dimensions each row is 1536 bytes, so a corpus in the hundreds is under a
    megabyte, and a brute force dot product in numpy costs less than the query
    that fetched the rows. An index would be machinery for a problem this
    corpus does not have."""
    conn.execute("""
        CREATE TABLE memory_embeddings (
            memory_id INTEGER NOT NULL,
            model TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY (memory_id, model)
        )
    """)


def _migration_017_retrieval_method(conn):
    """Which method surfaced each result, so the eval can attribute credit.

    Hybrid retrieval that only records the fused output cannot answer the one
    question worth asking: did the embeddings earn their place. Storing the
    per method ranks means a labelled miss can be traced to keyword finding
    nothing, semantics finding nothing, or fusion burying a hit that one of
    them had at rank one."""
    conn.execute("ALTER TABLE retrieval_log ADD COLUMN method_ranks TEXT")


def _migration_018_wake_log(conn):
    """Near miss wake word scores, so misses stop being invisible.

    verification_log only gets a row when the wake word fires, so every time
    Nova does not hear "hey nova" there is no trace of it anywhere. "It
    sometimes does not work" cannot be debugged from an empty table.

    Only near misses are recorded. A score of 0.02 is the model correctly
    ignoring the room and there are twelve of those every second; a score of
    0.35 against a 0.4 threshold is the interesting case. The floor keeps this
    table small enough to read.

    The two failure shapes need opposite fixes and cannot be told apart by
    feel: scores clustering just under the threshold mean the threshold is
    wrong, and scores near zero mean the model does not recognise the phrase in
    that voice, which is a training data problem."""
    conn.execute("""
        CREATE TABLE wake_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            score REAL NOT NULL,
            threshold REAL NOT NULL
        )
    """)


def _migration_019_people_and_tiers(conn):
    """Who exists, what they are allowed, and when their birthday is.

    Three things converge on one table. Birthdays are structured recurring data
    that prose cannot answer ("is that soon" is not derivable from a sentence).
    Authorization is a property of a person. And multi speaker verification
    needs somewhere to hang a voiceprint that is not the same row as the
    voiceprint itself.

    tier is Naruto ranks by request, and the important property is that
    recognition and authorization are independent. Enrolling a voice means Nova
    knows who is speaking; it grants nothing. A roommate can be enrolled and
    left at genin, and an unrecognised voice is treated as genin too, so the
    unknown case needs no separate handling.

    Default deny on anything about Lethanial. Classifying 252 memories by
    sensitivity would get it 95 percent right and the other 5 percent would be
    his financial aid figure, so nothing about him leaves hokage unless a
    memory is explicitly marked shareable.

    speaker_enrollments is separate rather than columns here because a person
    exists whether or not their voice is ever enrolled, most rows would be all
    null, and enrollment has its own lifecycle: BACKEND_TODO requires every
    voiceprint be rebuilt when the microphone changes, which is an event about
    the recording and not about the person."""
    conn.execute("""
        CREATE TABLE people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            preferred_name TEXT,
            relationship TEXT,
            birthday TEXT,
            pronunciation TEXT,
            tier TEXT NOT NULL DEFAULT 'genin',
            notes TEXT,
            created_at TEXT NOT NULL,
            UNIQUE (full_name)
        )
    """)
    conn.execute("""
        CREATE TABLE speaker_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL REFERENCES people(id),
            centroid BLOB NOT NULL,
            samples BLOB,
            model TEXT NOT NULL,
            mic TEXT,
            created_at TEXT NOT NULL,
            retired_at TEXT
        )
    """)
    # A memory may be shared below hokage only when this is set. Absent means
    # private, which is the safe direction for a column added to 252 rows.
    conn.execute("ALTER TABLE memories ADD COLUMN shareable INTEGER NOT NULL DEFAULT 0")


def _migration_020_tier_override(conn):
    """A temporary self imposed demotion, so guest behaviour can be tested alone.

    Testing the tier boundary otherwise needs a second person in the room, which
    means it does not get tested. This lets him drop himself to genin, hold a
    conversation as a stranger would, and see what Nova actually withholds.

    Demotion only, and that asymmetry is the whole security argument. Lowering
    your own access cannot be an attack because it removes capability; raising
    it is the thing worth protecting, so it stays at a keyboard. A recording of
    him saying "restore my access" is then worth nothing."""
    conn.execute("ALTER TABLE people ADD COLUMN tier_override TEXT")


def _migration_021_voiceprint_samples(conn):
    """Embeddings kept from real use, so a voiceprint can improve without a
    second enrollment session.

    Staged enrollment is twelve samples of eight seconds across four
    conditions, which is ten minutes of somebody reading prompts and moving
    around a room. That is a thing you do once and never again, so the profile
    stays as good as one afternoon made it. Real conversation produces the same
    audio for free, in the conditions that actually occur.

    The danger is poisoning, and this codebase has already been bitten by it: a
    single enrollment sample at 33 percent voiced audio dragged the centroid's
    average pairwise similarity to 0.63 and caused months of unexplained
    rejections. Automated collection makes that failure quiet and permanent
    rather than loud and one off.

    So collection is deliberately narrow. Only clips well above the accept
    threshold, only clips long enough to embed stably, and nothing is applied
    to the live voiceprint automatically. Samples accumulate here and a human
    runs the recompute, which is the same reasoning behind the memory review
    queue: automated writes into a store that cannot be corrected are worse
    than manual capture.

    mic is recorded because a voiceprint is not portable across microphones.
    Samples gathered on one capsule must not be folded into a centroid built on
    another, and without this column there would be no way to tell."""
    conn.execute("""
        CREATE TABLE voiceprint_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER REFERENCES people(id),
            embedding BLOB NOT NULL,
            similarity REAL NOT NULL,
            duration_seconds REAL NOT NULL,
            model TEXT NOT NULL,
            mic TEXT,
            created_at TEXT NOT NULL,
            applied_at TEXT
        )
    """)


def _migration_022_local_intent_timing(conn):
    """Flag turns answered locally, without Claude.

    These turns were logged already, but with every stage after transcription
    null, including total_perceived_ms: they never reach tts.speak, so nothing
    closed out the measurement. The effect was that the fastest turns in the
    system were the ones missing from the latency numbers, and the reported
    median described the Claude path rather than the room.

    A column rather than inferring it from a null claude_ttft_ms. The two agree
    today, but only because a turn that fails before first token is abandoned
    rather than logged, and that is a property of voice_main's error handling
    rather than anything this table guarantees."""
    conn.execute("ALTER TABLE timing_log ADD COLUMN local_intent INTEGER DEFAULT 0")


def _migration_023_normalize_mic_names(conn):
    """Collapse the phantom microphones already recorded in voiceprint_samples.

    PyAudio appends the ALSA hardware address to a device name, and the card
    number inside it shifts between boots. So one physical Razer Seiren wrote
    itself into this table three different ways, as hw:0,0, hw:1,0 and hw:3,0,
    across ten samples.

    The column exists to stop samples from two capsules being averaged into one
    centroid, which is the same class of mistake that poisoned the April
    voiceprint. Split three ways it did the opposite: get_voiceprint_samples
    filters on an exact string, so a recompute scoped to "this microphone" would
    quietly have used a third of the samples and reported nothing unusual.

    Stripping the suffix here rather than only at the write site, because the
    rows already written are the ones a recompute would read, and the fix in
    audio.py only helps samples collected from now on."""
    conn.execute(r"""
        UPDATE voiceprint_samples
           SET mic = TRIM(SUBSTR(mic, 1, INSTR(mic, ' (hw:') - 1))
         WHERE mic LIKE '% (hw:%,%)'
    """)


def _migration_024_timers_are_rows(conn):
    """Timers live in the reminders table, told apart by kind.

    A timer used to be a thread sleeping in whichever process set it. One set
    from the app slept inside miles-server, whose alert queue nothing drains, so
    it never went off, and neither process could list or cancel the other's.
    A reminder had the same bug until Sep 6 2026 and the same fix."""
    conn.execute("ALTER TABLE reminders ADD COLUMN kind TEXT NOT NULL DEFAULT 'reminder'")


def _migration_025_bridge_timing(conn):
    """When the spoken bridge started, on turns that called a slow tool.

    Its own column rather than folded into total_perceived_ms, which keeps
    meaning the wait for the answer so it stays comparable with every row since
    August. The first sound he hears on a tool turn is the smaller of the two."""
    conn.execute("ALTER TABLE timing_log ADD COLUMN bridge_ms REAL")


def _migration_026_claude_head_start(conn):
    """How long before the claim the speculative Claude call went out.

    NULL when no speculation was claimed, so one column answers both whether a
    turn was speculated and how much of the call it hid inside the endpoint wait.
    claude_ttft_ms keeps meaning the wait from the claim, which on a claimed
    turn is whatever of the call was still left."""
    conn.execute("ALTER TABLE timing_log ADD COLUMN claude_head_start_ms REAL")


def _migration_027_presence_log(conn):
    """Every change in what the presence radar reports: present, absent, silent.

    Changes only, not the ten frames a second, so a quiet evening is a handful
    of rows. Silent is its own state, never folded into absent: it means the
    sensor stopped talking, and a room nobody can see into is not an empty one.

    The reading at the change is kept so the log can be tuned from later. How
    long a false absent lasts while he sits still, or sleeps, is what decides
    how slow leaving should be, and that is a number to measure, not guess."""
    conn.execute("""
        CREATE TABLE presence_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            state TEXT NOT NULL,
            moving_cm INTEGER,
            moving_energy INTEGER,
            still_cm INTEGER,
            still_energy INTEGER
        )
    """)


def _migration_028_memory_pair_dismissals(conn):
    """Pairs of memories he has said are different facts, so the duplicate list
    stops asking about them.

    Kept in a table, not worked out again, because it cannot be worked out:
    measured Sep 28 2026, "Mother has two brothers" and "Mother's eldest sister
    has two children" score as close as a real duplicate. Only his answer
    separates them, and an answer that is not kept is asked for again forever.

    The lower id first, so a pair has one spelling and the primary key holds."""
    conn.execute("""
        CREATE TABLE memory_pair_dismissals (
            low_id INTEGER NOT NULL,
            high_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (low_id, high_id)
        )
    """)


def _migration_029_presence_energy(conn):
    """The radar's energy in every gate, summarised once a minute.

    presence_log says what the module decided; this says what it saw, which is
    what a threshold is chosen from. On Sep 28 2026 the module held him for
    30% of a night Oura says he spent asleep in bed, and whether that is a
    threshold or a sensor position cannot be told from decisions alone.

    Each column is a JSON list, one number per gate, 0 to 8. The median is
    kept beside min and max because one stray frame sets either extreme, and
    a sleeping chest is a question of what a gate usually reads."""
    conn.execute("""
        CREATE TABLE presence_energy (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            frames INTEGER NOT NULL,
            present_frames INTEGER NOT NULL,
            moving_med TEXT NOT NULL,
            moving_max TEXT NOT NULL,
            still_min TEXT NOT NULL,
            still_med TEXT NOT NULL,
            still_max TEXT NOT NULL
        )
    """)


def _migration_030_hevy_progressions(conn):
    """What hevy_progress.py raised in his routines, and which workouts it has
    already looked at.

    One row per lift raised. A workout that earned nothing still gets one row
    with exercise NULL, so it is marked as seen and never judged twice: judging
    it again after the routine was raised would compare the old session to the
    new weight. workout_start is kept so a session plan can say which raise
    followed which session."""
    conn.execute("""
        CREATE TABLE hevy_progressions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            processed_at TEXT NOT NULL,
            workout_id TEXT NOT NULL,
            workout_start TEXT NOT NULL,
            routine_id TEXT NOT NULL,
            routine_title TEXT NOT NULL,
            exercise TEXT,
            from_lb REAL,
            to_lb REAL
        )
    """)
    conn.execute("CREATE INDEX idx_hevy_progressions_workout ON hevy_progressions (workout_id)")


def _migration_031_checkin_log(conn):
    """What the evening check in said, one row per point.

    The key is what keeps a point from being said twice ("gym_lost:2026-09-21"
    is said once that week, across restarts). A night with nothing to say still
    gets a row with key NULL, so the check in knows it already ran. skipped
    names the sources that failed, so a night Oura was down reads as that and
    not as a good night."""
    conn.execute("""
        CREATE TABLE checkin_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ran_at TEXT NOT NULL,
            night TEXT NOT NULL,
            key TEXT,
            summary TEXT,
            skipped TEXT
        )
    """)
    conn.execute("CREATE INDEX idx_checkin_log_night ON checkin_log (night)")


def _migration_032_hevy_restores(conn):
    """Whether a hevy_progressions row raised a weight or put one back.

    His phone's Hevy app saves its own stale copy of a routine the moment a
    workout is saved, and on Oct 2 2026 that undid every change made from here
    that afternoon. A raise undone that way is restored, and the row says so,
    so Nova can tell him rather than leave him wondering why it moved."""
    conn.execute("ALTER TABLE hevy_progressions ADD COLUMN kind TEXT NOT NULL DEFAULT 'raise'")


def _migration_033_lists_and_tasks(conn):
    """Shopping style lists and a daily task list.

    Only new tables, so nothing that exists is read, changed or moved.

    A checked item is never deleted: checked and checked_at are kept so what he
    bought, and when, can be read back later.

    A daily task is one row forever, never copied each morning. Whether it is
    done today is whether task_completions has a row for it on today's date, so
    "today's tasks" is a query and there is no overnight job that could fail to
    run. A one time task uses the same table: it is done once it has any row.
    The primary key on (task_id, date) means finishing it twice in one day
    stores one row, not two.

    archived_at retires a task without deleting it, so a daily task he stops
    doing keeps every day it was done. NULL means the task is active."""
    conn.execute("""
        CREATE TABLE lists (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE list_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            list_id INTEGER NOT NULL REFERENCES lists(id),
            text TEXT NOT NULL,
            checked INTEGER NOT NULL DEFAULT 0,
            checked_at TEXT,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX idx_list_items_list ON list_items (list_id, checked)")
    # The CHECK refuses any recurrence but daily, so a typo like "Daily" fails
    # at the insert instead of becoming a task that never shows up.
    conn.execute("""
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            recurrence TEXT CHECK (recurrence IS NULL OR recurrence = 'daily'),
            created_at TEXT NOT NULL,
            archived_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE task_completions (
            task_id INTEGER NOT NULL REFERENCES tasks(id),
            date TEXT NOT NULL,
            PRIMARY KEY (task_id, date)
        )
    """)


def _migration_034_tool_notices(conn):
    """Whether a tool call ended in a notice: an expected outcome Nova had to
    say, like "eggs is already on the list", as opposed to a fault. Kept apart
    from is_error so the errors stay worth reading. Every existing row takes
    the default, 0, which is what each of them was."""
    conn.execute("ALTER TABLE tool_call_log ADD COLUMN is_notice INTEGER NOT NULL DEFAULT 0")


def _migration_035_push_devices(conn):
    """The phones that get a push, one row per APNs device token.

    environment is kept per row because a token only works against the APNs
    host it was issued by. A build run from Xcode gets a sandbox token and a
    TestFlight build gets a production one, and a token sent to the wrong host
    is refused as BadDeviceToken. Storing which one the app reported lets both
    builds exist at once, which they do the day TestFlight is installed beside
    the Xcode build.

    A refused token is marked inactive, not deleted: the app registers again on
    every launch, and that flips it back on without a second row appearing."""
    conn.execute("""
        CREATE TABLE push_devices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            token TEXT NOT NULL UNIQUE,
            environment TEXT NOT NULL,
            device_name TEXT,
            active INTEGER NOT NULL DEFAULT 1,
            registered_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            last_failure TEXT
        )
    """)


def _migration_036_health(conn):
    """What the phone's Health app reports, sent by the Nova app when it opens.

    The Pi cannot read HealthKit; the data lives on the phone and only the app
    may ask for it. So these tables hold copies, and synced_at says how old a
    copy is, which Nova has to be able to say because "steps today" is only as
    fresh as the last time he opened the app.

    health_days is one row per calendar day and each sync replaces the row
    whole. The app recomputes the last two weeks every time, so a reading he
    deletes in Health disappears here too instead of lingering.

    health_workouts is keyed by HealthKit's own workout id, so the same run
    arriving in two syncs is one row."""
    conn.execute("""
        CREATE TABLE health_days (
            day TEXT PRIMARY KEY,
            steps INTEGER,
            active_kcal REAL,
            weight_lb REAL,
            synced_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE health_workouts (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            started_at TEXT NOT NULL,
            minutes REAL NOT NULL,
            distance_mi REAL,
            kcal REAL,
            synced_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX idx_health_workouts_started ON health_workouts (started_at)")


def _migration_038_health_hours(conn):
    """His phone's steps hour by hour, for "since I woke up".

    Nov 21 2026: asked "how many steps today" at 12:49 AM, Nova said 27, the
    steps since midnight, when he had been up since the morning before. A day
    total cannot be cut at the moment he woke, so the app also sends the last
    two days in hourly buckets, keyed by the hour's local start."""
    conn.execute("""
        CREATE TABLE health_hours (
            start TEXT PRIMARY KEY,
            steps INTEGER NOT NULL,
            synced_at TEXT NOT NULL
        )
    """)


def _migration_037_phone_presence(conn):
    """Each time his phone crossed the geofence around home, as the app reported it.

    at is when the phone saw the crossing, received_at when it reached the Pi.
    They differ whenever iOS holds the event or the phone has no signal, and
    that gap is part of what has to be learned before anything trusts this:
    how late and how reliably iOS reports a crossing is not yet known."""
    conn.execute("""
        CREATE TABLE phone_presence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            state TEXT NOT NULL,
            at TEXT NOT NULL,
            received_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX idx_phone_presence_at ON phone_presence (at)")


def _migration_039_approvals(conn):
    """Requests Lethanial must tap Approve on in Nova before the Mac acts
    (approvals.py), the log of every step of each, and which iMessage chat
    each student's texts go to, by display name only."""
    conn.execute("""
        CREATE TABLE approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            summary TEXT NOT NULL,
            text TEXT,
            chat_name TEXT,
            payload TEXT NOT NULL DEFAULT '{}',
            dedupe_key TEXT UNIQUE,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            decided_at TEXT,
            claimed_at TEXT,
            finished_at TEXT,
            result TEXT
        )
    """)
    conn.execute("CREATE INDEX idx_approvals_status ON approvals (status)")
    conn.execute("""
        CREATE TABLE approval_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            at TEXT NOT NULL,
            approval_id INTEGER NOT NULL,
            event TEXT NOT NULL,
            kind TEXT NOT NULL,
            chat_name TEXT,
            text TEXT,
            detail TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE imessage_contacts (
            first_name TEXT PRIMARY KEY,
            chat_name TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)


def _migration_040_watchdog(conn):
    """The Mac's check ins and scheduled job reports, the alerts raised when it
    misses one (agent_watchdog.py), and one login-expired push per service per
    day."""
    conn.execute("CREATE TABLE agent_heartbeats (source TEXT PRIMARY KEY, at TEXT NOT NULL)")
    conn.execute("""
        CREATE TABLE agent_jobs (
            job TEXT NOT NULL,
            day TEXT NOT NULL,
            reported_at TEXT NOT NULL,
            ok INTEGER NOT NULL,
            detail TEXT,
            PRIMARY KEY (job, day)
        )
    """)
    conn.execute("""
        CREATE TABLE watchdog_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job TEXT NOT NULL,
            day TEXT NOT NULL,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL,
            pushed_at TEXT,
            decision TEXT,
            decided_at TEXT,
            remind_at TEXT,
            reminded_at TEXT,
            retry_sent_at TEXT,
            resolved_at TEXT,
            UNIQUE (job, day)
        )
    """)
    conn.execute("""
        CREATE TABLE login_alerts (
            service TEXT NOT NULL,
            day TEXT NOT NULL,
            job TEXT,
            at TEXT NOT NULL,
            PRIMARY KEY (service, day)
        )
    """)


def _migration_041_sessions_and_planned_tasks(conn):
    """Sessions: dedicated chats with their own purpose, prompt and tools, apart
    from the main conversation. And dates, statuses and links on tasks, so the
    nightly review can plan tomorrow on the same task list voice already uses.

    type is free text, not a CHECK list, so a new session type (a plain chat
    thread, a quiz) is a registry entry and never a migration. title and
    last_message_at are here for the chat list a plain chat type will need:
    sorted by last message, labelled by an auto title.

    for_day is the 4am day a scheduled session belongs to. UNIQUE (type,
    for_day) is what makes "one nightly review a night" true even if two timer
    runs overlap; SQLite lets any number of NULLs through, so unscheduled
    sessions are unaffected.

    session_messages holds whole turns, as the API's content blocks in JSON:
    tool calls and their results included, never trimmed. That is the opposite
    of conversation_history, which keeps text only and trims Nova's replies on
    purpose, so the two are kept apart and no voice query can read a session.

    tasks: status is the truth for a dated one time task (pending, done,
    skipped, moved). A daily task keeps using task_completions and its status
    stays pending. A one time task finished before this migration has a
    completion row, so it is backfilled to done. A moved task keeps its row and
    date, marked moved, and a copy is made on the new date, so each day's plan
    still counts what was planned for it."""
    conn.execute("""
        CREATE TABLE sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open'
                CHECK (status IN ('open', 'closed', 'missed')),
            title TEXT,
            for_day TEXT,
            model TEXT,
            created_at TEXT NOT NULL,
            opened_at TEXT,
            last_message_at TEXT,
            closed_at TEXT,
            summary TEXT,
            push_sent_at TEXT,
            reminder_sent_at TEXT,
            UNIQUE (type, for_day)
        )
    """)
    conn.execute("CREATE INDEX idx_sessions_status ON sessions (status, type)")
    conn.execute("""
        CREATE TABLE session_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL REFERENCES sessions(id),
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            model TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            cache_read_tokens INTEGER,
            cache_write_tokens INTEGER,
            ms INTEGER,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX idx_session_messages ON session_messages (session_id, id)")

    conn.execute("ALTER TABLE tasks ADD COLUMN notes TEXT")
    conn.execute("ALTER TABLE tasks ADD COLUMN scheduled_for TEXT")
    conn.execute("ALTER TABLE tasks ADD COLUMN status TEXT NOT NULL DEFAULT 'pending' "
                 "CHECK (status IN ('pending', 'done', 'skipped', 'moved'))")
    conn.execute("ALTER TABLE tasks ADD COLUMN must_do INTEGER NOT NULL DEFAULT 0")
    conn.execute("ALTER TABLE tasks ADD COLUMN source TEXT NOT NULL DEFAULT 'manual' "
                 "CHECK (source IN ('manual', 'canvas', 'study_plan', 'meal_prep'))")
    conn.execute("ALTER TABLE tasks ADD COLUMN assignment_id INTEGER")
    conn.execute("ALTER TABLE tasks ADD COLUMN topic_id INTEGER")
    conn.execute("ALTER TABLE tasks ADD COLUMN calendar_event_id TEXT")
    conn.execute("ALTER TABLE tasks ADD COLUMN updated_at TEXT")
    conn.execute("CREATE INDEX idx_tasks_scheduled ON tasks (scheduled_for)")
    conn.execute("""
        UPDATE tasks SET status = 'done'
        WHERE recurrence IS NULL
          AND EXISTS (SELECT 1 FROM task_completions c WHERE c.task_id = tasks.id)
    """)


def _migration_042_session_metrics(conn):
    """What the nightly review's numbers need that the rows did not yet say.

    closed_by tells a review he finished himself ('user') from one the 3am
    timer settled ('timer'), which is the difference between a completed review
    and an abandoned one. A missed session is 'timer' too.

    The summary call at close is a model call like any turn, but it writes no
    message, so its usage had nowhere to go; without these the cost of a review
    would be quietly understated by that call."""
    conn.execute("ALTER TABLE sessions ADD COLUMN closed_by TEXT "
                 "CHECK (closed_by IS NULL OR closed_by IN ('user', 'timer'))")
    conn.execute("ALTER TABLE sessions ADD COLUMN summary_model TEXT")
    conn.execute("ALTER TABLE sessions ADD COLUMN summary_input_tokens INTEGER")
    conn.execute("ALTER TABLE sessions ADD COLUMN summary_output_tokens INTEGER")


def _migration_043_capture(conn):
    """Quick capture from outside the app (a Mac hotkey, the iPhone Action
    Button): the keys that may do it, and a log of every capture.

    A key is stored only as its SHA 256, so a copy of the database cannot be
    used to capture anything. revoked_at retires a key without deleting the
    log rows that name it. capture_log keeps the text, its source and what it
    became, so the classifier planned for later can be judged against what v1
    did with real captures."""
    conn.execute("""
        CREATE TABLE capture_keys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            key_hash TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            last_used_at TEXT,
            revoked_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE capture_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            key_id INTEGER REFERENCES capture_keys(id),
            source TEXT NOT NULL,
            text TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('task', 'list_item', 'duplicate')),
            list_name TEXT,
            ref_id INTEGER,
            message TEXT NOT NULL
        )
    """)


def _migration_044_review_v2(conn):
    """The nightly review proposes a plan instead of asking for one, and keeps a
    backlog and a list of club events he attends.

    tasks.due_date is when a backlog item is due, apart from scheduled_for,
    which is the day he plans to do it. A one time task with no scheduled_for
    is in the backlog. tasks.minutes is how long it takes, for placing it.
    tasks.short_title is the 2 to 4 word name of its calendar block when he
    gave one; otherwise code derives it from the text.

    sessions.plan holds the saved proposal as JSON, so "good" confirms exactly
    what he was shown. session_messages.author tells what the model wrote from
    what code posted (the plan, the week), so a reload can tell them apart and
    the model's own words about times can be held back.

    calendar_attending says which club events or series he attends. Those
    count as busy; the rest of a club calendar is only context."""
    conn.execute("ALTER TABLE tasks ADD COLUMN due_date TEXT")
    conn.execute("ALTER TABLE tasks ADD COLUMN minutes INTEGER")
    conn.execute("ALTER TABLE tasks ADD COLUMN short_title TEXT")
    conn.execute("ALTER TABLE sessions ADD COLUMN plan TEXT")
    conn.execute("ALTER TABLE session_messages ADD COLUMN author TEXT NOT NULL DEFAULT 'model' "
                 "CHECK (author IN ('model', 'code'))")
    conn.execute("""
        CREATE TABLE calendar_attending (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            calendar_id TEXT NOT NULL,
            series_id TEXT NOT NULL,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (calendar_id, series_id)
        )
    """)


def _migration_045_evallo_filter(conn):
    """The ids of his own Evallo sessions, pushed by the Mac, and when the set
    was taken. One row in evallo_verification (id is always 1), replaced with
    the set in one transaction. active is 1 only after a push was accepted since
    miles-server last started; the server clears it at startup, so every process
    that reads the calendar sees the same answer. See
    docs/EVALLO_FILTER_CONTRACT.md, C2."""
    conn.execute("""
        CREATE TABLE evallo_verified_sessions (
            session_id TEXT PRIMARY KEY
        )
    """)
    conn.execute("""
        CREATE TABLE evallo_verification (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            fetched_at TEXT NOT NULL,
            pushed_at TEXT NOT NULL,
            window_start TEXT NOT NULL,
            window_end TEXT NOT NULL,
            count INTEGER NOT NULL,
            active INTEGER NOT NULL DEFAULT 0
        )
    """)


def _migration_046_task_start_date(conn):
    for _, name, kind, required, default, primary_key in conn.execute("PRAGMA table_info(tasks)"):
        if name.casefold() == "start_date":
            if (kind.upper() != "TEXT" or required or primary_key
                    or (default is not None and default.strip().upper() != "NULL")):
                raise sqlite3.OperationalError("Incompatible tasks.start_date column")
            return
    conn.execute("ALTER TABLE tasks ADD COLUMN start_date TEXT")


def _migration_047_chat_request_receipts(conn):
    # created_at and state exist so the row can expire (see expire_chat_requests).
    # 047 had not shipped when expiry was decided, so it was changed in place
    # rather than adding a migration that would only patch an unreleased table.
    conn.execute("""
        CREATE TABLE chat_request_receipts (
            actor TEXT NOT NULL,
            request_id TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            reply TEXT,
            created_at TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'pending'
                CHECK (state IN ('pending', 'done', 'failed')),
            PRIMARY KEY (actor, request_id)
        )
    """)


def _migration_048_task_skips(conn):
    """A daily task has no way to say "not today" except a completion, which
    would read as done. One row here is one skipped day for one task; the task,
    its completions and every other table are untouched."""
    conn.execute("""
        CREATE TABLE task_skips (
            task_id INTEGER NOT NULL REFERENCES tasks(id),
            date TEXT NOT NULL,
            PRIMARY KEY (task_id, date)
        )
    """)


def _migration_049_receipt_expiry_columns(conn):
    """047 was edited in place to add created_at and state, so a database that
    applied the earlier 047 has a receipt table without them. Add them there.
    Rows that predate the columns have no known time, so they are stamped two
    days before the migration: no old reply is replayed, an unfinished one is
    read as expired, and the id stays refused for the rest of its week. A table
    that already has the columns is left alone."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chat_request_receipts)")}
    if "created_at" not in columns:
        conn.execute("ALTER TABLE chat_request_receipts ADD COLUMN created_at TEXT NOT NULL "
                     "DEFAULT ''")
        conn.execute("UPDATE chat_request_receipts SET created_at = ?",
                     ((datetime.now() - timedelta(days=2)).isoformat(),))
    if "state" not in columns:
        conn.execute("ALTER TABLE chat_request_receipts ADD COLUMN state TEXT NOT NULL "
                     "DEFAULT 'pending' CHECK (state IN ('pending', 'done', 'failed'))")
        conn.execute("UPDATE chat_request_receipts SET state = 'done' WHERE reply IS NOT NULL")


def _migration_050_history_channel(conn):
    """Which channel a turn arrived on, voice or text, so a mistake can be traced
    to how it was said. Nullable: rows written before this stay NULL, because
    nothing records how they were said. The same shape as 046, so a column that
    is already there is accepted and one of another kind is refused."""
    for _, name, kind, required, default, primary_key in conn.execute("PRAGMA table_info(conversation_history)"):
        if name.casefold() == "channel":
            if (kind.upper() != "TEXT" or required or primary_key
                    or (default is not None and default.strip().upper() != "NULL")):
                raise sqlite3.OperationalError("Incompatible conversation_history.channel column")
            return
    conn.execute("ALTER TABLE conversation_history ADD COLUMN channel TEXT")


def _migration_051_timing_stage_columns(conn):
    """Two more stages of a turn, the intent call and memory retrieval, so a slow
    turn is broken down from the table and not from a journal. Additive and
    nullable: rows written before stay NULL, and code that does not know the
    columns keeps working because its INSERT names its own. The same shape as
    046 and 050: a column that is already there is accepted and one of another
    kind is refused."""
    existing = {row[1].casefold(): row for row in conn.execute("PRAGMA table_info(timing_log)")}
    for column in ("intent_ms", "retrieval_ms"):
        row = existing.get(column)
        if row is None:
            conn.execute(f"ALTER TABLE timing_log ADD COLUMN {column} REAL")
            continue
        _, _, kind, required, default, primary_key = row
        if (kind.upper() != "REAL" or required or primary_key
                or (default is not None and str(default).strip().upper() != "NULL")):
            raise sqlite3.OperationalError(f"Incompatible timing_log.{column} column")


def _migration_052_task_weekdays_and_changes(conn):
    """Weekly and chosen day repeats, the change log behind undo, and the
    stored answers behind the Idempotency-Key header. Additive: no existing row
    changes, and old code ignores the new column and tables.

    weekdays is a comma list of ISO weekdays (7 is Sunday). Null means every
    day. It only means something with recurrence 'daily', so the existing CHECK
    stays and the table is not rebuilt: a weekly task is recurrence 'daily'
    with weekdays '7'.

    task_changes holds one row per user visible write; records is a JSON list
    of every row it touched with its before and after image (see
    task_changes.py). request_keys holds a successful REST write's status and
    body for 24 hours, so a retry with the same key replays it.

    052 follows 051. SEC5 (its own branch) deploys after this and renumbers
    its auth_sessions migration to 054, above the 053 here."""
    columns = {row[1].casefold(): row for row in conn.execute("PRAGMA table_info(tasks)")}
    existing = columns.get("weekdays")
    if existing is None:
        conn.execute("ALTER TABLE tasks ADD COLUMN weekdays TEXT")
    else:
        _, _, kind, required, default, primary_key = existing
        if (kind.upper() != "TEXT" or required or primary_key
                or (default is not None and str(default).strip().upper() != "NULL")):
            raise sqlite3.OperationalError("Incompatible tasks.weekdays column")
    conn.execute("""
        CREATE TABLE task_changes (
            id INTEGER PRIMARY KEY,
            at TEXT NOT NULL,
            origin TEXT NOT NULL CHECK (origin IN ('voice', 'chat', 'app')),
            kind TEXT NOT NULL,
            summary TEXT NOT NULL,
            undoable INTEGER NOT NULL,
            records TEXT NOT NULL,
            undone_at TEXT,
            status TEXT NOT NULL DEFAULT 'done' CHECK (status IN ('pending', 'done', 'failed'))
        )
    """)
    conn.execute("""
        CREATE TABLE request_keys (
            key TEXT PRIMARY KEY,
            route TEXT NOT NULL,
            body_hash TEXT NOT NULL,
            status INTEGER NOT NULL,
            response TEXT NOT NULL,
            at TEXT NOT NULL
        )
    """)


def _migration_053_tracks(conn):
    """Tracks, books and read history (piece B of the task editing contract,
    docs/work/tasks-editing-reading-contract.md, with the owner amendments of
    Nov 29 2026). Additive: no existing row changes, and old code ignores the
    new tables and the two task columns.

    A track is a stored routine with a computed title (Proverbs, the Bible
    rotation, the main book, a weekly show, a simple slot, the passive book).
    Each track with a task owns one recurring task (track_role 'main'); the
    Bible track also owns its overview task ('overview'). The track row owns
    the title, schedule and current item; tasks.text of a track task is only
    the last title shown, kept for old code.

    books holds the queue, the reading book, the passive book, the read list
    and the on deck candidates, each with an optional category. track_log has
    one row per completed assignment, so a done day shows what was done and
    reopen can be reversed exactly. label_kind says what label held when it
    was written: 'video' for a followed playlist's video id, null for a title,
    so a done day never depends on the track's current settings. seed_runs makes the seed script run once
    and holds the ids its rollback pause archived."""
    for column in ("track_id INTEGER", "track_role TEXT"):
        name = column.split()[0]
        if name not in {row[1].casefold() for row in conn.execute("PRAGMA table_info(tasks)")}:
            conn.execute(f"ALTER TABLE tasks ADD COLUMN {column}")
    conn.execute("""
        CREATE TABLE tracks (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('proverbs', 'bible', 'book', 'series', 'simple', 'passive')),
            title TEXT NOT NULL,
            item_label TEXT,
            season INTEGER,
            item INTEGER,
            weekdays TEXT,
            state TEXT,
            created_at TEXT NOT NULL,
            archived_at TEXT,
            link TEXT,
            link_kind TEXT CHECK (link_kind IS NULL OR link_kind IN ('youtube', 'apple_podcasts')),
            follow TEXT CHECK (follow IS NULL OR follow = 'latest')
        )
    """)
    conn.execute("CREATE UNIQUE INDEX tracks_active_name ON tracks (kind, lower(name)) "
                 "WHERE archived_at IS NULL")
    conn.execute("""
        CREATE TABLE book_categories (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            position INTEGER NOT NULL,
            weight REAL NOT NULL DEFAULT 1 CHECK (weight >= 0.25 AND weight <= 4),
            archived_at TEXT
        )
    """)
    conn.execute("CREATE UNIQUE INDEX book_categories_active_name ON book_categories (lower(name)) "
                 "WHERE archived_at IS NULL")
    conn.execute("""
        CREATE TABLE books (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT,
            role TEXT NOT NULL CHECK (role IN ('main', 'passive')),
            status TEXT NOT NULL CHECK (status IN ('queued', 'reading', 'finished', 'dropped', 'on_deck')),
            position INTEGER,
            current_chapter INTEGER,
            chapter_count INTEGER,
            skimmed INTEGER NOT NULL DEFAULT 0,
            started_on TEXT,
            finished_on TEXT,
            toc_asked INTEGER NOT NULL DEFAULT 0,
            category_id INTEGER,
            app TEXT CHECK (app IS NULL OR app IN ('books', 'kindle', 'libby', 'physical'))
        )
    """)
    # At most one main book is being read at a time.
    conn.execute("CREATE UNIQUE INDEX books_one_main_reading ON books (role) "
                 "WHERE role = 'main' AND status = 'reading'")
    conn.execute("""
        CREATE TABLE book_chapters (
            book_id INTEGER NOT NULL,
            chapter INTEGER NOT NULL,
            start_page INTEGER,
            pages INTEGER,
            PRIMARY KEY (book_id, chapter)
        )
    """)
    conn.execute("""
        CREATE TABLE bible_order (
            cycle INTEGER NOT NULL,
            position INTEGER NOT NULL,
            book TEXT NOT NULL,
            PRIMARY KEY (cycle, position)
        )
    """)
    conn.execute("""
        CREATE TABLE track_log (
            id INTEGER PRIMARY KEY,
            day TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            role TEXT NOT NULL DEFAULT 'main',
            book_id INTEGER,
            label TEXT NOT NULL,
            label_kind TEXT CHECK (label_kind IS NULL OR label_kind = 'video'),
            season INTEGER,
            item INTEGER,
            task_id INTEGER,
            at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE UNIQUE INDEX track_log_once ON track_log (track_id, role, day, item)")
    conn.execute("CREATE INDEX track_log_by_track ON track_log (track_id, day)")
    conn.execute("""
        CREATE TABLE seed_runs (
            name TEXT PRIMARY KEY,
            at TEXT NOT NULL,
            report TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX tasks_by_track ON tasks (track_id) WHERE track_id IS NOT NULL")


def _add_text_column(conn, table, name):
    """ADD COLUMN <name> TEXT unless it is already there as a plain nullable
    TEXT column (a rehearsal or a second start finds it); any other shape is
    refused loudly, like 052's weekdays column."""
    columns = {row[1].casefold(): row for row in conn.execute(f"PRAGMA table_info({table})")}
    existing = columns.get(name)
    if existing is None:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} TEXT")
        return
    _, _, kind, required, default, primary_key = existing
    if (kind.upper() != "TEXT" or required or primary_key
            or (default is not None and str(default).strip().upper() != "NULL")):
        raise sqlite3.OperationalError(f"Incompatible {table}.{name} column")


def _migration_054_pauses_and_schedules(conn):
    """Piece A of docs/work/pause-schedules-coach-contract.md: pauses, flexible
    schedules, the weekly layout and the weekly grace setting. Additive: no
    existing row changes, and old code ignores the new columns and tables.

    schedule is JSON (daily, weekdays, every_n_days, per_week) and wins over
    recurrence and weekdays when set; category and intensity feed the group
    pause and the hard day rule. pauses is computed from its dates, so nothing
    depends on a job having run; pause_notices holds what was already said, so
    undo's after-image check never touches the pause row. week_plan is the
    weekly layout. task_settings holds one stored value per name (the weekly
    grace, default 3 task days).

    The contract's body says 055; this branch deploys before SEC5, so the
    number here is 054 and SEC5 renumbers its own to 057.

    Amendment 1 (daily steps from Oura) is folded in here, since nothing of
    054 is deployed: tracks.kind takes 'metric' (the CHECK made in 053 is
    widened by a rebuild of tracks, in this transaction), metric_readings
    holds the last Oura reading of each metric track per day (also the 15
    minute cache and what the weekly average reads), and metric_notices holds
    the one evening nudge a day."""
    _widen_track_kinds(conn)
    for table in ("tasks", "tracks"):
        for name in ("schedule", "category", "intensity"):
            _add_text_column(conn, table, name)
    conn.execute("""
        CREATE TABLE pauses (
            -- AUTOINCREMENT: undo deletes a pause row, and a plain rowid would
            -- hand its id to the next pause, so a restore card or a notice kept
            -- for the old one would follow it (review, Nov 30 2026).
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_kind TEXT NOT NULL CHECK (target_kind IN ('task', 'track', 'group')),
            target_id INTEGER,
            group_name TEXT,
            start_day TEXT NOT NULL,
            resume_day TEXT,
            check_in_day TEXT,
            check_in_question TEXT,
            reason_private TEXT,
            created_at TEXT NOT NULL,
            resumed_at TEXT,
            resumed_by TEXT CHECK (resumed_by IS NULL OR resumed_by IN ('him', 'auto', 'approval'))
        )
    """)
    conn.execute("CREATE UNIQUE INDEX pauses_one_open ON pauses "
                 "(target_kind, COALESCE(target_id, -1), COALESCE(group_name, '')) WHERE resumed_at IS NULL")
    conn.execute("""
        CREATE TABLE pause_notices (
            pause_id INTEGER NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('headsup_reply', 'headsup_push', 'check_in')),
            delivered_at TEXT NOT NULL,
            PRIMARY KEY (pause_id, kind)
        )
    """)
    conn.execute("""
        CREATE TABLE week_plan (
            id INTEGER PRIMARY KEY,
            weekday INTEGER NOT NULL CHECK (weekday BETWEEN 1 AND 7),
            position INTEGER NOT NULL,
            item_kind TEXT NOT NULL CHECK (item_kind IN ('hevy_routine', 'task', 'track')),
            item_id INTEGER,
            routine_id TEXT,
            routine_title TEXT,
            body TEXT CHECK (body IS NULL OR body IN ('upper', 'lower', 'full')),
            after_position INTEGER,
            alt_group TEXT
        )
    """)
    conn.execute("CREATE INDEX week_plan_by_day ON week_plan (weekday, position)")
    # Amendment 2 (review, Nov 30 2026): the task day a weekly item done late
    # was completed on, kept beside the missed due day in `date`. NULL means
    # done on its own day. Counts read the day it was done; the track, the
    # streaks and the week read `date`, as if done on time.
    _add_text_column(conn, "task_completions", "completed_on")
    conn.execute("CREATE TABLE task_settings (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO task_settings (name, value) VALUES ('weekly_grace_days', '3')")
    conn.execute("""
        CREATE TABLE metric_readings (
            track_id INTEGER NOT NULL,
            day TEXT NOT NULL,
            value INTEGER,
            as_of TEXT,
            fetched_at TEXT,
            attempted_at TEXT NOT NULL,
            PRIMARY KEY (track_id, day)
        )
    """)
    conn.execute("""
        CREATE TABLE metric_notices (
            day TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('steps_nudge')),
            delivered_at TEXT NOT NULL,
            PRIMARY KEY (day, kind)
        )
    """)


def _widen_track_kinds(conn):
    """Let tracks.kind be 'metric'. SQLite cannot change a CHECK, so tracks is
    rebuilt inside the migration's one transaction: the same columns in the
    same order, every row copied with its id, its indexes made again. Nothing
    to do when the CHECK already allows it (a rehearsal or a second start)."""
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'tracks'").fetchone()[0]
    if "'metric'" in sql:
        return
    new_sql = sql.replace("'simple', 'passive')", "'simple', 'passive', 'metric')", 1)
    if new_sql == sql:
        raise sqlite3.OperationalError("tracks.kind CHECK not recognised")
    indexes = [row[0] for row in conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'tracks' AND sql IS NOT NULL")]
    count = conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
    conn.execute(re.sub(r"(?i)^\s*CREATE\s+TABLE\s+\"?tracks\"?", "CREATE TABLE tracks_rebuilt", new_sql))
    conn.execute("INSERT INTO tracks_rebuilt SELECT * FROM tracks")
    if conn.execute("SELECT COUNT(*) FROM tracks_rebuilt").fetchone()[0] != count:
        raise sqlite3.OperationalError("tracks rebuild lost rows")
    conn.execute("DROP TABLE tracks")
    conn.execute("ALTER TABLE tracks_rebuilt RENAME TO tracks")
    for index in indexes:
        conn.execute(index)


def _add_column_once(conn, table, name, declaration, kind):
    """ADD COLUMN unless a column of that name and type is already there (a
    rehearsal or a second start finds it). A column of another type is
    refused loudly, as _add_text_column does."""
    columns = {row[1].casefold(): row for row in conn.execute(f"PRAGMA table_info({table})")}
    existing = columns.get(name)
    if existing is None:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")
        return
    if existing[2].upper() != kind:
        raise sqlite3.OperationalError(f"Incompatible {table}.{name} column")


def _migration_055_placements(conn):
    """Piece B of docs/work/pause-schedules-coach-contract.md: optional
    calendar placement. Additive: old code ignores the new columns and tables.

    placed is set only once the duration is known. window_start and
    window_end are "HH:MM". placements holds one row per block MILES put on
    the MILES calendar for an item on a day; at most one is active per item
    and day. outcome records what the last Google write did (created, moved,
    not_moved, not_removed, pending or unknown), so an unknown one is read
    back and retried by the next run. placement_misses holds the days a run
    found no slot for an item, which the Task's placement_note reads.

    The contract's body says 056; this branch deploys before SEC5, so the
    number here is 055."""
    for table in ("tasks", "tracks"):
        _add_column_once(conn, table, "placed", "INTEGER NOT NULL DEFAULT 0", "INTEGER")
        _add_text_column(conn, table, "window_start")
        _add_text_column(conn, table, "window_end")
        _add_column_once(conn, table, "duration_min", "INTEGER", "INTEGER")
    conn.execute("""
        CREATE TABLE placements (
            id INTEGER PRIMARY KEY,
            item_kind TEXT NOT NULL CHECK (item_kind IN ('task', 'track')),
            item_id INTEGER NOT NULL,
            day TEXT NOT NULL,
            event_id TEXT,
            starts_at TEXT NOT NULL,
            ends_at TEXT NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('active', 'removed')),
            outcome TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE UNIQUE INDEX placements_one_active ON placements (item_kind, item_id, day) "
                 "WHERE state = 'active'")
    conn.execute("CREATE INDEX placements_by_day ON placements (day, state)")
    conn.execute("""
        CREATE TABLE placement_misses (
            item_kind TEXT NOT NULL,
            item_id INTEGER NOT NULL,
            day TEXT NOT NULL,
            PRIMARY KEY (item_kind, item_id, day)
        )
    """)


def _without_kind_check(sql):
    """The approvals CREATE statement with any CHECK on the kind column taken
    out, or None when there is none. Only the kind column's own definition is
    touched; every other column, default and UNIQUE stays as written."""
    body_start = sql.index("(") + 1
    depth, start, parts = 0, body_start, []
    for i in range(body_start, len(sql)):
        ch = sql[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                parts.append((start, i))
                break
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append((start, i))
            start = i + 1
    constraint = re.compile(r"\s*(?:CONSTRAINT\s+\S+\s+)?(?:CHECK|UNIQUE|PRIMARY|FOREIGN)\b", re.I)
    columns = [re.match(r"\s*\"?(\w+)", sql[b:e]).group(1).casefold() for b, e in parts
               if not constraint.match(sql[b:e]) and re.match(r"\s*\"?\w", sql[b:e])]
    changed, kept = False, []
    for begin, end in parts:
        part = sql[begin:end]
        if constraint.match(part) and re.match(r"\s*(?:CONSTRAINT\s+\S+\s+)?CHECK\b", part, re.I) \
                and re.search(r"\bkind\b", part, re.I):
            # A table level CHECK on kind (review, Nov 30 2026). Dropped whole,
            # and only when it names no other column, so nothing else loosens.
            bare = re.sub(r"'(?:[^']|'')*'", "''", part)       # a kind named in quotes is not a column
            others = {name for name in columns if name != "kind" and re.search(rf"\b{name}\b", bare, re.I)}
            if others:
                raise sqlite3.OperationalError("approvals has a CHECK on kind together with other columns")
            changed = True
            continue
        if re.match(r"\s*\"?kind\"?\s", part, re.I):
            found = re.search(r"\bCHECK\s*\(", part, re.I)
            if found:
                depth, i = 0, found.end() - 1
                while i < len(part):
                    if part[i] == "(":
                        depth += 1
                    elif part[i] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    i += 1
                part = part[:found.start()] + part[i + 1:]
                changed = True
        kept.append(part)
    if not changed:
        return None
    return sql[:body_start] + ",".join(kept) + sql[parts[-1][1]:]


def _rebuild_approvals_without_kind_check(conn):
    """When approvals has a CHECK on kind, rebuild it inside the migration's
    one transaction: the same columns in the same order, every row copied with
    its id, its indexes made again, and the AUTOINCREMENT counter kept, so no
    id is ever handed out twice. Returns True when it rebuilt."""
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'approvals'").fetchone()[0]
    new_sql = _without_kind_check(sql)
    if new_sql is None:
        return False
    indexes = [row[0] for row in conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'approvals' AND sql IS NOT NULL")]
    seq = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'approvals'").fetchone()
    count = conn.execute("SELECT COUNT(*) FROM approvals").fetchone()[0]
    conn.execute(re.sub(r"(?i)^\s*CREATE\s+TABLE\s+\"?approvals\"?", "CREATE TABLE approvals_rebuilt", new_sql))
    conn.execute("INSERT INTO approvals_rebuilt SELECT * FROM approvals")
    if conn.execute("SELECT COUNT(*) FROM approvals_rebuilt").fetchone()[0] != count:
        raise sqlite3.OperationalError("approvals rebuild lost rows")
    conn.execute("DROP TABLE approvals")
    conn.execute("ALTER TABLE approvals_rebuilt RENAME TO approvals")
    for index in indexes:
        conn.execute(index)
    if seq is not None:
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'approvals'")
        conn.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('approvals', ?)", (seq[0],))
    return True


def _migration_056_hevy_coach(conn):
    """Piece C of docs/work/pause-schedules-coach-contract.md: Hevy edit
    approvals, the progression coach and the resume of Skill A.

    approvals gains detail (the full before and after a card shows, up to
    60,000 characters). payload and expires_at already exist since 039. If
    approvals ever carries a CHECK on kind, the table is rebuilt first, in this
    same transaction, keeping every row and id (it has none in 039).

    lift_overrides holds a lift's equipment and whether it is coached at one
    rep in reserve (the seed fills it). hevy_saved_sets is the saved record of
    what to put back into each routine when Skill A resumes, one row per
    routine. hevy_coach_sessions holds what the coach read from each logged
    lift (for stall counting), and hevy_coach_events the coach's own clock
    (when coaching started, when a deload began).

    The contract's body says 057; this branch deploys before SEC5, so the
    number here is 056."""
    _rebuild_approvals_without_kind_check(conn)
    _add_text_column(conn, "approvals", "detail")
    conn.execute("""
        CREATE TABLE lift_overrides (
            template_id TEXT PRIMARY KEY,
            equipment TEXT CHECK (equipment IS NULL OR equipment IN
                                  ('barbell', 'dumbbell', 'machine', 'cable', 'bodyweight')),
            one_rir INTEGER NOT NULL DEFAULT 0 CHECK (one_rir IN (0, 1))
        )
    """)
    conn.execute("""
        CREATE TABLE hevy_saved_sets (
            id INTEGER PRIMARY KEY,
            task_id INTEGER NOT NULL,
            routine_id TEXT NOT NULL,
            routine_title TEXT,
            restore TEXT NOT NULL DEFAULT '[]',
            remove TEXT NOT NULL DEFAULT '[]',
            aliases TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            UNIQUE (task_id, routine_id)
        )
    """)
    conn.execute("""
        CREATE TABLE hevy_coach_sessions (
            id INTEGER PRIMARY KEY,
            workout_id TEXT NOT NULL,
            workout_start TEXT NOT NULL,
            routine_id TEXT,
            template_id TEXT NOT NULL,
            weight_kg REAL,
            total_reps INTEGER NOT NULL DEFAULT 0,
            top INTEGER NOT NULL DEFAULT 0,
            outcome TEXT NOT NULL CHECK (outcome IN ('counted', 'skipped_1rir', 'deload_week')),
            UNIQUE (workout_id, template_id)
        )
    """)
    conn.execute("CREATE INDEX hevy_coach_sessions_by_lift ON hevy_coach_sessions (template_id, workout_start)")
    conn.execute("""
        CREATE TABLE hevy_coach_events (
            id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL CHECK (kind IN ('started', 'deload_started')),
            at TEXT NOT NULL,
            approval_id INTEGER
        )
    """)


# The reply text of a finished request is kept a day, so a lost response can be
# replayed, then erased. The row stays a week as proof the id was used, then goes.
RECEIPT_REPLY_HOURS = 24
RECEIPT_ROW_DAYS = 7


def reserve_chat_request(actor, request_id, fingerprint, now=None):
    """Reserve before processing. A reservation without a reply is never retried.

    Returns None for a new reservation, else (fingerprint, reply, state). The
    age limits are applied here as well as in expire_chat_requests, so a retry
    between two cleanups sees the same thing it would see after one: a row past
    seven days is gone and its id is free, a reply past a day is not replayed,
    and an unfinished row past a day has failed."""
    now = now or datetime.now()
    stamp = now.isoformat()
    day_ago = (now - timedelta(hours=RECEIPT_REPLY_HOURS)).isoformat()
    week_ago = (now - timedelta(days=RECEIPT_ROW_DAYS)).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute("DELETE FROM chat_request_receipts WHERE actor = ? AND request_id = ? "
                     "AND created_at < ?", (actor, request_id, week_ago))
        cursor = conn.execute("""
            INSERT INTO chat_request_receipts (actor, request_id, fingerprint, created_at)
            VALUES (?, ?, ?, ?) ON CONFLICT (actor, request_id) DO NOTHING
        """, (actor, request_id, fingerprint, stamp))
        if cursor.rowcount:
            return None
        row = conn.execute("""
            SELECT fingerprint, reply, state, created_at FROM chat_request_receipts
            WHERE actor = ? AND request_id = ?
        """, (actor, request_id)).fetchone()
    previous, reply, state, created = row
    if created < day_ago:
        reply = None
        if state == "pending":
            state = "failed"
    return previous, reply, state


def finish_chat_request(actor, request_id, reply):
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute("""
            UPDATE chat_request_receipts SET reply = ?, state = 'done'
            WHERE actor = ? AND request_id = ? AND state = 'pending'
        """, (reply, actor, request_id))


def expire_chat_requests(now=None):
    """Erase old reply text, fail old unfinished rows, delete old rows.

    Strictly older than the limit, so a row exactly at 24 hours or 7 days still
    stands. Returns (erased, failed, deleted). Rows are stamped with local time
    like the rest of the file, so the cutoffs are local time too."""
    now = now or datetime.now()
    day_ago = (now - timedelta(hours=RECEIPT_REPLY_HOURS)).isoformat()
    week_ago = (now - timedelta(days=RECEIPT_ROW_DAYS)).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        deleted = conn.execute(
            "DELETE FROM chat_request_receipts WHERE created_at < ?", (week_ago,)).rowcount
        failed = conn.execute(
            "UPDATE chat_request_receipts SET state = 'failed' "
            "WHERE state = 'pending' AND created_at < ?", (day_ago,)).rowcount
        erased = conn.execute(
            "UPDATE chat_request_receipts SET reply = NULL "
            "WHERE reply IS NOT NULL AND created_at < ?", (day_ago,)).rowcount
    return erased, failed, deleted


# ── Idempotency keys (052) ──
# A successful REST write's answer, kept a day under the client's key, so a
# retry of the same request replays it instead of acting twice.
REQUEST_KEY_HOURS = 24


def stored_request(key, now=None):
    """(route, body hash, status, response text) for a key younger than a day, or None."""
    now = now or task_clock()
    cutoff = (now - timedelta(hours=REQUEST_KEY_HOURS)).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return conn.execute("SELECT route, body_hash, status, response FROM request_keys "
                            "WHERE key = ? AND at >= ?", (key, cutoff)).fetchone()


def store_request(key, route, body_hash, status, response, now=None):
    """Keep a successful answer. A key past its day is replaced; a live one is
    kept as it is (two racing requests store the first answer)."""
    now = now or task_clock()
    cutoff = (now - timedelta(hours=REQUEST_KEY_HOURS)).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute("DELETE FROM request_keys WHERE key = ? AND at < ?", (key, cutoff))
        conn.execute("INSERT OR IGNORE INTO request_keys (key, route, body_hash, status, response, at) "
                     "VALUES (?, ?, ?, ?, ?, ?)", (key, route, body_hash, status, response, now.isoformat()))


def expire_request_keys(now=None):
    """Delete keys older than a day. Returns how many went."""
    now = now or task_clock()
    cutoff = (now - timedelta(hours=REQUEST_KEY_HOURS)).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        return conn.execute("DELETE FROM request_keys WHERE at < ?", (cutoff,)).rowcount


def skip_task_day(task_id, day):
    """Record that a daily task is skipped on `day`. True when newly skipped."""
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        return conn.execute(
            "INSERT OR IGNORE INTO task_skips (task_id, date) VALUES (?, ?)",
            (task_id, day)).rowcount > 0


def skip_task_if_due(task_id, day, log=None):
    """Skip a daily task for `day` if it is due then, in one writer transaction.

    Returns "ok", "inactive", "not_daily", "not_started", "not_today" (its
    weekdays leave that day out), "done" (completed that day) or "already"
    (skipped before). Only "ok" writes, and its change row commits with it."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            task = _task_row(conn, task_id)
            if task is None or task["archived_at"] is not None:
                return "inactive"
            if task["recurrence"] is None:
                return "not_daily"
            if pauses.paused_on(conn, dict(task), day) is not None:
                return "paused"
            if task["start_date"] and task["start_date"] > day:
                return "not_started"
            found = schedules.presence(conn, dict(task), day, day)
            if not found.shown:
                if (scheduled_on(task, day) and conn.execute(
                        "SELECT 1 FROM task_skips WHERE task_id = ? AND date = ?", (task_id, day)).fetchone()):
                    return "already"
                return "not_today"
            # A weekly item carried from a missed day is skipped for that day
            # (it gets no grace then), so it leaves today's list and stays gone.
            day = found.due_day
            if conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                            (task_id, day)).fetchone():
                return "done"
            change = task_changes.Change(conn, "task_skip", f"skipping {task['text']} today")
            change.track("task_skips", {"task_id": task_id, "date": day})
            cursor = conn.execute(
                "INSERT OR IGNORE INTO task_skips (task_id, date) VALUES (?, ?)", (task_id, day))
            if not cursor.rowcount:
                return "already"
            change_id = change.commit(task_clock())
            if log is not None:
                log["change_id"] = change_id
            return "ok"


def task_skipped_on(task_id, day):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return conn.execute("SELECT 1 FROM task_skips WHERE task_id = ? AND date = ?",
                            (task_id, day)).fetchone() is not None


MIGRATIONS = [
    (1, _migration_001_memories_v2),
    (2, _migration_002_verification_log_v2),
    (3, _migration_003_verification_outcome),
    (4, _migration_004_acoustic_measures),
    (5, _migration_005_timing_log),
    (6, _migration_006_timing_model),
    (7, _migration_007_response_length_and_cache),
    (8, _migration_008_max_pause),
    (9, _migration_009_recording_path),
    (10, _migration_010_tool_use),
    (11, _migration_011_alert_log),
    (12, _migration_012_pronunciations),
    (13, _migration_013_supersede_and_expiry),
    (14, _migration_014_memory_tiers_and_search),
    (15, _migration_015_retrieval_log),
    (16, _migration_016_memory_embeddings),
    (17, _migration_017_retrieval_method),
    (18, _migration_018_wake_log),
    (19, _migration_019_people_and_tiers),
    (20, _migration_020_tier_override),
    (21, _migration_021_voiceprint_samples),
    (22, _migration_022_local_intent_timing),
    (23, _migration_023_normalize_mic_names),
    (24, _migration_024_timers_are_rows),
    (25, _migration_025_bridge_timing),
    (26, _migration_026_claude_head_start),
    (27, _migration_027_presence_log),
    (28, _migration_028_memory_pair_dismissals),
    (29, _migration_029_presence_energy),
    (30, _migration_030_hevy_progressions),
    (31, _migration_031_checkin_log),
    (32, _migration_032_hevy_restores),
    (33, _migration_033_lists_and_tasks),
    (34, _migration_034_tool_notices),
    (35, _migration_035_push_devices),
    (36, _migration_036_health),
    (37, _migration_037_phone_presence),
    (38, _migration_038_health_hours),
    (39, _migration_039_approvals),
    (40, _migration_040_watchdog),
    (41, _migration_041_sessions_and_planned_tasks),
    (42, _migration_042_session_metrics),
    (43, _migration_043_capture),
    (44, _migration_044_review_v2),
    (45, _migration_045_evallo_filter),
    (46, _migration_046_task_start_date),
    (47, _migration_047_chat_request_receipts),
    (48, _migration_048_task_skips),
    (49, _migration_049_receipt_expiry_columns),
    (50, _migration_050_history_channel),
    (51, _migration_051_timing_stage_columns),
    # SEC5 (infra/sec5-tokens) deploys after these and takes 57.
    (52, _migration_052_task_weekdays_and_changes),
    (53, _migration_053_tracks),
    (54, _migration_054_pauses_and_schedules),
    (55, _migration_055_placements),
    (56, _migration_056_hevy_coach),
]

# Migrations from this one on run inside one transaction with their version update.
ATOMIC_FROM = 45

# Tool results are capped rather than kept whole. Weather from three weeks ago
# has no value, and once Calendar lands these rows carry real event contents.
TOOL_RESULT_MAX_CHARS = 500


def _run_migrations(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
    row = conn.execute("SELECT version FROM schema_version").fetchone()
    if row is None:
        conn.execute("INSERT INTO schema_version (version) VALUES (0)")
        current = 0
    else:
        current = row[0]

    for version, migration_fn in MIGRATIONS:
        if version > current:
            if version >= ATOMIC_FROM:
                # DDL and the version update commit together or not at all, so a
                # failure between two CREATE TABLEs cannot leave half a migration
                # behind with the version unchanged.
                #
                # The version is read only after taking the writer lock, so a
                # second starter (the server, voice and the review timer all call
                # init_db) that waited for the first sees the new version and
                # skips instead of running the migration again.
                conn.commit()
                conn.execute("BEGIN IMMEDIATE")
                try:
                    now_at = conn.execute("SELECT version FROM schema_version").fetchone()[0]
                    if version > now_at:
                        migration_fn(conn)
                        conn.execute("UPDATE schema_version SET version = ?", (version,))
                        applied = True
                    else:
                        applied = False
                    conn.commit()
                except BaseException:
                    conn.rollback()
                    raise
                if applied:
                    print(f"Applied migration {version}: {migration_fn.__name__}", flush=True)
                current = max(current, version)
                continue
            migration_fn(conn)
            conn.execute("UPDATE schema_version SET version = ?", (version,))
            conn.commit()
            print(f"Applied migration {version}: {migration_fn.__name__}", flush=True)
            current = version


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS conversation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            source_device TEXT NOT NULL DEFAULT 'pi'
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            due_at TEXT,
            completed INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()

    _run_migrations(conn)

    conn.close()


# ── Memories ──

def save_memory(content, source="explicit", status="active", category=None,
                 confidence="high", volatile=False, references_date=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    existing = c.execute(
        "SELECT id FROM memories WHERE content = ? AND status = 'active'",
        (content,)
    ).fetchone()
    if existing:
        print(f"Duplicate memory skipped (matches active id {existing[0]}): {content}", flush=True)
        conn.close()
        return False

    c.execute(
        """INSERT INTO memories
           (content, category, source, created_at, references_date, volatile, confidence, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (content, category, source, datetime.now().isoformat(), references_date,
         int(volatile), confidence, status)
    )
    # The id rather than True, so the app can show the row it just added. Still
    # truthy, which is all the other callers check.
    new_id = c.lastrowid
    conn.commit()
    conn.close()
    print(f"Memory saved ({source}, {status}): {content}", flush=True)
    return new_id


def get_shareable_memories():
    """Active memories explicitly cleared for people below hokage.

    Opt in rather than opt out. Marking 252 rows as private by hand would be
    right 95 percent of the time and the other 5 percent would be his financial
    aid figure, so absence of a mark means private and jonin sees nothing until
    he says otherwise."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, content, category FROM memories "
        "WHERE status = 'active' AND shareable = 1 ORDER BY category, id"
    ).fetchall()
    conn.close()
    return rows


def get_seed_memories(tier=1):
    """Resident seed memories, grouped for prompt assembly by category then id.

    tier 1 only by default. Tier 2 exists but is reached through
    search_memories rather than by sitting in every prompt. Pass tier=None for
    the whole corpus, which is what the seeder and the CLI want."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if tier is None:
        rows = c.execute(
            "SELECT id, content, category FROM memories "
            "WHERE source = 'seed' AND status = 'active' "
            "ORDER BY category, id"
        ).fetchall()
    else:
        rows = c.execute(
            "SELECT id, content, category FROM memories "
            "WHERE source = 'seed' AND status = 'active' AND tier = ? "
            "ORDER BY category, id", (tier,)
        ).fetchall()
    conn.close()
    return rows


# FTS5 treats a bare multi word MATCH as an implicit AND, so "sister anime"
# asks for one memory containing both words and finds nothing, even though a
# memory about each exists. Queries here are spoken questions rather than
# search syntax, so terms are ORed and ranking decides what matters. Anything
# that would be read as an operator is dropped, since a stray quote or NEAR in
# a transcript is a syntax error rather than a search.
# The stopword list has to be thorough rather than approximate. A first pass
# missed "did", and the query "what did I build with the accelerometer" then
# ranked a memory about VS Code first, because that memory happened to contain
# both "did" and "build" while the MotionSense memory only carried the one rare
# word. bm25 was right; the query was junk. With 209 short documents the IDF
# spread is too compressed for a rare term to outweigh two function word hits,
# so anything that carries no meaning has to be dropped before it reaches MATCH.
_FTS_SAFE = re.compile(r"[A-Za-z0-9']+")
_FTS_STOPWORDS = frozenset("""
a about after all also am an and any are as at back be because been before
being between both but by can come could did do does doing done down during
each even every few first for from get give go had has have having he her here
hers him his how i if in into is it its just know like make many me might more
most much must my never no nor not now of off on once one only or other our
out over own said same see she should so some such take tell than that the
their them then there these they thing think this those through to too under
until up us use used very was way we well were what when where which while who
whom why will with would you your yours
date day time today tomorrow tonight morning evening week month year
""".split())


# ── People and tiers ──
# Ranks in ascending authority. Recognition and authorization are separate:
# being enrolled means Nova knows who is speaking, not that they may ask
# anything. An unrecognised voice is treated as genin, so the unknown case
# needs no special path.
TIERS = ("genin", "chunin", "jonin", "hokage")


def keep_voiceprint_sample(embedding, similarity, duration_seconds,
                           model, mic=None, person_id=None):
    """Store one confidently verified embedding, oldest dropped past the cap.

    A rolling window rather than an ever growing set, so the profile tracks how
    he actually sounds now rather than averaging over a year of rooms. Never
    raises: losing a sample costs nothing, taking down a turn costs the turn."""
    from config import VOICEPRINT_SAMPLE_CAP
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO voiceprint_samples (person_id, embedding, similarity, "
            "duration_seconds, model, mic, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (person_id, embedding.astype("float32").tobytes(), float(similarity),
             float(duration_seconds), model, mic, datetime.now().isoformat()))
        conn.execute(
            "DELETE FROM voiceprint_samples WHERE id NOT IN "
            "(SELECT id FROM voiceprint_samples ORDER BY id DESC LIMIT ?)",
            (VOICEPRINT_SAMPLE_CAP,))
        conn.commit()
        conn.close()
    except Exception:
        pass


def get_voiceprint_samples(mic=None):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    sql = "SELECT * FROM voiceprint_samples"
    params = ()
    if mic:
        sql += " WHERE mic = ?"
        params = (mic,)
    rows = conn.execute(sql + " ORDER BY id", params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def find_person(name):
    """Resolve a spoken name to one person, or None when it is not unambiguous.

    Matches preferred name first, then full name, then a leading word of the
    full name, all case insensitively. Returns None on no match and on more
    than one, because acting on the wrong person is worse than asking again."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    needle = (name or "").strip().lower()
    rows = [dict(r) for r in conn.execute("SELECT * FROM people")]
    conn.close()
    if not needle:
        return None
    for field in ("preferred_name", "full_name"):
        exact = [r for r in rows if (r[field] or "").lower() == needle]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            return None
    starts = [r for r in rows if r["full_name"].lower().split()[0] == needle]
    return starts[0] if len(starts) == 1 else None


def lower_person_tier(person_id, tier):
    """Demote someone else, for real. Returns the new tier, or None if refused.

    Demotion only, same asymmetry as everywhere else: removing capability is
    safe over a channel that can be replayed, granting it is not."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT tier FROM people WHERE id = ?", (person_id,)).fetchone()
    if row is None or tier not in TIERS or TIERS.index(tier) >= TIERS.index(row[0]):
        conn.close()
        return None
    conn.execute("UPDATE people SET tier = ? WHERE id = ?", (tier, person_id))
    conn.commit()
    conn.close()
    return tier


def effective_tier(full_name="Lethanial LeeAndon Leveille"):
    """The tier actually in force: an override if one is set, otherwise the real
    one. Everything that gates on tier reads this rather than the column."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT tier, tier_override FROM people WHERE full_name = ?",
        (full_name,)).fetchone()
    conn.close()
    if row is None:
        return "genin"          # unknown speaker, lowest by default
    return row[1] or row[0]


def set_tier_override(tier, full_name="Lethanial LeeAndon Leveille"):
    """Demote only. Returns the tier now in force.

    A request to raise is refused rather than silently ignored, because a
    security control that quietly does nothing is worse than one that says no."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT tier FROM people WHERE full_name = ?",
                       (full_name,)).fetchone()
    if row is None:
        conn.close()
        return None
    real = row[0]
    if tier is not None and TIERS.index(tier) >= TIERS.index(real):
        conn.close()
        return None             # not a demotion, refuse
    conn.execute("UPDATE people SET tier_override = ? WHERE full_name = ?",
                 (tier, full_name))
    conn.commit()
    conn.close()
    return tier or real


def add_person(full_name, relationship=None, preferred_name=None,
               birthday=None, pronunciation=None, tier="genin", notes=None):
    """Create a person. Returns the id, or None if the name already exists.

    Enrollment attaches to a person rather than creating one, so this is the
    only way a person comes into being. If enrollment created them, the first
    time his mother enrolled as "mom" there would be two identities for one
    human and nothing to notice it."""
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.execute(
            "INSERT INTO people (full_name, preferred_name, relationship, "
            "birthday, pronunciation, tier, notes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (full_name, preferred_name, relationship, birthday, pronunciation,
             tier, notes, datetime.now().isoformat()))
        conn.commit()
        return cur.lastrowid
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def get_people(tier=None):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    sql = "SELECT * FROM people"
    params = ()
    if tier:
        sql += " WHERE tier = ?"
        params = (tier,)
    rows = conn.execute(sql + " ORDER BY full_name", params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def set_tier(person_id, tier):
    """Change someone's clearance.

    Deliberately not reachable from voice. Voice is replayable from a recording
    and the measured similarity spread between speakers is narrow, so it is not
    a factor that should grant access to anything. A spoken request can propose
    a tier change; confirming it happens here."""
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE people SET tier = ? WHERE id = ?", (tier, person_id))
    conn.commit()
    conn.close()


def upcoming_birthdays(within_days=14):
    """Birthdays due within the window, ignoring year.

    Comparing month and day rather than dates because a birthday recurs and a
    stored date does not. Handles the year boundary by checking both this year
    and next."""
    from datetime import date, timedelta
    today = date.today()
    horizon = today + timedelta(days=within_days)
    due = []
    for person in get_people():
        if not person["birthday"]:
            continue
        try:
            _, month, day = (int(x) for x in person["birthday"].split("-"))
        except (ValueError, AttributeError):
            continue
        for year in (today.year, today.year + 1):
            try:
                occurrence = date(year, month, day)
            except ValueError:      # February 29th in a non leap year
                continue
            if today <= occurrence <= horizon:
                due.append({**person, "due": occurrence.isoformat(),
                            "days_away": (occurrence - today).days})
                break
    return sorted(due, key=lambda p: p["days_away"])


def log_wake_near_miss(score, threshold):
    """Record a wake score that did not fire. Never raises: the wake loop runs
    twelve times a second and must not be taken down by a logging failure."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO wake_log (created_at, score, threshold) VALUES (?, ?, ?)",
            (datetime.now().isoformat(), float(score), float(threshold)))
        conn.commit()
        conn.close()
    except Exception:
        pass


def log_presence(state, report=None):
    """Record a presence change. Never raises: it runs on the radar's thread
    inside the voice process, and a logging failure must not reach either."""
    try:
        fields = (report.moving_cm, report.moving_energy,
                  report.still_cm, report.still_energy) if report else (None,) * 4
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO presence_log (created_at, state, moving_cm, moving_energy,"
            " still_cm, still_energy) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(), state, *fields))
        conn.commit()
        conn.close()
    except Exception:
        pass


def log_presence_energy(summary):
    """Record one window of per gate energy. Never raises, like log_presence."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO presence_energy (created_at, frames, present_frames, moving_med,"
            " moving_max, still_min, still_med, still_max) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(), summary["frames"], summary["present_frames"],
             *(json.dumps(summary[key]) for key in
               ("moving_med", "moving_max", "still_min", "still_med", "still_max"))))
        conn.commit()
        conn.close()
    except Exception:
        pass


def _log_retrieval(query, terms, rows, scores, ranks=None):
    """Record one retrieval. Never raises: a logging failure must not cost a turn."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO retrieval_log (created_at, query, terms, returned_ids, "
            "scores, hit_count, method_ranks) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(), query, json.dumps(terms),
             json.dumps([r[0] for r in rows]),
             json.dumps([round(s, 5) for s in scores]), len(rows),
             json.dumps(ranks or {})))
        conn.commit()
        conn.close()
    except Exception:
        pass


def _query_terms(query):
    """Tokenise a spoken question into searchable terms.

    Possessives have to be stripped. The tokeniser keeps apostrophes so that
    "don't" survives as one word, which meant "what's my sister's name" came
    out as ["what's", "sister's", "name"] and matched nothing: no memory
    contains the string "sister's". Keyword search returned zero on both name
    questions he actually asked, and it looked like a ranking problem rather
    than a tokenising one.

    Stripping the possessive also feeds the stopword list correctly, since
    "what's" only becomes the stopword "what" once the suffix is gone."""
    terms = []
    for token in _FTS_SAFE.findall(query.lower()):
        token = token[:-2] if token.endswith("'s") else token.rstrip("'")
        if token and token not in _FTS_STOPWORDS and len(token) > 1:
            terms.append(token)
    return terms


def search_memories(query, limit=5, tier=None, log=False, exclude=()):
    """Hybrid retrieval: keyword and semantic, fused by reciprocal rank.

    The two methods fail in opposite directions, which is the whole reason to
    run both. Keyword is exact and blind to paraphrase: it cannot connect "who
    am I closest to" with a memory about who he goes to when something is
    wrong. Semantics handles that and is vaguer about names and dates, where an
    exact token is the entire signal.

    They are fused by reciprocal rank rather than by blending their scores,
    because their scores are not comparable. One produces summed inverse
    document frequencies in the single digits, the other cosines between zero
    and one, and any mapping between the two is invented. RRF discards the
    magnitudes and keeps only the ordering, so each method votes on equal terms
    without either being calibrated against the other.

    Each method is asked for more candidates than the caller wants, so fusion
    has something to work with rather than merging two already truncated lists.

    exclude drops ids before fusion, so memories the caller already has do not
    take places in the ranking. The pool grows by as many, so excluding them
    cannot leave it short.
    """
    terms = _query_terms(query)
    exclude = set(exclude)
    pool = max(limit * 3, 10) + len(exclude)

    keyword = search_keyword(query, limit=pool, tier=tier)
    try:
        import embeddings
        embeddings.backfill(verbose=False)
        semantic = embeddings.search(query, limit=pool, tier=tier)
    except Exception:
        # No model, no vectors, or a load failure. Degrading to keyword only is
        # correct: retrieval getting worse is survivable, a turn that raises is
        # not.
        semantic = []

    fused = {}
    ranks = {"keyword": [], "semantic": []}
    for name, results in (("keyword", keyword), ("semantic", semantic)):
        results = [row for row in results if row[0] not in exclude]
        for rank, row in enumerate(results):
            ranks[name].append(row[0])
            entry = fused.setdefault(row[0], {"row": row, "score": 0.0})
            entry["score"] += 1.0 / (RRF_K + rank + 1)

    ordered = sorted(fused.values(), key=lambda e: e["score"], reverse=True)
    rows = [e["row"] for e in ordered[:limit]]

    if log:
        _log_retrieval(query, terms, rows,
                       [round(e["score"], 5) for e in ordered[:limit]], ranks)
    return rows


def search_keyword(query, limit=5, tier=None):
    """Rank memories against a spoken query. Empty list when nothing matches.

    Returns (id, content, category) so results drop straight into the same
    prompt blocks the resident memories use."""
    terms = _query_terms(query)
    if not terms:
        return []

    conn = sqlite3.connect(DB_PATH)
    sql = ("SELECT m.id, m.content, m.category "
           "FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid "
           "WHERE memories_fts MATCH ? AND m.status = 'active' ")
    params = [" OR ".join(terms)]
    if tier is not None:
        sql += "AND m.tier = ? "
        params.append(tier)

    try:
        rows = conn.execute(sql, params).fetchall()
        # Rank on rarity alone, deliberately not on bm25.
        #
        # bm25 normalises by document length, and for "what did I build with
        # the accelerometer" that ranked a 251 character memory about VS Code
        # above the 380 character one about MotionSense, because the long
        # document was penalised for its length while the short one happened to
        # contain "build". Length normalisation is there to stop a long
        # document winning by sheer surface area, which is a real problem for
        # web pages and no problem at all for a corpus of one sentence facts.
        # Here it only punishes the memories that carry the most detail, which
        # are exactly the ones worth retrieving.
        #
        # So: score a row by how rare the query terms it contains are, and
        # ignore how long it is. One document frequency lookup per term, over a
        # corpus in the hundreds.
        total = conn.execute(
            "SELECT COUNT(*) FROM memories WHERE status = 'active'"
        ).fetchone()[0] or 1
        weights = {}
        for term in terms:
            df = conn.execute(
                "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH ?",
                (term,)).fetchone()[0]
            weights[term] = math.log(total / df) if df else 0.0

        def score(row):
            words = set(_FTS_SAFE.findall(row[1].lower()))
            return sum(w for t, w in weights.items() if t in words)

        # A floor, because any match at all is not evidence of relevance.
        # "What time is it" survived the stopword list on the single word
        # "time", matched two memories that happened to contain "for a time",
        # and attached his grandfather and Alejandra to a question about the
        # clock. That is precisely the irrelevant volunteering the tier split
        # existed to stop.
        #
        # The floor is expressed in document frequency rather than as a raw
        # number, so it keeps meaning as the corpus grows: a row has to match
        # terms at least as informative as one appearing in RECALL_MIN_DF
        # documents. Note this cannot be tuned to perfection, since idf does
        # not separate a useful term from a useless one here. "azarieyah"
        # scores lower than "time" because she appears in eleven memories and
        # it appears in eight. Names are good search terms and common nouns are
        # not, and nothing in the statistics knows that. This is the ceiling of
        # keyword retrieval, and the reason to log misses rather than trust it.
        floor = math.log(total / RECALL_MIN_DF) if total > RECALL_MIN_DF else 0.0
        ranked = sorted(((score(r), r) for r in rows), key=lambda p: p[0],
                        reverse=True)
        rows = [r for s, r in ranked if s >= floor][:limit]
    except sqlite3.OperationalError:
        # A query that still parses badly should cost Nova nothing. Losing the
        # retrieval is survivable; raising inside prompt assembly is not.
        rows = []
    conn.close()
    return rows


def memory_manifest(tier=2):
    """Category counts for the non resident tier, for the prompt's index.

    Nova cannot search for something she does not know exists, so the prompt
    carries the shape of what is retrievable even when the facts themselves are
    not present. Roughly a hundred tokens, and without it search either never
    fires or fires on everything."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT category, COUNT(*) FROM memories "
        "WHERE status = 'active' AND tier = ? "
        "GROUP BY category ORDER BY COUNT(*) DESC", (tier,)
    ).fetchall()
    conn.close()
    return rows


def get_episodic_memories(limit=20):
    """Most recent active explicit or approved-implicit memories. Ordered by
    id, not created_at: seed rows share a timestamp and ties on created_at
    have no defined order in SQLite.

    Includes source='implicit' as well as 'explicit': an implicit row only
    reaches status='active' by being approved through the pending queue, so
    including it here is already correct without rewriting its source,
    which stays as provenance for tracking approved vs rejected model
    generated memories."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    rows = c.execute(
        "SELECT id, content FROM memories "
        "WHERE source IN ('explicit', 'implicit') AND status = 'active' "
        # Expiry is enforced here rather than by a sweep. A volatile memory
        # whose date has passed stops being retrieved the moment it passes,
        # with no job to schedule and nothing to fall out of sync. expire_memories
        # only marks what this already hides, for the sake of the listing.
        "  AND NOT (volatile = 1 AND references_date IS NOT NULL "
        "           AND references_date < ?) "
        "ORDER BY id DESC LIMIT ?",
        (datetime.now().isoformat(), limit)
    ).fetchall()
    conn.close()
    return rows


def get_pending_memories(limit=100):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    rows = c.execute(
        "SELECT id, content, category, source, confidence FROM memories "
        "WHERE status = 'pending' ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return rows


def get_active_memories(limit=50, offset=0):
    """All active memories (seed and explicit/approved-implicit) with full
    metadata, paginated, for the GET /memories listing endpoint. The seed
    corpus alone can run over a hundred rows, so this always returns the
    total active count alongside the page so a caller can tell when there
    is more."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    total = c.execute("SELECT COUNT(*) FROM memories WHERE status = 'active'").fetchone()[0]
    rows = c.execute(
        "SELECT id, content, category, source, confidence, status FROM memories "
        "WHERE status = 'active' ORDER BY id DESC LIMIT ? OFFSET ?",
        (limit, offset)
    ).fetchall()
    conn.close()
    return rows, total


def memory_content(memory_id: int):
    """The text of one memory, or None when the id does not exist."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT content FROM memories WHERE id = ?", (memory_id,)).fetchone()
    conn.close()
    return row[0] if row else None


def memory_status(memory_id: int):
    """The status of one memory, or None when the id does not exist."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT status FROM memories WHERE id = ?", (memory_id,)).fetchone()
    conn.close()
    return row[0] if row else None


def supersede_memory(old_id: int, new_content: str, **fields):
    """Replace a memory with a corrected one, keeping the link between them.

    Deleting and re-adding loses the fact that something changed. An exam that
    moved from Friday to Thursday is different information from an exam that was
    always Thursday, and only one of those survives a delete.

    The old row goes to status 'superseded', which every retrieval already
    filters out, so the prompt sees only the current answer. superseded_by points
    at the replacement so the chain can be walked later.

    Returns the new row id, or None when old_id does not exist."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    old = c.execute(
        "SELECT source, category, confidence, volatile, references_date "
        "FROM memories WHERE id = ?", (old_id,)
    ).fetchone()
    if old is None:
        conn.close()
        return None

    # Inherit the old row's classification unless the caller overrides it. A
    # correction is usually the same kind of fact, and re-specifying every field
    # to fix a typo is how fields drift.
    source, category, confidence, volatile, references_date = old
    now = datetime.now().isoformat()
    c.execute(
        """INSERT INTO memories
           (content, category, source, created_at, references_date, volatile,
            confidence, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'active')""",
        (new_content,
         fields.get("category", category),
         fields.get("source", source),
         now,
         fields.get("references_date", references_date),
         int(fields.get("volatile", volatile)),
         fields.get("confidence", confidence))
    )
    new_id = c.lastrowid
    c.execute(
        "UPDATE memories SET status = 'superseded', superseded_by = ?, "
        "superseded_at = ? WHERE id = ?",
        (new_id, now, old_id)
    )
    conn.commit()
    conn.close()
    print(f"Memory {old_id} superseded by {new_id}: {new_content}", flush=True)
    return new_id


def get_memory_chain(memory_id: int):
    """Walk a memory back through everything it replaced, newest first.

    This is the payoff for not deleting. It answers "what did this used to say"
    and "when did it change", which a delete cannot."""
    conn = sqlite3.connect(DB_PATH)
    chain = []
    seen = set()
    current = memory_id
    while current is not None and current not in seen:
        seen.add(current)
        row = conn.execute(
            "SELECT id, content, status, created_at, superseded_by, superseded_at "
            "FROM memories WHERE id = ?", (current,)
        ).fetchone()
        if row is None:
            break
        chain.append(row)
        # Walk backwards: find whatever this row replaced.
        prev = conn.execute(
            "SELECT id FROM memories WHERE superseded_by = ?", (current,)
        ).fetchone()
        current = prev[0] if prev else None
    conn.close()
    return chain


def expire_memories():
    """Mark volatile memories whose date has passed.

    Bookkeeping only. get_episodic_memories already excludes these at read time,
    so this changes nothing about what Nova sees; it exists so an expired memory
    shows as expired in a listing rather than looking active and mysteriously
    absent from her answers.

    Returns how many were marked."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "UPDATE memories SET status = 'expired' "
        "WHERE status = 'active' AND volatile = 1 "
        "  AND references_date IS NOT NULL AND references_date < ?",
        (datetime.now().isoformat(),)
    )
    marked = c.rowcount
    conn.commit()
    conn.close()
    if marked:
        print(f"Expired {marked} volatile memories past their date", flush=True)
    return marked


def approve_memory(memory_id: int) -> bool:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "UPDATE memories SET status = 'active' WHERE id = ? AND status = 'pending'",
        (memory_id,)
    )
    updated = c.rowcount
    conn.commit()
    conn.close()
    return updated > 0


def dismiss_memory_pair(a: int, b: int) -> None:
    """Record that these two memories are different facts. Idempotent.

    Keyed on ids, so a pair whose memory is later fixed, which makes a new id,
    can be listed again. That is deliberate: the text he judged is not the text
    that is there now."""
    low, high = sorted((int(a), int(b)))
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT OR IGNORE INTO memory_pair_dismissals (low_id, high_id, created_at) "
        "VALUES (?, ?, ?)", (low, high, datetime.now().isoformat()))
    conn.commit()
    conn.close()


def dismissed_memory_pairs() -> set:
    """Every dismissed pair, as frozensets of two ids."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT low_id, high_id FROM memory_pair_dismissals").fetchall()
    conn.close()
    return {frozenset(row) for row in rows}


def merge_memories(keep_id: int, drop_id: int, content: str):
    """Two memories become one: keep_id is superseded by content, and drop_id is
    deleted. Returns the new id, or None when either id is not active or pending.

    One transaction, because the two halves are only safe together. A replace
    without the delete leaves both facts; a delete without the replace loses one.
    Over a tunnel from a phone the connection can drop between two requests, so
    the app sends one.

    drop_id may be pending: a pending fact that updates a stored one is merged
    into it rather than approved beside it. The dropped row's embedding goes with
    it; the new row's is written by the next search."""
    conn = sqlite3.connect(DB_PATH)
    try:
        c = conn.cursor()
        found = dict(c.execute(
            "SELECT id, status FROM memories WHERE id IN (?, ?)",
            (keep_id, drop_id)).fetchall())
        if (keep_id == drop_id or found.get(keep_id) not in ("active", "pending")
                or found.get(drop_id) not in ("active", "pending")):
            return None
        source, category, confidence, volatile, references_date = c.execute(
            "SELECT source, category, confidence, volatile, references_date "
            "FROM memories WHERE id = ?", (keep_id,)).fetchone()
        now = datetime.now().isoformat()
        # Active whatever keep_id was: he wrote or approved this text himself.
        c.execute(
            """INSERT INTO memories
               (content, category, source, created_at, references_date, volatile,
                confidence, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'active')""",
            (content.strip(), category, source, now, references_date, volatile, confidence))
        new_id = c.lastrowid
        c.execute("UPDATE memories SET status = 'superseded', superseded_by = ?, "
                  "superseded_at = ? WHERE id = ?", (new_id, now, keep_id))
        c.execute("DELETE FROM memories WHERE id = ?", (drop_id,))
        c.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (drop_id,))
        conn.commit()
    finally:
        conn.close()
    print(f"Memories {keep_id} and {drop_id} merged into {new_id}: {content}", flush=True)
    return new_id


def delete_memory(memory_id: int) -> bool:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    deleted = c.rowcount
    conn.commit()
    conn.close()
    return deleted > 0


# ── Conversation history ──

def save_message(role, content, device="pi", channel=None):
    """channel is "voice" or "text" when the turn has one, else NULL."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO conversation_history (role, content, created_at, source_device, channel) "
        "VALUES (?, ?, ?, ?, ?)",
        (role, content, datetime.now().isoformat(), device, channel)
    )
    message_id = c.lastrowid
    conn.commit()
    conn.close()
    return message_id


def delete_message(message_id):
    """Remove one message from the history Nova reads back.

    For speech she decided was not meant for her. Kept, it sat in the
    transcript as his words, and consecutive user messages are sent as one
    turn: on Sep 16 2026 "Ain't no one." and two ignored "cancel the timer."
    arrived merged, and she answered the fragment instead of the request."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM conversation_history WHERE id = ?", (message_id,))
    conn.commit()
    conn.close()


def extend_message(message_id, text, drop_suffix="", drop_words=0):
    """Add to a saved message after the fact, in place.

    For a reply she was cut off in and then finished: the row said what he heard
    and ended in the cut off mark, and left alone it tells the next turn he never
    heard the rest. drop_suffix is that mark, taken off first so the row reads as
    one reply. drop_words then takes that many words off the end: the partial
    sentence she restarted, which text says again in full, so the row never
    reads it twice. A missing id does nothing."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT content FROM conversation_history WHERE id = ?",
                       (message_id,)).fetchone()
    if row is not None:
        content = row[0]
        if drop_suffix and content.endswith(drop_suffix):
            content = content[:-len(drop_suffix)].rstrip()
        if drop_words:
            content = " ".join(content.split()[:-drop_words])
        conn.execute("UPDATE conversation_history SET content = ? WHERE id = ?",
                     (f"{content} {text}".strip(), message_id))
        conn.commit()
    conn.close()


def get_recent_messages(limit=20):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT role, content FROM conversation_history ORDER BY id DESC LIMIT ?",
        (limit,)
    )
    rows = c.fetchall()
    conn.close()
    rows.reverse()
    return [{"role": role, "content": content} for role, content in rows]


def hevy_workouts_seen():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT DISTINCT workout_id FROM hevy_progressions").fetchall()
    conn.close()
    return {row[0] for row in rows}


def record_hevy_progression(workout, routine, raises, kind="raise"):
    """raises is [(exercise, from_lb, to_lb)]; empty still marks the workout seen.
    kind is "restore" when a raise the app undid was put back."""
    now = datetime.now().isoformat()
    rows = [(now, workout["id"], workout["start_time"], routine["id"], routine["title"], *r, kind)
            for r in raises] or [(now, workout["id"], workout["start_time"], routine["id"],
                                  routine["title"], None, None, None, kind)]
    conn = sqlite3.connect(DB_PATH)
    conn.executemany(
        "INSERT INTO hevy_progressions (processed_at, workout_id, workout_start, routine_id,"
        " routine_title, exercise, from_lb, to_lb, kind) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def hevy_raises_after(workout_start, kind="raise"):
    """{exercise: (from_lb, to_lb)} raised, or restored, after the session that
    started then."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT exercise, from_lb, to_lb FROM hevy_progressions"
        " WHERE workout_start = ? AND exercise IS NOT NULL AND kind = ?",
        (workout_start, kind)).fetchall()
    conn.close()
    return {exercise: (from_lb, to_lb) for exercise, from_lb, to_lb in rows}


def hevy_held_weights(routine_id):
    """{exercise: pounds} the latest weight MILES set for each lift in a routine."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT exercise, to_lb FROM hevy_progressions"
        " WHERE routine_id = ? AND exercise IS NOT NULL ORDER BY id", (routine_id,)).fetchall()
    conn.close()
    return dict(rows)


def checkin_ran(night):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT 1 FROM checkin_log WHERE night = ? LIMIT 1",
                       (night.isoformat(),)).fetchone()
    conn.close()
    return row is not None


def checkin_said():
    """Every key the check in has ever said. Keys carry their own week or
    stretch, so an old one never matches a new point and needs no pruning."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT key FROM checkin_log WHERE key IS NOT NULL").fetchall()
    conn.close()
    return {row[0] for row in rows}


def record_checkin(night, points, skipped=()):
    """points is [Point]; empty still marks the night as run."""
    now = datetime.now().isoformat()
    skipped = ",".join(skipped) or None
    rows = [(now, night.isoformat(), p.key, p.summary, skipped) for p in points] \
        or [(now, night.isoformat(), None, None, skipped)]
    conn = sqlite3.connect(DB_PATH)
    conn.executemany("INSERT INTO checkin_log (ran_at, night, key, summary, skipped)"
                     " VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def last_reply_at():
    """When Nova last replied, or None before she ever has."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT created_at FROM conversation_history WHERE role = 'assistant'"
        " ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    return datetime.fromisoformat(row[0]) if row else None


def latest_message_id():
    """The newest conversation_history id, or 0 when there is none. Taken when a
    conversation starts, so a guest's history can begin after it."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT MAX(id) FROM conversation_history").fetchone()
    conn.close()
    return row[0] or 0


def get_messages_after(after_id, limit=20):
    """Messages saved after after_id, oldest first, at most limit of them.

    What a guest turn gets instead of get_recent_messages: only the conversation
    it is part of. His own history is his; the guest prompt says those facts are
    not in front of Nova, and this is what makes that true."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT role, content FROM conversation_history WHERE id > ? "
        "ORDER BY id DESC LIMIT ?", (after_id, limit)).fetchall()
    conn.close()
    rows.reverse()
    return [{"role": role, "content": content} for role, content in rows]


def get_history(limit: int = 50, offset: int = 0) -> list:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT role, content, created_at, source_device FROM conversation_history"
        " ORDER BY id DESC LIMIT ? OFFSET ?",
        (limit, offset)
    )
    rows = c.fetchall()
    conn.close()
    rows.reverse()
    return [
        {"role": r, "content": c, "created_at": t, "source_device": d}
        for r, c, t, d in rows
    ]


# ── Timing log ──

def log_timing(turn_type, action_fired, transcript, speech_end_to_endpoint_ms,
               transcribe_ms, verify_ms, claude_ttft_ms, claude_total_ms,
               tts_ttfb_ms, tts_first_audio_ms, action_ms, total_perceived_ms,
               model=None, response=None, cache_read_tokens=None,
               cache_creation_tokens=None, first_sentence_ms=None,
               max_pause_ms=None, tool_ms=None, second_ttft_ms=None,
               local_intent=False, bridge_ms=None, claude_head_start_ms=None,
               intent_ms=None, retrieval_ms=None):
    # Derived here rather than at every call site so the count and the text it
    # describes can never drift apart.
    response_words = len(response.split()) if response else None

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """INSERT INTO timing_log
           (created_at, turn_type, action_fired, transcript,
            speech_end_to_endpoint_ms, transcribe_ms, verify_ms,
            claude_ttft_ms, claude_total_ms, tts_ttfb_ms, tts_first_audio_ms,
            action_ms, total_perceived_ms, model, response, response_words,
            cache_read_tokens, cache_creation_tokens, first_sentence_ms, max_pause_ms,
            tool_ms, second_ttft_ms, local_intent, bridge_ms, claude_head_start_ms,
            intent_ms, retrieval_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (datetime.now().isoformat(), turn_type, int(action_fired), transcript,
         speech_end_to_endpoint_ms, transcribe_ms, verify_ms,
         claude_ttft_ms, claude_total_ms, tts_ttfb_ms, tts_first_audio_ms,
         action_ms, total_perceived_ms, model, response, response_words,
         cache_read_tokens, cache_creation_tokens, first_sentence_ms,
         max_pause_ms, tool_ms, second_ttft_ms, int(local_intent), bridge_ms,
         claude_head_start_ms, intent_ms, retrieval_ms)
    )
    conn.commit()
    conn.close()


def log_tool_call(tool_name, arguments, result, is_error=False,
                  duration_ms=None, model=None, is_notice=False):
    """One row per tool call. Truncates the result on write.

    Failures are logged too, with is_error set. A tool that errored is the most
    interesting row in the table: it is the one that explains why Nova said
    something strange. A notice (tools.ToolNotice) sets is_notice instead,
    since it was an expected outcome and not a fault."""
    text = "" if result is None else str(result)
    if len(text) > TOOL_RESULT_MAX_CHARS:
        text = text[:TOOL_RESULT_MAX_CHARS] + "..."

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO tool_call_log
           (created_at, tool_name, arguments, result, is_error, duration_ms,
            model, is_notice)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (datetime.now().isoformat(), tool_name, json.dumps(arguments or {}),
         text, int(is_error), duration_ms, model, int(is_notice))
    )
    conn.commit()
    conn.close()


def log_alert(kind, content, fired_at, mode, delay_ms=None):
    """One row per delivered alert. Written at delivery, not at firing, so a
    queued alert that is still waiting never appears as though it landed."""
    now = datetime.now().isoformat()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO alert_log
           (created_at, kind, content, fired_at, delivered_at, delay_ms, mode)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (now, kind, content, fired_at, now, delay_ms, mode)
    )
    conn.commit()
    conn.close()


def get_pronunciations():
    """Every grapheme and alias, longest grapheme first.

    The ordering is the substitution rule, not a display preference. Applying
    "Lethanial Leveille" before "Lethanial" is what lets a multi word entry win
    over a single word one that is a prefix of it. Sorting here rather than at
    each call site means the rule cannot be forgotten by a new caller."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT grapheme, alias, arpabet FROM pronunciations "
        "ORDER BY LENGTH(grapheme) DESC"
    ).fetchall()
    conn.close()
    return rows


def upsert_pronunciation(grapheme, alias, ipa=None, arpabet=None, verified=False):
    """Add or replace one entry at runtime, no migration needed.

    grapheme is UNIQUE, so this is an update when it already exists. created_at
    is preserved on update and only updated_at moves, so the table records when
    a pronunciation was first needed as well as when it was last corrected."""
    now = datetime.now().isoformat()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO pronunciations
           (grapheme, alias, ipa, arpabet, verified, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(grapheme) DO UPDATE SET
             alias = excluded.alias,
             ipa = excluded.ipa,
             arpabet = excluded.arpabet,
             verified = excluded.verified,
             updated_at = excluded.updated_at""",
        (grapheme, alias, ipa, arpabet, int(verified), now, now)
    )
    conn.commit()
    conn.close()


def prune_tool_call_log(max_rows=2000):
    """Cap the table by row count, oldest first, the way ARCHIVE_MAX_FILES caps
    recordings. Called opportunistically rather than on a schedule."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "DELETE FROM tool_call_log WHERE id NOT IN "
        "(SELECT id FROM tool_call_log ORDER BY id DESC LIMIT ?)",
        (max_rows,)
    )
    conn.commit()
    conn.close()


# ── Verification log ──

def log_verification(similarity, accepted, threshold_used, transcript, duration_seconds,
                      embedded_duration_seconds, turn_type, wake_confidence=None,
                      outcome='scored', rms_dbfs=None, snr_db=None, spectral_tilt=None,
                      recording_path=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """INSERT INTO verification_log
           (created_at, similarity, accepted, threshold_used, transcript, duration_seconds,
            embedded_duration_seconds, wake_confidence, turn_type, outcome,
            rms_dbfs, snr_db, spectral_tilt, recording_path)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (datetime.now().isoformat(), similarity, int(accepted), threshold_used,
         transcript, duration_seconds, embedded_duration_seconds, wake_confidence,
         turn_type, outcome, rms_dbfs, snr_db, spectral_tilt, recording_path)
    )
    conn.commit()
    conn.close()


def due_reminders(now_iso):
    """Reminders that have come due and have not been delivered.

    The table is the only state a reminder has. It used to be the thread that
    set_reminder spawned: the row was written and then a time.sleep thread did
    the actual firing, so the row recorded that a reminder existed while the
    thread was the only thing that could act on it. A restart kept the row and
    dropped the thread, which meant every pending reminder was silently lost on
    any deploy or crash, and Restart=always makes both routine.

    due_at is stored as an ISO 8601 string, and ISO 8601 sorts and compares
    lexicographically in the same order as chronologically, so a string
    comparison here is a time comparison. That holds only while every writer
    uses the same format and no timezone suffixes are mixed in; set_reminder
    builds it with datetime.isoformat() and nothing else writes the column.

    Rows with a NULL due_at are never returned. Those are reminders saved
    without a time, which the tool description explicitly supports, and they
    are notes rather than alarms."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT id, content, due_at, kind FROM reminders "
            "WHERE completed = 0 AND due_at IS NOT NULL AND due_at <= ? "
            "ORDER BY due_at", (now_iso,)).fetchall()
    finally:
        conn.close()


def complete_reminder(reminder_id):
    """Mark one reminder delivered, by id.

    By id specifically. The old code matched on content AND due_at, so two
    reminders that happened to agree on both were completed by a single firing
    and only one of them was ever spoken."""
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.execute(
            "UPDATE reminders SET completed = 1 WHERE id = ? AND completed = 0",
            (reminder_id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def open_reminders():
    """Every reminder not yet delivered, soonest first. Ones saved without a
    time are notes rather than alarms, so they come last."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT id, content, due_at, created_at, kind FROM reminders "
            "WHERE completed = 0 ORDER BY due_at IS NULL, due_at, id").fetchall()
    finally:
        conn.close()


def cancel_reminder_by_id(reminder_id):
    """Cancel one outstanding reminder. By id, because a tap names exactly one
    row, while cancelling by voice matches on words and can take several."""
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.execute(
            "DELETE FROM reminders WHERE id = ? AND completed = 0", (reminder_id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def active_reminder_count(kind=None):
    """How many reminders are outstanding.

    Local intent uses this to decide whether "cancel that" is unambiguous.
    Exactly one outstanding reminder means there is nothing to disambiguate;
    zero or several means Claude should handle it, because picking the wrong
    one is worse than taking four seconds to pick the right one."""
    conn = sqlite3.connect(DB_PATH)
    try:
        if kind is None:
            return conn.execute(
                "SELECT COUNT(*) FROM reminders WHERE completed = 0").fetchone()[0]
        # By kind since timers became rows: "cancel the timer" with one reminder
        # outstanding must not cancel the reminder.
        return conn.execute(
            "SELECT COUNT(*) FROM reminders WHERE completed = 0 AND kind = ?",
            (kind,)).fetchone()[0]
    finally:
        conn.close()


# ── Tasks ──
# Every function takes now=None so a test can say exactly what time it is.
# Production passes nothing and gets the real clock.

# The task day is New York's, whatever zone the process runs in. The Pi is set
# to America/New_York, so production is unchanged; a process in UTC (a test, a
# cloud run) still gets the day he lives in.
TASK_ZONE = ZoneInfo("America/New_York")


def _utc_now():
    """The one real clock read for the task day; a test replaces it."""
    return datetime.now(timezone.utc)


def task_clock():
    """Now on the New York wall clock, as a naive datetime like the rest of the
    file. Every task write that needs "now" reads this, never datetime.now()."""
    return _utc_now().astimezone(TASK_ZONE).replace(tzinfo=None)


def task_day(now=None):
    """The date a moment counts toward, with days starting at DAY_STARTS_AT_HOUR.

    Moving the clock back that many hours and then taking the date does it in
    one step. With the boundary at 4: 1am on the 13th becomes 9pm on the 12th,
    so it counts for the 12th; 4am on the 13th becomes midnight on the 13th,
    the first moment of the new day.

    With no moment the New York clock is used. A naive moment is taken as New
    York wall time, as every caller passes; an aware one is converted first."""
    if now is None:
        now = task_clock()
    elif now.tzinfo is not None:
        now = now.astimezone(TASK_ZONE).replace(tzinfo=None)
    return (now - timedelta(hours=DAY_STARTS_AT_HOUR)).date().isoformat()


def weekdays_text(weekdays):
    """The stored form of a weekday choice: None for every day, else the sorted
    comma list of distinct ISO weekdays ("4,7"). Raises ValueError otherwise."""
    if weekdays is None:
        return None
    days = list(weekdays)
    if (not days or len(set(days)) != len(days)
            or any(type(day) is not int or not 1 <= day <= 7 for day in days)):
        raise ValueError("weekdays must be distinct days from 1 to 7")
    if len(days) == 7:
        return None
    return ",".join(str(day) for day in sorted(days))


def weekdays_list(text):
    """The stored comma list as a sorted list of ints, or None for every day."""
    if not text:
        return None
    return sorted(int(part) for part in text.split(","))


def _iso_weekday(day):
    return date.fromisoformat(day).isoweekday()


def scheduled_on(task, day):
    """Whether a recurring task (a dict) is due on `day` by its schedule alone
    (daily, weekdays, every n days, or an allowed day of a per week item). A
    pause, a skip, a completion and the hard day rule are not looked at: the
    presence of an item on a list is schedules.presence."""
    return schedules.due_on_calendar(task, day)


def _presence_of(conn, task, day, today):
    """The recurring task's presence on `day`, with the fields a list needs
    set on its dict: carried_from, week_count, schedule_note. None when it
    is not on that day's list."""
    found = schedules.presence(conn, task, day, today)
    if not found.shown:
        return None
    task["carried_from"] = found.carried_from
    task["week_count"] = found.week_count
    task["schedule_note"] = found.note
    return found


def add_task(text, recurrence=None, now=None, scheduled_for=None, due_date=None, minutes=None,
             short_title=None, *, start_date=None, weekdays=None, schedule=None, category=None,
             intensity=None, log=None, conn=None):
    """Save a task and return its id. With conn the insert and its change row
    join the caller's open transaction and are neither committed nor closed
    here. recurrence is None for a one time task or 'daily'; the table's CHECK
    refuses anything else. weekdays (a list of ISO weekdays) makes a recurring
    task repeat on those days only.

    A one time task with no scheduled_for is in the backlog (not on today's
    list). Voice adds pass today's day, so "add call the bank" still lands on
    today; capture passes nothing, so a capture waits in the backlog.

    The insert and its change row commit together. log, a dict, receives the
    change id under "change_id"."""
    now = now or task_clock()
    if weekdays is not None and recurrence != "daily":
        raise ValueError("weekdays are only for a repeating task")
    if schedule is not None:
        # A stored schedule (piece A) wins over weekdays, and writes the 052
        # weekdays beside it so old code shows a weekdays item on its days.
        if recurrence != "daily":
            raise ValueError("a schedule is only for a repeating task")
        if weekdays is not None:
            raise ValueError("send a schedule or weekdays, not both")
        schedule = schedules.validate(schedule)
        weekdays = schedules.legacy_weekdays(schedule)
        schedule = json.dumps(schedule, sort_keys=True, separators=(",", ":"))
    else:
        weekdays = weekdays_text(weekdays)
    if category is not None and category not in schedules.CATEGORIES:
        raise ValueError("category must be workout, cardio, reading or other")
    if intensity is not None and intensity not in schedules.INTENSITIES:
        raise ValueError("intensity must be hard or easy")
    if start_date is not None:
        if recurrence != "daily":
            raise ValueError("start_date is only for daily tasks")
        try:
            first = date.fromisoformat(start_date)
        except (TypeError, ValueError):
            raise ValueError("start_date must be a real YYYY-MM-DD date") from None
        if first.isoformat() != start_date:
            raise ValueError("start_date must be a real YYYY-MM-DD date")
        today = task_day(now)
        offset = (first - date.fromisoformat(today)).days
        if offset < 0:
            raise ValueError(f"start_date cannot be before today, {today}")
        if offset > 365:
            raise ValueError("start_date is more than a year away")
        if offset == 0:
            start_date = None
    insert = ("INSERT INTO tasks (text, recurrence, created_at, scheduled_for, due_date, minutes, "
              "short_title, start_date, weekdays, schedule, category, intensity) "
              "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
    values = (text, recurrence, now.isoformat(), scheduled_for, due_date, minutes, short_title,
              start_date, weekdays, schedule, category, intensity)

    def write(conn):
        task_id = conn.execute(insert, values).lastrowid
        change = task_changes.Change(conn, "task_add", f"adding {text}")
        change.inserted("tasks", {"id": task_id})
        return task_id, change.commit(task_clock())

    if conn is not None:
        task_id, change_id = write(conn)
    else:
        with closing(sqlite3.connect(DB_PATH)) as own, own:
            task_id, change_id = write(own)
    if log is not None:
        log["change_id"] = change_id
    return task_id


class TaskSkipped(ValueError):
    """A daily task cannot be marked done on a day it was skipped."""


class TaskNotDue(ValueError):
    """A recurring task cannot be marked done on a day its weekdays leave out."""


class TaskPaused(ValueError):
    """A paused item cannot be completed, reopened or skipped on a paused day."""


class TaskMetric(ValueError):
    """A metric task (daily steps) checks itself; it is never completed by hand."""


class TaskNothingToDo(ValueError):
    """A track task has no assignment right now, so there is nothing to complete."""


class TaskNotStarted(ValueError):
    def __init__(self, start_date):
        super().__init__("The daily task has not started")
        self.start_date = start_date


def complete_task(task_id, now=None, day=None, log=None):
    """Mark an eligible task done. An inactive task returns False.

    `day` is the task day the caller validated. Voice passes it so a completion
    spoken before the 4am rollover and written after it still lands on the day
    he spoke about, never on whatever day the clock shows at write time."""
    captured = now or task_clock()
    result, task = apply_task_completion(
        task_id, complete=True, now=captured, today=day or task_day(captured), expected_day=None, log=log)
    if result == "paused":
        raise TaskPaused("The task is paused today")
    if result == "metric":
        raise TaskMetric("This one checks itself from your Oura ring.")
    if result == "not_started":
        raise TaskNotStarted(task["start_date"])
    if result == "skipped":
        raise TaskSkipped("The daily task was skipped today")
    if result == "not_today":
        raise TaskNotDue("The task is not due today")
    if result == "assignment_changed":
        raise TaskNothingToDo("The track has nothing to complete right now")
    return result == "ok"


def _record_task_completion(conn, task_id, day, now, completed_on=None):
    """completed_on is the task day a weekly item carried from `day` was done
    on (Amendment 2); None when it was done on its own day."""
    if completed_on is not None and completed_on != day:
        conn.execute("INSERT OR IGNORE INTO task_completions (task_id, date, completed_on) VALUES (?, ?, ?)",
                     (task_id, day, completed_on))
    else:
        conn.execute(
            "INSERT OR IGNORE INTO task_completions (task_id, date) VALUES (?, ?)",
            (task_id, day))
    # One time status and its completion must agree. Daily status is per occurrence.
    conn.execute(
        "UPDATE tasks SET status = 'done', updated_at = ? "
        "WHERE id = ? AND recurrence IS NULL",
        (now.isoformat(), task_id))


def tasks_today(now=None):
    """What is left to do today, as (id, text, recurrence) rows in the order
    they were added.

    One NOT EXISTS covers both kinds of task. For each active task it looks for
    a completion that settles it: for a one time task any completion at all
    (recurrence IS NULL makes the date test irrelevant), for a daily task only
    one dated today. A task with no such row is still to do. Archived tasks are
    left out before any of that is asked.

    Since migration 41 a one time task can carry a date and a status. It is on
    today's list while it is pending and its date is today or earlier. Since
    migration 44 a task with no date is in the backlog and is not on today's
    list. A task planned for Friday does not show on Tuesday, and one skipped,
    moved or done is settled."""
    today = task_day(now)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        # Whether a repeating task is on today's list is schedules.presence
        # (its days, its pause, the weekly grace), asked below; here only the
        # rows that could be are fetched.
        rows = conn.execute("""
            SELECT t.* FROM tasks t
            WHERE t.archived_at IS NULL
              AND ((t.recurrence IS NOT NULL AND (t.start_date IS NULL OR t.start_date <= :today))
                   OR (t.recurrence IS NULL AND t.status = 'pending'
                       AND t.scheduled_for IS NOT NULL AND t.scheduled_for <= :today))
              AND NOT EXISTS (
                  SELECT 1 FROM task_completions c
                  WHERE c.task_id = t.id
                    AND (t.recurrence IS NULL OR c.date = :today OR c.completed_on = :today))
              AND NOT EXISTS (
                  SELECT 1 FROM task_skips s WHERE s.task_id = t.id AND s.date = :today)
            ORDER BY t.id
        """, {"today": today}).fetchall()
        rows = [dict(row) for row in rows]
        rows = [row for row in rows
                if row["recurrence"] is None or _presence_of(conn, row, today, today) is not None]
    finally:
        conn.close()
    # Track tasks get today's computed title, and one with nothing to show
    # (no reading book, no pending overview) is left out (migration 053).
    shaped = _shape_track_rows(rows, today)
    return [(task["id"], task["text"], task["recurrence"]) for task in shaped]


def carried_from(task_id, day=None):
    """The missed day a weekly item is carried from on `day` (Amendment 2), or
    None when it is on its own day or not carried."""
    day = day or task_day()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None or row["recurrence"] is None:
            return None
        return schedules.presence(conn, dict(row), day, day).carried_from


def archive_task(task_id, now=None, *, kind="task_archive", summary=None, log=None):
    """Retire a task: it leaves today's list and can gain no new days, and the
    row and its completions stay. False when there is no active task with that
    id. The archive and its change row commit together."""
    now = now or task_clock()
    task = get_task(task_id)
    if task is None:
        return False
    outcome, change_id = edit_task(task_id, kind=kind, summary=summary or f"removing {task['text']}",
                                   archived_at=now.isoformat(), now=now, touch=False)
    if log is not None:
        log["change_id"] = change_id
    return outcome == "ok"


# The columns edit_task may write. Anything else is a programming error.
_EDITABLE = frozenset({"text", "scheduled_for", "due_date", "weekdays", "archived_at",
                       "schedule", "category", "intensity"})


def edit_task(task_id, *, kind, summary, now=None, touch=True, **fields):
    """Change an active task's columns and log the change, in one writer
    transaction. Returns (outcome, change id): "inactive" with None when there
    is no active task, else "ok" with the id, or None when every value was
    already as asked (nothing written). touch sets updated_at too."""
    unknown = set(fields) - _EDITABLE
    if unknown or not fields:
        raise ValueError(f"edit_task cannot write {sorted(unknown) or 'nothing'}")
    stamp = (now or task_clock()).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            task = _task_row(conn, task_id)
            if task is None or task["archived_at"] is not None:
                return "inactive", None
            if all(task[name] == value for name, value in fields.items()):
                return "ok", None
            change = task_changes.Change(conn, kind, summary)
            change.track("tasks", {"id": task_id})
            names = sorted(fields)
            values = [fields[name] for name in names]
            if "text" in fields and fields["text"] != task["text"]:
                # A rename clears the block name derived from the old title
                # (owner, Nov 29 2026). It is here, in the one writer, so voice,
                # PATCH and undo agree; undo restores the whole row, short title
                # included.
                names.append("short_title")
                values.append(None)
            if touch:
                names.append("updated_at")
                values.append(stamp)
            conn.execute(f"UPDATE tasks SET {', '.join(f'{n} = ?' for n in names)} WHERE id = ?",
                         values + [task_id])
            if fields.get("archived_at"):
                # Archiving a paused item ends its pause, in this change.
                pauses.end_for_archived(conn, change, "task", task_id)
            return "ok", change.commit(task_clock())


def _exact_first(rows, words):
    """The matching rule's first half, shared by tasks and list items.

    rows are everything containing words. If any of them is words exactly,
    ignoring case, only those come back: "milk" means milk, not oat milk. If
    none is, every partial match comes back, and the caller takes a single one
    as the answer and asks about several. The text is column 1 in both
    callers."""
    wanted = words.strip().lower()
    exact = [row for row in rows if row[1].lower() == wanted]
    return exact or rows


def active_tasks_matching(words):
    """Active tasks matching words, for "I took my vitamins", by the rule in
    _exact_first. The caller decides what to do with none or several; picking
    one here would be guessing."""
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            # A settled one time task (done, skipped, or moved, whose copy is
            # the live row) must not match, or every moved task is two rows
            # with one name and "I finished the essay" can never be answered.
            "SELECT id, text, recurrence FROM tasks "
            "WHERE archived_at IS NULL AND text LIKE ? "
            "AND (recurrence IS NOT NULL OR status = 'pending') ORDER BY id",
            (f"%{words.strip()}%",)).fetchall()
    finally:
        conn.close()
    return _exact_first(rows, words)


def task_candidates(day):
    """Every active task a spoken name may mean, as dicts, for the matcher:
    repeating tasks and pending one time tasks, with done_today and
    skipped_today for `day`. Settled one time tasks are left out, as in
    active_tasks_matching."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(f"""
            SELECT {_TASK_COLUMNS},
                   EXISTS (SELECT 1 FROM task_completions c
                           WHERE c.task_id = tasks.id AND c.date = :day) AS done_today,
                   EXISTS (SELECT 1 FROM task_skips s
                           WHERE s.task_id = tasks.id AND s.date = :day) AS skipped_today
            FROM tasks
            WHERE archived_at IS NULL AND (recurrence IS NOT NULL OR status = 'pending')
            ORDER BY id
        """, {"day": day}).fetchall()
        found = [dict(row) for row in rows]
        # paused_today lets a caller refuse "I did X" for a paused item in words
        # instead of matching some other task; hidden per week items stay in.
        pause_rows = pauses.all_rows(conn)
        for task in found:
            task["paused_today"] = (task["recurrence"] is not None
                                    and pauses.paused_on(conn, task, day, pause_rows) is not None)
        return _shape_track_rows(found, day)


def tasks_settled_on(day):
    """(id, text, how) for tasks settled on `day`: "done" for a completion that
    day (one time or repeating), "skipped" for a repeating task skipped that
    day. Archived tasks are left out."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return conn.execute("""
            SELECT t.id, t.text, 'done' FROM tasks t
            WHERE t.archived_at IS NULL AND EXISTS (
                SELECT 1 FROM task_completions c WHERE c.task_id = t.id AND c.date = :day)
            UNION ALL
            SELECT t.id, t.text, 'skipped' FROM tasks t
            WHERE t.archived_at IS NULL AND t.recurrence IS NOT NULL AND EXISTS (
                SELECT 1 FROM task_skips s WHERE s.task_id = t.id AND s.date = :day)
            ORDER BY 1
        """, {"day": day}).fetchall()


# ── Lists ──

def _list_name_candidates(name):
    """The names an existing list could be under, the name as said first.

    Both directions: "groceries" could be the grocery list ("ies" to "y") and
    "errands" the errand list (trailing "s" off), and the other way "supply"
    could be the supplies list ("y" to "ies") and "errand" the errands list
    ("s" on). These are only ever looked up, never stored: a candidate that
    matches no list is dropped, so "glasses" can find a "glasse" list only if
    one somehow exists, and otherwise a new list is named exactly as said."""
    candidates = [name]
    if name.endswith("ies"):
        candidates.append(name[:-3] + "y")
    if name.endswith("s"):
        candidates.append(name[:-1])
    if name.endswith("y"):
        candidates.append(name[:-1] + "ies")
    candidates.append(name + "s")
    return candidates


def find_list(name):
    """A list's id by name, or None, trying the name as said and then the
    plural forms in _list_name_candidates. Reading never creates a list, so
    "what's on my hardware list" cannot leave an empty list behind."""
    conn = sqlite3.connect(DB_PATH)
    try:
        for candidate in _list_name_candidates(name):
            row = conn.execute("SELECT id FROM lists WHERE name = ?",
                               (candidate,)).fetchone()
            if row:
                return row[0]
        return None
    finally:
        conn.close()


def get_or_create_list(name, now=None):
    """A list's id, creating the list the first time something is added to it.

    An existing list wins, by find_list, so "groceries" adds to grocery rather
    than starting a second list. Only when nothing matches is a list created,
    under the name exactly as given. INSERT OR IGNORE leans on the UNIQUE name,
    so two adds racing to create the same list still end with one row, and the
    SELECT after it finds that row either way."""
    existing = find_list(name)
    if existing is not None:
        return existing
    now = now or datetime.now()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("INSERT OR IGNORE INTO lists (name, created_at) VALUES (?, ?)",
                     (name, now.isoformat()))
        conn.commit()
        return conn.execute("SELECT id FROM lists WHERE name = ?", (name,)).fetchone()[0]
    finally:
        conn.close()


def all_lists():
    """Every list as (id, name, unchecked count), by name. The LEFT JOIN keeps
    a list whose items are all checked, with a count of zero."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute("""
            SELECT l.id, l.name, COUNT(i.id) FROM lists l
            LEFT JOIN list_items i ON i.list_id = l.id AND i.checked = 0
            GROUP BY l.id ORDER BY l.name
        """).fetchall()
    finally:
        conn.close()


def add_list_item(list_id, text, now=None):
    """Add text to a list. Returns (item_id, added): added is False when the
    same text is already on the list unchecked, and item_id is that row.

    Only unchecked rows count as already there. Eggs bought last week is
    history, and needing eggs again is a new row."""
    now = now or datetime.now()
    conn = sqlite3.connect(DB_PATH)
    try:
        existing = conn.execute(
            "SELECT id FROM list_items "
            "WHERE list_id = ? AND checked = 0 AND lower(text) = lower(?)",
            (list_id, text)).fetchone()
        if existing:
            return existing[0], False
        cursor = conn.execute(
            "INSERT INTO list_items (list_id, text, created_at) VALUES (?, ?, ?)",
            (list_id, text, now.isoformat()))
        # The running tool call's change record commits with the item, or
        # neither does. It lists the new row, so "undo that" can take the item
        # off again (task_changes.record_rows).
        task_changes.record_rows(conn, [("list_items", {"id": cursor.lastrowid}, None)])
        conn.commit()
        return cursor.lastrowid, True
    finally:
        conn.close()


def list_items(list_id, include_checked=False):
    """A list's items as (id, text, checked, checked_at, created_at).

    Unchecked first, oldest first, which is the order they were added. Checked
    ones after, most recently bought first. ORDER BY checked puts the zeros
    first, and checked_at is NULL on every unchecked row, so it only sorts the
    checked ones."""
    where = "list_id = ?" if include_checked else "list_id = ? AND checked = 0"
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            f"SELECT id, text, checked, checked_at, created_at FROM list_items "
            f"WHERE {where} ORDER BY checked, checked_at DESC, id",
            (list_id,)).fetchall()
    finally:
        conn.close()


def unchecked_items_matching(list_id, words):
    """Unchecked items matching words, as (id, text), by the rule in
    _exact_first. list_id None searches every list, for "check off eggs" when
    no list was named."""
    where = "checked = 0 AND text LIKE ?"
    params = [f"%{words.strip()}%"]
    if list_id is not None:
        where += " AND list_id = ?"
        params.append(list_id)
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            f"SELECT id, text FROM list_items WHERE {where} ORDER BY id",
            params).fetchall()
    finally:
        conn.close()
    return _exact_first(rows, words)


def get_list_item(item_id):
    """(id, text, checked, list name) of one list item, or None."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT i.id, i.text, i.checked, l.name FROM list_items i JOIN lists l ON l.id = i.list_id "
            "WHERE i.id = ?", (item_id,)).fetchone()
    finally:
        conn.close()


def list_item_exists(item_id):
    """Whether an item with this id exists, checked or not."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute("SELECT 1 FROM list_items WHERE id = ?",
                            (item_id,)).fetchone() is not None
    finally:
        conn.close()


def uncheck_list_item(item_id):
    """Put a checked item back on the list, by id: checked to 0 and checked_at
    cleared. Unchecking an item that is already unchecked changes nothing and
    still counts. False only when there is no item with that id."""
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.execute(
            "UPDATE list_items SET checked = 0, checked_at = NULL WHERE id = ?",
            (item_id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def check_list_item(item_id, now=None):
    """Check one item off, by id. The row stays, with when it was checked.
    False when there is no unchecked item with that id."""
    now = now or datetime.now()
    conn = sqlite3.connect(DB_PATH)
    try:
        before = task_changes.snapshot(conn, "list_items", {"id": item_id})
        cursor = conn.execute(
            "UPDATE list_items SET checked = 1, checked_at = ? "
            "WHERE id = ? AND checked = 0",
            (now.isoformat(), item_id))
        if cursor.rowcount > 0:
            # With the row's before image, so an undo puts the item back.
            task_changes.record_rows(conn, [("list_items", {"id": item_id}, before)])
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


# ── Push devices ──

def save_push_device(token, environment, device_name=None):
    """Remember a phone's APNs token, or wake one that was marked dead.

    Upsert on the token, so the app can call this on every launch. Apple says a
    token can change, never that it will not, and the launch call is how a new
    one reaches this table."""
    now = datetime.now().isoformat()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("""
            INSERT INTO push_devices (token, environment, device_name, registered_at, last_seen_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(token) DO UPDATE SET
                environment = excluded.environment,
                device_name = excluded.device_name,
                active = 1,
                last_seen_at = excluded.last_seen_at,
                last_failure = NULL
        """, (token, environment, device_name, now, now))
        conn.commit()
    finally:
        conn.close()


def active_push_devices():
    """(token, environment) for every phone that should get a push."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT token, environment FROM push_devices WHERE active = 1 ORDER BY id"
        ).fetchall()
    finally:
        conn.close()


def deactivate_push_device(token, reason):
    """Stop sending to a token APNs refused, and keep why.

    Kept rather than deleted so a phone that only needs to register again
    comes back as the same row, and so the reason is on hand when a push that
    should have arrived did not."""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            "UPDATE push_devices SET active = 0, last_failure = ? WHERE token = ?",
            (reason, token))
        conn.commit()
    finally:
        conn.close()


def remove_push_device(token):
    """Forget a token outright. A phone that signs out asks for this, so a
    handset that is no longer his stops receiving what Nova says."""
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.execute("DELETE FROM push_devices WHERE token = ?", (token,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


# ── Health ──

def save_health_sync(days, workouts, hours=()):
    """Store one sync from the app: dicts for days (day, steps, active_kcal,
    weight_lb), workouts (id, kind, started_at, minutes, distance_mi, kcal) and
    hours (start, steps), each hour replacing the stored hour whole.

    One transaction, so a sync that fails halfway leaves the last whole one in
    place and not a week with some days new and some old."""
    now = datetime.now().isoformat()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executemany(
            "INSERT OR REPLACE INTO health_days (day, steps, active_kcal, weight_lb, synced_at) "
            "VALUES (:day, :steps, :active_kcal, :weight_lb, :synced_at)",
            [{**d, "synced_at": now} for d in days])
        conn.executemany(
            "INSERT OR REPLACE INTO health_workouts "
            "(id, kind, started_at, minutes, distance_mi, kcal, synced_at) "
            "VALUES (:id, :kind, :started_at, :minutes, :distance_mi, :kcal, :synced_at)",
            [{**w, "synced_at": now} for w in workouts])
        conn.executemany(
            "INSERT OR REPLACE INTO health_hours (start, steps, synced_at) "
            "VALUES (:start, :steps, :synced_at)",
            [{**h, "synced_at": now} for h in hours])
        conn.commit()
    finally:
        conn.close()


def health_days_since(day):
    """Rows from this ISO date on, oldest first, as dicts."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT day, steps, active_kcal, weight_lb FROM health_days "
            "WHERE day >= ? ORDER BY day", (day,))]
    finally:
        conn.close()


def health_workouts_since(started_iso):
    """Workouts from this local time on, newest first, as dicts."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT id, kind, started_at, minutes, distance_mi, kcal FROM health_workouts "
            "WHERE started_at >= ? ORDER BY started_at DESC", (started_iso,))]
    finally:
        conn.close()


def health_steps_between(start_iso, end_iso):
    """Steps in the hourly buckets starting from start_iso up to end_iso, or None
    when no hourly data covers the span (an app from before Nov 21 2026)."""
    conn = sqlite3.connect(DB_PATH)
    try:
        count, total = conn.execute(
            "SELECT COUNT(*), SUM(steps) FROM health_hours WHERE start >= ? AND start <= ?",
            (start_iso, end_iso)).fetchone()
        return total if count else None
    finally:
        conn.close()


def last_health_sync():
    """When the app last sent anything, as an ISO string, or None if never."""
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute(
            "SELECT MAX(t) FROM (SELECT MAX(synced_at) AS t FROM health_days "
            "UNION ALL SELECT MAX(synced_at) FROM health_workouts)").fetchone()
        return row[0]
    finally:
        conn.close()


# ── Phone presence ──

def log_phone_presence(state, at):
    """One crossing: state is 'home' or 'away', at the phone's own ISO time."""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            "INSERT INTO phone_presence (state, at, received_at) VALUES (?, ?, ?)",
            (state, at, datetime.now().isoformat()))
        conn.commit()
    finally:
        conn.close()


def latest_phone_presence():
    """(state, at) of the most recent crossing by the phone's clock, or None.

    By `at`, not by arrival: a crossing iOS held back can reach the Pi after a
    newer one, and the newer one is still the truth."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT state, at FROM phone_presence ORDER BY at DESC, id DESC LIMIT 1").fetchone()
    finally:
        conn.close()


# ── Planned tasks ──
# The nightly review's view of the tasks table: dates, statuses and must dos,
# added by migration 41. Rows come back as dicts because the review reads a
# dozen columns, and positions would be the bug waiting in every caller.

_TASK_COLUMNS = ("id, text, recurrence, status, scheduled_for, must_do, notes, source, "
                 "assignment_id, topic_id, calendar_event_id, created_at, updated_at, due_date, "
                 "minutes, short_title, start_date, weekdays, track_id, track_role, "
                 "schedule, category, intensity")


def _task_dict(row, done_on=None):
    task = dict(row)
    task["must_do"] = bool(task["must_do"])
    if task["recurrence"] is not None:
        # A daily task's status column stays pending forever; whether it is done
        # is whether it has a completion on the day asked about.
        task["status"] = "done" if done_on else "pending"
    return task


def _task_row(conn, task_id):
    return conn.execute(
        f"SELECT {_TASK_COLUMNS}, archived_at FROM tasks WHERE id = ?",
        (task_id,)).fetchone()


def get_task(task_id):
    """One task as a dict, archived or not, or None."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        row = _task_row(conn, task_id)
        return dict(row) if row else None


def apply_task_completion(task_id, *, complete, now, today, expected_day, log=None, assignment=None):
    """Apply an API action and read its result under one writer transaction.
    The write and its change row commit together; log, a dict, receives the
    change id under "change_id" (None when nothing changed, as on a repeat).
    assignment is the one a row showed; for a track task a fresh completion
    needs the current assignment to exist and to match it, else
    "assignment_changed" (checked in this transaction, so nothing slips between)."""
    feeds = {}
    if complete:
        # A followed playlist's feed is read here, outside the writer
        # transaction; inside it the episode is checked against this snapshot.
        import tracks
        feeds = tracks.prefetch_feeds(task_id)
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            # Acquire the writer slot before checking active status or completions.
            # An archive or competing action cannot slip between validation and mutation.
            conn.execute("BEGIN IMMEDIATE")
            task = _task_row(conn, task_id)
            if task is None or task["archived_at"] is not None:
                return "inactive", None
            if expected_day is not None and expected_day != today:
                return "day_changed", None
            if task["recurrence"] is not None and pauses.paused_on(conn, dict(task), today) is not None:
                # Computed from the pause's dates. Complete, reopen and skip all
                # refuse on a paused day (409 paused), PATCH and DELETE still work.
                return "paused", task
            if task["track_id"] is not None and (conn.execute(
                    "SELECT kind FROM tracks WHERE id = ?", (task["track_id"],)).fetchone() or ("",))[0] == "metric":
                # A metric task (daily steps) checks itself from Oura; it is
                # neither completed nor reopened by hand (Amendment 1).
                return "metric", task
            if task["recurrence"] is not None and task["start_date"] and task["start_date"] > today:
                return ("not_started" if complete else "not_done"), task
            if (task["recurrence"] is not None and conn.execute(
                    "SELECT 1 FROM task_skips WHERE task_id = ? AND date = ?",
                    (task_id, today)).fetchone()):
                # A skipped day is not due, so it can be neither done nor reopened.
                return ("skipped" if complete else "not_done"), task
            if complete:
                if task["recurrence"] is None and task["status"] == "done":
                    # Already done: a repeat is a no-op, with no new change and no new timestamp.
                    return "ok", task
                done_today = conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                                          (task_id, today)).fetchone() is not None
                if (not done_today and task["recurrence"] is not None and conn.execute(
                        "SELECT 1 FROM task_completions WHERE task_id = ? AND completed_on = ?",
                        (task_id, today)).fetchone()):
                    # A weekly item already done late today, for its missed day:
                    # a repeat is a no-op, as for any item done today.
                    return "ok", task
                # The day a completion counts for: today, or for a weekly item
                # carried from a missed day, that day (Amendment 2). A per week
                # item that isn't shown today still counts when he says it.
                due_day = today
                if task["recurrence"] is not None and not done_today:
                    found = schedules.presence(conn, dict(task), today, today)
                    if found.shown:
                        due_day = found.due_day
                    elif not found.hidden_ok:
                        return "not_today", task
                current = None
                if task["track_id"] is not None:
                    import tracks
                    current = tracks.assignment_in(conn, dict(task), due_day, feeds)
                    if (assignment is not None and assignment != current) or (not done_today and current is None):
                        return "assignment_changed", task
                change = task_changes.Change(conn, "task_complete", f"marking {task['text']} done")
            else:
                change = task_changes.Change(conn, "task_reopen", f"reopening {task['text']}")
                reopen_day = today
                if task["recurrence"] is not None and not conn.execute(
                        "SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                        (task_id, today)).fetchone():
                    # A weekly item done late was recorded on its missed day.
                    reopen_day = schedules.late_completion_day(conn, dict(task), today) or today
            change.track("tasks", {"id": task_id})
            if complete:
                change.track("task_completions", {"task_id": task_id, "date": due_day})
                fresh = not conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                                         (task_id, due_day)).fetchone()
                _record_task_completion(conn, task_id, due_day, now, completed_on=today)
                if fresh and task["track_id"] is not None:
                    # The track advances inside this same change (migration 053),
                    # so reopen and undo reverse the completion and the advance together.
                    import tracks
                    note = tracks.on_complete(conn, change, dict(task), due_day, assignment=current, feeds=feeds)
                    if log is not None and note:
                        log["track_note"] = note
            elif task["recurrence"] is not None and task["track_id"] is not None and (
                    reversed_as := _reverse_track_day(conn, change, task, reopen_day)) is not None:
                if reversed_as == "changed_since":
                    return "changed_since", task
            elif task["recurrence"] is not None:
                change.track("task_completions", {"task_id": task_id, "date": reopen_day})
                if not _delete_task_completion(conn, task_id, reopen_day):
                    return "not_done", task
            else:
                if task["status"] != "done":
                    return "not_done", task
                change.track_where("task_completions", "task_id", task_id)
                _set_task_status(conn, task_id, "pending", now)
            change_id = change.commit(task_clock())
            if log is not None:
                log["change_id"] = change_id
            return "ok", _task_row(conn, task_id)


def _reverse_track_day(conn, change, task, day):
    """Reopen of a track task: the exact reversal of that day's completion
    change (tracks.reverse_completion). None when no completion change is
    held for the day, and the plain reopen runs instead."""
    if not conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                        (task["id"], day)).fetchone():
        return None
    import tracks
    return tracks.reverse_completion(conn, change, dict(task), day)


def _shape_track_rows(tasks, day):
    """Track tasks titled for the day and hidden when they have nothing to
    show (tracks.shape_rows). A database without migration 053 has none."""
    if not any(task.get("track_id") for task in tasks):
        return tasks
    import tracks
    return tracks.shape_rows(tasks, day)


def tasks_for_day(day, today=None):
    """Every active task that belongs to `day`, in the order added: one time
    tasks dated that day whatever their status, and daily tasks with status
    done when they have a completion on it.

    When `day` is today (the 4am day), pending one time tasks dated earlier are
    included too, because they are still on today's list (tasks_today shows
    them) and the review has to ask about them. Undated ones are the backlog
    and are not (since migration 44).

    And on any day, an undated or earlier task that was settled that day stays
    in that day's list: done (a completion dated that day), or skipped or moved
    (updated on that 4am day). Without it, marking an undated task done made it
    vanish from today, and the closing summary counted only what was left."""
    today = today or task_day()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(f"""
            SELECT {_TASK_COLUMNS},
                   EXISTS (SELECT 1 FROM task_completions c
                           WHERE c.task_id = tasks.id
                             -- Done on that day: on its own day, or a weekly item
                             -- carried there and done late (Amendment 2). A late
                             -- completion never counts on the missed day.
                             AND ((c.date = :day AND (c.completed_on IS NULL OR c.completed_on = :day))
                                  OR c.completed_on = :day)) AS done_on
            FROM tasks
            WHERE archived_at IS NULL
              AND (recurrence IS NULL OR start_date IS NULL OR start_date <= :day)
              AND NOT (recurrence IS NOT NULL AND EXISTS (
                       SELECT 1 FROM task_skips s WHERE s.task_id = tasks.id AND s.date = :day))
              AND (recurrence IS NOT NULL
                   OR scheduled_for = :day
                   OR (:day = :today AND status = 'pending'
                       AND scheduled_for IS NOT NULL AND scheduled_for < :day)
                   OR ((scheduled_for IS NULL OR scheduled_for < :day)
                       AND ((status = 'done' AND EXISTS (
                                SELECT 1 FROM task_completions c
                                WHERE c.task_id = tasks.id AND c.date = :day))
                            OR (status IN ('skipped', 'moved')
                                AND date(updated_at, :shift) = :day))))
            ORDER BY id
        """, {"day": day, "today": today,
              "shift": f"-{DAY_STARTS_AT_HOUR} hours"}).fetchall()
        tasks = []
        for row in rows:
            task = dict(row)
            done_on = task.pop("done_on")
            # A repeating item is on the day's list by schedules.presence: its
            # days, its pause, a missed weekly day inside the grace, its week.
            if task["recurrence"] is not None and _presence_of(conn, task, day, today) is None:
                continue
            tasks.append(_task_dict(task, done_on))
    finally:
        conn.close()
    return _shape_track_rows(tasks, day)


def upcoming_daily_tasks(today):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(f"""
            SELECT {_TASK_COLUMNS} FROM tasks
            WHERE archived_at IS NULL AND recurrence = 'daily' AND start_date > ?
            ORDER BY start_date, id
        """, (today,))
        return [_task_dict(row) for row in rows]


def tasks_between(first_day, last_day):
    """One time tasks dated first_day through last_day inclusive, not moved
    away, ordered by date then id. Daily tasks are left out: they are the same
    every day and would bury what is actually planned."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(f"""
            SELECT {_TASK_COLUMNS} FROM tasks
            WHERE archived_at IS NULL AND recurrence IS NULL
              AND status != 'moved'
              AND scheduled_for BETWEEN ? AND ?
            ORDER BY scheduled_for, id
        """, (first_day, last_day)).fetchall()
    finally:
        conn.close()
    return [_task_dict(row) for row in rows]


def must_do_counts(days):
    """{day: how many must dos it holds} for each day asked about. A moved row
    no longer holds its slot; its copy holds one on the new day."""
    days = list(days)
    counts = {day: 0 for day in days}
    if not days:
        return counts
    marks = ",".join("?" for _ in days)
    conn = sqlite3.connect(DB_PATH)
    try:
        for day, count in conn.execute(f"""
            SELECT scheduled_for, COUNT(*) FROM tasks
            WHERE archived_at IS NULL AND must_do = 1 AND status != 'moved'
              AND scheduled_for IN ({marks})
            GROUP BY scheduled_for
        """, days):
            counts[day] = count
    finally:
        conn.close()
    return counts


def add_planned_tasks(tasks, now=None):
    """Insert dated one time tasks in one transaction and return their ids.

    Each task is a dict with text, scheduled_for, must_do and notes, and
    optionally due_date and minutes. All or
    nothing, so a plan the review confirmed is never half saved."""
    stamp = (now or datetime.now()).isoformat()
    conn = sqlite3.connect(DB_PATH)
    try:
        ids = []
        with conn:
            for task in tasks:
                cursor = conn.execute(
                    "INSERT INTO tasks (text, recurrence, created_at, scheduled_for, "
                    "must_do, notes, updated_at, due_date, minutes) "
                    "VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?)",
                    (task["text"], stamp, task["scheduled_for"], int(bool(task.get("must_do"))),
                     task.get("notes"), stamp, task.get("due_date"), task.get("minutes")))
                ids.append(cursor.lastrowid)
        return ids
    finally:
        conn.close()


def task_completed_on(task_id, day):
    """Whether the task has a completion dated `day`."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                            (task_id, day)).fetchone() is not None
    finally:
        conn.close()


def _delete_task_completion(conn, task_id, day):
    cursor = conn.execute("DELETE FROM task_completions WHERE task_id = ? AND date = ?",
                          (task_id, day))
    return cursor.rowcount > 0


def remove_task_completion(task_id, day):
    """Delete the completion dated `day` (a daily task's tick for that day).
    False when there was none."""
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        return _delete_task_completion(conn, task_id, day)


def _set_task_status(conn, task_id, status, now):
    cursor = conn.execute(
        "UPDATE tasks SET status = ?, updated_at = ? "
        "WHERE id = ? AND recurrence IS NULL AND archived_at IS NULL",
        (status, now.isoformat(), task_id))
    if cursor.rowcount and status == "pending":
        conn.execute("DELETE FROM task_completions WHERE task_id = ?", (task_id,))
    return cursor.rowcount > 0


def set_task_status(task_id, status, now=None):
    """Set a one time task to skipped or pending. done goes through
    complete_task, so the completion row voice reads is written too, and moved
    goes through move_task, which makes the copy.

    Back to pending also deletes its completion rows: tasks_today treats any
    completion of a one time task as done, and the two must not disagree.
    False when there is no active one time task with that id."""
    if status not in ("skipped", "pending"):
        raise ValueError(f"set_task_status takes skipped or pending, not {status!r}")
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        return _set_task_status(conn, task_id, status, now or datetime.now())


def move_task(task_id, new_day, now=None):
    """Mark a one time task moved and insert its copy on new_day, pending, in
    one transaction. Returns the copy's id, or None when there is no active one
    time task with that id.

    The copy keeps the title, notes, must do flag, source and links, so a
    Canvas assignment moved to Thursday is still that assignment. Not the
    calendar event: that block is for the old day and stays with the old row."""
    stamp = (now or datetime.now()).isoformat()
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            moved = conn.execute(
                # Only pending or skipped: moving a done task would bring
                # finished work back as pending on the new day.
                "UPDATE tasks SET status = 'moved', updated_at = ? "
                "WHERE id = ? AND recurrence IS NULL AND archived_at IS NULL "
                "AND status IN ('pending', 'skipped')",
                (stamp, task_id))
            if not moved.rowcount:
                return None
            cursor = conn.execute("""
                INSERT INTO tasks (text, recurrence, created_at, notes, scheduled_for,
                                   status, must_do, source, assignment_id, topic_id,
                                   updated_at, due_date, minutes, short_title)
                SELECT text, NULL, ?, notes, ?, 'pending', must_do, source,
                       assignment_id, topic_id, ?, due_date, minutes, short_title
                FROM tasks WHERE id = ?
            """, (stamp, new_day, stamp, task_id))
            return cursor.lastrowid
    finally:
        conn.close()


def set_task_calendar_event(task_id, event_id, now=None):
    """Remember the calendar block made for a task. Only fills an empty slot,
    so a task can never point at two blocks; False if it already had one."""
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE tasks SET calendar_event_id = ?, updated_at = ? "
                "WHERE id = ? AND calendar_event_id IS NULL",
                (event_id, (now or datetime.now()).isoformat(), task_id))
        return cursor.rowcount > 0
    finally:
        conn.close()


def clear_task_calendar_event(task_id, now=None):
    """Forget a task's calendar block, because the event is gone from Google
    (he deleted it) or was removed on purpose. Without this a deleted block
    kept refusing a new booking, since the task still pointed at it."""
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE tasks SET calendar_event_id = NULL, updated_at = ? WHERE id = ?",
                ((now or datetime.now()).isoformat(), task_id))
        return cursor.rowcount > 0
    finally:
        conn.close()


def backlog_tasks():
    """The backlog: active one time tasks with no scheduled day that are still
    pending, oldest first. Not on today's list and not on any day's plan."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(f"""
            SELECT {_TASK_COLUMNS} FROM tasks
            WHERE archived_at IS NULL AND recurrence IS NULL
              AND status = 'pending' AND scheduled_for IS NULL
            ORDER BY id
        """).fetchall()
    finally:
        conn.close()
    return [_task_dict(row) for row in rows]


def unschedule_task(task_id, now=None, log=None, block=None):
    """Back to the backlog: no day, not a must do, no block remembered. The
    caller removes the block from Google first, so the change row's task
    images have no block id. False
    when there is no active pending one time task with that id.

    block, what the caller captured of the removed calendar block, is kept with
    the change so an undo can put the block back (task_changes.EXTERNAL_RECORDS)."""
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            row = conn.execute("SELECT text FROM tasks WHERE id = ?", (task_id,)).fetchone()
            change = task_changes.Change(conn, "task_backlog",
                                         f"moving {row[0] if row else 'a task'} to the backlog")
            change.track("tasks", {"id": task_id})
            if block:
                change.note("calendar_block", {"task_id": task_id}, block)
            cursor = conn.execute(
                "UPDATE tasks SET scheduled_for = NULL, must_do = 0, calendar_event_id = NULL, "
                "updated_at = ? WHERE id = ? AND recurrence IS NULL AND archived_at IS NULL "
                "AND status = 'pending'",
                ((now or datetime.now()).isoformat(), task_id))
            change_id = change.commit(task_clock()) if cursor.rowcount else None
        if log is not None:
            log["change_id"] = change_id
        return cursor.rowcount > 0
    finally:
        conn.close()


def save_day_plan(day, items, now=None):
    """Make a day's plan real in one transaction: each item is a dict with
    text, must_do, and optionally task_id and minutes. An item with a task_id
    puts that existing task on the day (a backlog item leaves the backlog);
    one without is inserted. Returns the task ids in order. All or nothing, so
    a confirmed plan is never half saved."""
    stamp = (now or datetime.now()).isoformat()
    conn = sqlite3.connect(DB_PATH)
    try:
        ids = []
        with conn:
            for item in items:
                must = int(bool(item.get("must_do")))
                if item.get("task_id"):
                    conn.execute(
                        "UPDATE tasks SET scheduled_for = ?, must_do = ?, "
                        "minutes = COALESCE(?, minutes), short_title = COALESCE(?, short_title), "
                        "updated_at = ? WHERE id = ?",
                        (day, must, item.get("minutes"), item.get("short_title"), stamp,
                         item["task_id"]))
                    ids.append(item["task_id"])
                else:
                    cursor = conn.execute(
                        "INSERT INTO tasks (text, recurrence, created_at, scheduled_for, "
                        "must_do, minutes, updated_at, short_title) "
                        "VALUES (?, NULL, ?, ?, ?, ?, ?, ?)",
                        (item["text"], stamp, day, must, item.get("minutes"), stamp,
                         item.get("short_title")))
                    ids.append(cursor.lastrowid)
        return ids
    finally:
        conn.close()


def topic_info(topic_id):
    """(topic name, source material folder) for a study plan task's topic, or
    None. The topics table arrives in Phase 2, so this reads it only if it
    exists and takes the columns it finds (name or title; source_material,
    source_path or folder), never failing a booking over a missing one."""
    if not topic_id:
        return None
    conn = sqlite3.connect(DB_PATH)
    try:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(topics)")]
        if not columns:
            return None
        name = next((c for c in ("name", "title") if c in columns), None)
        path = next((c for c in ("source_material", "source_path", "folder") if c in columns), None)
        wanted = ", ".join(c for c in (name, path) if c)
        if not wanted:
            return None
        row = conn.execute(f"SELECT {wanted} FROM topics WHERE id = ?", (topic_id,)).fetchone()
        if row is None:
            return None
        values = iter(row)
        return (next(values) if name else None, next(values) if path else None)
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def moved_destination(task):
    """The day a moved task's copy is on, or None. move_task inserts the copy
    in the same transaction with the old row's updated_at as its created_at,
    so that pair finds it without another column."""
    if task["status"] != "moved" or not task.get("updated_at"):
        return None
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute(
            "SELECT scheduled_for FROM tasks WHERE id > ? AND text = ? AND created_at = ? "
            "ORDER BY id LIMIT 1", (task["id"], task["text"], task["updated_at"])).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def session_plan(session_id):
    """The saved proposal of a session as a dict, or None."""
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute("SELECT plan FROM sessions WHERE id = ?", (session_id,)).fetchone()
    finally:
        conn.close()
    return json.loads(row[0]) if row and row[0] else None


def set_session_plan(session_id, plan):
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            conn.execute("UPDATE sessions SET plan = ? WHERE id = ?",
                         (json.dumps(plan), session_id))
    finally:
        conn.close()


# ── Club events he attends ──

def add_attending(calendar_id, series_id, title, now=None):
    """Mark a club event or series as one he attends. False when it already was."""
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO calendar_attending (calendar_id, series_id, title, "
                "created_at) VALUES (?, ?, ?, ?)",
                (calendar_id, series_id, title, (now or datetime.now()).isoformat()))
        return cursor.rowcount > 0
    finally:
        conn.close()


def attending_set():
    """{(calendar id, series id)} of everything he attends."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return {(c, s) for c, s in conn.execute(
            "SELECT calendar_id, series_id FROM calendar_attending")}
    finally:
        conn.close()


def attending_rows():
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute("SELECT id, calendar_id, series_id, title, created_at "
                            "FROM calendar_attending ORDER BY id").fetchall()
    finally:
        conn.close()


def drop_attending(attending_id):
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            return conn.execute("DELETE FROM calendar_attending WHERE id = ?",
                                (attending_id,)).rowcount > 0
    finally:
        conn.close()


# ── Sessions ──
# A session is a chat with its own purpose, prompt and tools (session_types.py),
# run by sessions.py. Messages are stored whole, as the API's content blocks.

_SESSION_COLUMNS = ("id, type, status, title, for_day, model, created_at, opened_at, "
                    "last_message_at, closed_at, summary, push_sent_at, reminder_sent_at, "
                    "closed_by, plan")


def _insert_session_messages(conn, session_id, messages, stamp):
    for message in messages:
        conn.execute(
            "INSERT INTO session_messages (session_id, role, content, model, input_tokens, "
            "output_tokens, cache_read_tokens, cache_write_tokens, ms, created_at, author) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, message["role"], json.dumps(message["content"]),
             message.get("model"), message.get("input_tokens"), message.get("output_tokens"),
             message.get("cache_read_tokens"), message.get("cache_write_tokens"),
             message.get("ms"), stamp, message.get("author", "model")))
    if messages:
        conn.execute("UPDATE sessions SET last_message_at = ? WHERE id = ?",
                     (stamp, session_id))


def create_session(session_type, for_day, model, opening=None, now=None, plan=None):
    """Insert a session, and its opening message when there is one, in one
    transaction. Returns the new id, or None when UNIQUE (type, for_day)
    refused it because that day already has one; the caller fetches that one.

    opening is a list of content blocks, stored as the first assistant row. It
    is a code authored message, so its author is 'code'. plan is the proposal
    saved with it, a dict stored as JSON."""
    stamp = (now or datetime.now()).isoformat()
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            cursor = conn.execute(
                "INSERT INTO sessions (type, for_day, model, created_at, plan) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_type, for_day, model, stamp,
                 json.dumps(plan) if plan is not None else None))
            session_id = cursor.lastrowid
            if opening:
                _insert_session_messages(
                    conn, session_id,
                    [{"role": "assistant", "content": opening, "author": "code"}], stamp)
        return session_id
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def get_session(session_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(f"SELECT {_SESSION_COLUMNS} FROM sessions WHERE id = ?",
                           (session_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def session_for_day(session_type, for_day):
    """The one session of a once a day type for that day, or None."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(f"SELECT {_SESSION_COLUMNS} FROM sessions "
                           "WHERE type = ? AND for_day = ?",
                           (session_type, for_day)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_sessions(status="open", types=None):
    """Sessions with that status ('all' for every one), newest activity first:
    the last message, or the creation time for one with none. types, when
    given, narrows it to those session types."""
    where, params = [], []
    if status != "all":
        where.append("status = ?")
        params.append(status)
    if types is not None:
        types = list(types)
        if not types:
            return []
        where.append(f"type IN ({','.join('?' for _ in types)})")
        params += types
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            f"SELECT {_SESSION_COLUMNS} FROM sessions {clause} "
            "ORDER BY COALESCE(last_message_at, created_at) DESC, id DESC", params).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def mark_session_opened(session_id, now=None):
    """Set opened_at the first time only. True when this call set it."""
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE sessions SET opened_at = ? WHERE id = ? AND opened_at IS NULL",
                ((now or datetime.now()).isoformat(), session_id))
        return cursor.rowcount > 0
    finally:
        conn.close()


def mark_session_pushed(session_id, which, now=None):
    """Record that the first push ('push') or the reminder ('reminder') went."""
    column = {"push": "push_sent_at", "reminder": "reminder_sent_at"}[which]
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            conn.execute(f"UPDATE sessions SET {column} = ? WHERE id = ?",
                         ((now or datetime.now()).isoformat(), session_id))
    finally:
        conn.close()


def add_session_messages(session_id, messages, now=None):
    """Append messages to a session in one transaction and move its
    last_message_at. Each is a dict: role, content (a list of content blocks),
    and on assistant rows model, the token counts and ms.

    One transaction so an assistant tool call and the user row holding its
    result are stored together or not at all. A tool call stored without its
    result would make every later request for that session fail."""
    stamp = (now or datetime.now()).isoformat()
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            _insert_session_messages(conn, session_id, messages, stamp)
    finally:
        conn.close()


def session_messages(session_id):
    """Every message of a session in order, content parsed back into blocks."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, role, content, model, input_tokens, output_tokens, cache_read_tokens, "
            "cache_write_tokens, ms, created_at, author FROM session_messages "
            "WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
    finally:
        conn.close()
    messages = []
    for row in rows:
        message = dict(row)
        message["content"] = json.loads(message["content"])
        messages.append(message)
    return messages


def session_has_user_message(session_id):
    """Whether he ever wrote in it. The opening is an assistant row and the
    line that leads it to the API is never stored, so any user row is his (or
    a tool result, which only follows something he wrote)."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT 1 FROM session_messages WHERE session_id = ? AND role = 'user' LIMIT 1",
            (session_id,)).fetchone() is not None
    finally:
        conn.close()


def finish_session(session_id, status, summary=None, now=None, closed_by=None):
    """Settle an open session as closed (with its summary) or missed. Only an
    open one changes, so a close racing the timer settles it once. closed_at is
    when it was settled, for a missed one too. True when this call settled it."""
    if status not in ("closed", "missed"):
        raise ValueError(f"a session finishes closed or missed, not {status!r}")
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE sessions SET status = ?, summary = ?, closed_at = ?, closed_by = ? "
                "WHERE id = ? AND status = 'open'",
                (status, summary, (now or datetime.now()).isoformat(), closed_by, session_id))
        return cursor.rowcount > 0
    finally:
        conn.close()


def record_summary_usage(session_id, model, input_tokens, output_tokens):
    """The close summary call's usage, kept on the session for its cost."""
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            conn.execute(
                "UPDATE sessions SET summary_model = ?, summary_input_tokens = ?, "
                "summary_output_tokens = ? WHERE id = ?",
                (model, input_tokens, output_tokens, session_id))
    finally:
        conn.close()


def session_metrics_rows(session_type, first_day=None):
    """One row per scheduled session of a type, oldest first, with what the
    metrics need: how it ended, every token it spent by model, and the must dos
    planned for the day after it.

    Must dos are counted on for_day + 1, the day the review plans. A must do
    later moved counts as planned and not done on that day; its copy counts on
    the day it moved to, which is the truth about each day's plan."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        sessions = conn.execute(
            "SELECT * FROM sessions WHERE type = ? AND for_day IS NOT NULL "
            "AND (? IS NULL OR for_day >= ?) ORDER BY for_day",
            (session_type, first_day, first_day)).fetchall()
        out = []
        for s in sessions:
            usage = conn.execute(
                "SELECT model, SUM(input_tokens), SUM(output_tokens), "
                "SUM(cache_read_tokens), SUM(cache_write_tokens), COUNT(*) "
                "FROM session_messages WHERE session_id = ? AND role = 'assistant' "
                "GROUP BY model", (s["id"],)).fetchall()
            wrote = conn.execute(
                "SELECT COUNT(*) FROM session_messages WHERE session_id = ? AND role = 'user' "
                "AND content NOT LIKE '%\"tool_result\"%'", (s["id"],)).fetchone()[0]
            next_day = (datetime.fromisoformat(s["for_day"]) + timedelta(days=1)).date().isoformat()
            planned, done = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(status = 'done'), 0) FROM tasks "
                "WHERE must_do = 1 AND recurrence IS NULL AND archived_at IS NULL "
                "AND scheduled_for = ?", (next_day,)).fetchone()
            out.append({"session": dict(s), "user_messages": wrote,
                        "usage": [tuple(u) for u in usage],
                        "must_dos_day": next_day,
                        "must_dos_planned": planned, "must_dos_done": done})
        return out
    finally:
        conn.close()


def last_session_summary(session_type, before_day):
    """The summary of the latest closed session of a type for a day before
    before_day, as (for_day, summary), or None."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT for_day, summary FROM sessions WHERE type = ? AND status = 'closed' "
            "AND summary IS NOT NULL AND for_day < ? ORDER BY for_day DESC LIMIT 1",
            (session_type, before_day)).fetchone()
    finally:
        conn.close()


# ── Quick capture ──

def add_capture_key(name, key_hash, now=None):
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            return conn.execute(
                "INSERT INTO capture_keys (name, key_hash, created_at) VALUES (?, ?, ?)",
                (name, key_hash, (now or datetime.now()).isoformat())).lastrowid
    finally:
        conn.close()


def capture_key_id(key_hash, now=None):
    """The id of the active key with this hash, marking it used, or None."""
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            row = conn.execute(
                "SELECT id FROM capture_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (key_hash,)).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE capture_keys SET last_used_at = ? WHERE id = ?",
                         ((now or datetime.now()).isoformat(), row[0]))
            return row[0]
    finally:
        conn.close()


def capture_keys():
    """Every key as (id, name, created_at, last_used_at, revoked_at), never the hash."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return conn.execute(
            "SELECT id, name, created_at, last_used_at, revoked_at FROM capture_keys "
            "ORDER BY id").fetchall()
    finally:
        conn.close()


def revoke_capture_key(key_id, now=None):
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            return conn.execute(
                "UPDATE capture_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                ((now or datetime.now()).isoformat(), key_id)).rowcount > 0
    finally:
        conn.close()


def log_capture(key_id, source, text, kind, message, list_name=None, ref_id=None, now=None):
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            conn.execute(
                "INSERT INTO capture_log (created_at, key_id, source, text, kind, "
                "list_name, ref_id, message) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ((now or datetime.now()).isoformat(), key_id, source, text, kind,
                 list_name, ref_id, message))
    finally:
        conn.close()
