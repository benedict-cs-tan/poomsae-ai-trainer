# Coaching feedback in words: measurement, rule, biomechanical reason, cue (my tip format).
# The LLM never judges anything. It gets the mistakes the checks found (with their numbers), the
# presentation pointers and my approved cues (cues.yaml), and for each finding writes one sentence
# to the athlete and picks a cue. The biomechanical reason is not written by the LLM: code picks it
# from my principles (biomechanics.yaml) by the words in the finding, and copies it as written.
# Code then checks every tip: each number in it must appear in the finding it is about, and the cue
# must be one of my approved cues, word for word (or left empty). A tip that fails is dropped.
# Technique only: no injury or medical advice.
# The model runs on my own laptop (gpt-oss 20B, open source, through Ollama), so there is no API cost
# per upload and the athlete's results never leave the computer. It is a mixture-of-experts model:
# 21B parameters, about 3.6B used per word, 13 GB in memory. On my Nov 19 findings it took 69 s once
# loaded, against 90 s for Qwen3 30B-A3B (19.5 GB), and its tips matched my rules more closely.
import json
import os
import re
import urllib.error
import urllib.request
import yaml

MODEL = "gpt-oss:20b"
KEEP_LOADED = "1h"      # Ollama unloads a model after 5 idle minutes; loading it again takes about 5 minutes
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
SYSTEM = """You are a taekwondo poomsae coach giving short feedback after watching a performance.
You get findings a video tool measured, already in plain words.
Rules:
- Write one tip per finding you are given, and only about that finding. Do not add mistakes of your own.
- Talk like a coach: plain words, what happened and what to do instead. Name the move.
- Use no numbers except ones already in the finding.
- "tip": one or two plain sentences on what was measured and what to change. Technique only.
  No injury, pain or medical advice. Do not explain the biomechanics: that is added separately.
- "cue": copy one approved cue exactly, word for word, if one fits this finding. Otherwise leave it empty.
- Speak to the athlete as "you". Short sentences. No em dashes."""
SCHEMA = {
    "type": "object",
    "properties": {"tips": {"type": "array", "items": {
        "type": "object",
        "properties": {"finding": {"type": "integer"}, "tip": {"type": "string"}, "cue": {"type": "string"}},
        "required": ["finding", "tip", "cue"], "additionalProperties": False}}},
    "required": ["tips"], "additionalProperties": False,
}
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def how_much(torso_lengths):
    """A coach's word for an amount: under 0.15 torso lengths (about 7 cm) is slight."""
    return "slightly" if torso_lengths < 0.15 else "clearly" if torso_lengths < 0.35 else "well"


def about_seconds(s):
    if s < 0.75:
        return "about half a second"
    s = round(s * 2) / 2
    return f"about {s:g} second" + ("" if s == 1 else "s")


# What each check measured, in the words a coach would use. The tool reports in torso lengths and
# degrees, which is right for the replay and the report, but no coach talks like that.
# A function returns None for a value that cannot be real (a tracking glitch), so it is not coached.
PLAIN = [
    (r"hand (above|below) (.+?) by ([\d.]+) torso lengths", lambda m: f"hand finished {how_much(float(m[3]))} {m[1]} {m[2]}"),
    (r"elbow ([\d.]+) torso lengths (above|below) the solar plexus", lambda m: f"elbow finished {how_much(float(m[1]))} {m[2]} solar plexus height"),
    (r"supporting foot moved ([\d.]+) torso lengths", lambda m: None if float(m[1]) > 1.2 else
        f"supporting foot {'shifted a little' if float(m[1]) < 0.3 else 'slid' if float(m[1]) < 0.7 else 'slid a long way'} during the kick"),
    (r"(left|right) toes turned out ([\d.]+) torso lengths", lambda m: f"{m[1]} foot turned out" + (" a lot" if float(m[2]) > 0.4 else "")),
    (r"head (-?[\d.]+) torso lengths above the hips", lambda m: "head dropped to hip level or below" if float(m[1]) <= 0 else "head stayed only just above the hips"),
    (r"first kick (-?[\d.]+) torso lengths from the standing knee", lambda m: "setup kick stayed below knee height"),
    (r"kick (-?[\d.]+) torso lengths from the nose", lambda m: "high kick stayed below face height"),
    (r"strike ([\d.]+) s after landing", lambda m: f"the strike came {about_seconds(float(m[1]))} after the foot landed"),
    (r"hands settled ([\d.]+) s (after|before) the stance", lambda m: f"hands stopped moving {about_seconds(float(m[1]))} {m[2]} the feet landed in the stance (a timing problem, not a height problem)"),
    (r"more bent knee (\d+) deg in walking stance", lambda m: "knees bent in walking stance"),
    (r"back knee (\d+) deg", lambda m: "back knee bent instead of straight"),
    (r"arc hand arm at (\d+) deg during the kick", lambda m: "the arm from your arc hand strike stayed straight out during the front kick instead of pulling back"),
    (r"straightest elbow (\d+) deg", lambda m: "elbows locked straight during the slow strike"),
    (r"elbow (\d+) deg", lambda m: "arm not fully straight"),
    (r"upper body leaning (\d+) deg", lambda m: "upper body leaned"),
    (r"loudest sound", lambda m: "kihap could not be heard"),
    (r"slow strike took ([\d.]+) s", lambda m: f"slow strike took {about_seconds(float(m[1]))} (about 8 counts expected)"),
    (r"stopped for ([\d.]+) s", lambda m: f"stopped for {about_seconds(float(m[1]))}"),
    (r"^height [\d.]+ \(elite", lambda m: "high kick lower than the elites"),
    (r"^hold [\d.]+ ?s", lambda m: "kick not held long enough at the top"),
    (r"^knee \d+ deg \(rule", lambda m: "knee not fully locked at the top of the kick"),
]


# Notes about the elite range (presentation feedback, no cost): which way I am off, in plain words.
# (pattern, words when above the elite range, words when below it)
ELITE = [
    (r"^(left|right) (knee|elbow|hip) ", "{0} {1} straighter than the elites", "{0} {1} more bent than the elites"),
    (r"^(left|right) shoulder ", "{0} arm raised higher than the elites", "{0} arm held lower than the elites"),
    (r"^trunk lean ", "upper body leans more than the elites", "upper body more upright than the elites"),
    (r"^stance ", "stance longer than the elites", "stance shorter than the elites"),
    (r"^time ", "slower than the elites", "quicker than the elites"),
    (r"^rechamber ", "rechamber looser than the elites", "rechamber tighter than the elites"),
    (r"^rhythm gap ", "longer gap between the two kicks than the elites", "shorter gap between the two kicks than the elites"),
    (r"^height ", "kick higher than the elites", "kick lower than the elites"),
    (r"^knee ", "knee more locked than the elites", "knee less locked than the elites"),
    (r"^hold ", "held longer than the elites", "held shorter than the elites"),
]


def plain_note(note):
    """One note from a step grade in plain words, for the screen: what was measured, without the rule.
    Keeps the deduction, like (-0.1). Falls back to the note itself if no wording fits."""
    cost = re.search(r"\(-[\d.]+\)", note)
    elite = re.search(r"([\d.]+)\s*(?:deg|s)?\s*\(elite ([\d.]+)-([\d.]+)\)", note)
    words = None
    if elite:
        value, lo, hi = (float(x) for x in elite.groups())
        for pattern, above, below in ELITE:
            m = re.search(pattern, note)
            if m:
                words = (above if value > hi else below).format(*m.groups())
                break
    else:
        # the screen shows only what happened: no rule, and no hint meant for the coaching model
        words = re.sub(r" \(a timing problem[^)]*\)", "", plain_words(note).split(" (should be:")[0]) or None
    if not words:
        words = re.sub(r" \(rule: [^)]*\)| \(-[\d.]+\)", "", note)
    return words + (f" {cost[0]}" if cost else "")


def plain_words(notes):
    """One step's measured notes (from the report) in a coach's words, with the rule kept."""
    out = []
    for note in notes.split("; "):
        rule = re.search(r"\(rule: ([^)]*)\)", note)
        for pattern, say in PLAIN:
            m = re.search(pattern, note)
            if m:
                words = say(m)
                if words:
                    out.append(words + (f" (should be: {rule[1]})" if rule else ""))
                break
    return "; ".join(dict.fromkeys(out))


def findings(report):
    """The accuracy mistakes and presentation pointers from render_replay's report, in plain words."""
    names = dict(re.findall(r"^\s+(\d+)\.\s+[\d.]+-\s*[\d.]+s\s+(.+)$", report, re.M))
    # accuracy mistakes (MISS) and my own coaching rules missed (BAD: no deduction, still worth coaching).
    # The same mistake on the same move (both right front kicks) becomes one finding, so it is coached once.
    same = {}
    for n, grade, notes in re.findall(r"^\s+step\s+(\d+): (MISS|BAD)\s+(.+)$", report, re.M):
        words = plain_words(notes)
        if words:
            same.setdefault((names.get(n, "step"), words), []).append(n)
    out = [f"Step{'s' if len(steps) > 1 else ''} {' and '.join(steps)} ({name}): {words}" for (name, words), steps in same.items()]
    for cat, kind, tip in re.findall(r"^\s+(speed and power|rhythm and tempo|expression of energy), (good|work on): (.+)$", report, re.M):
        if kind == "work on":
            out.append(f"Presentation, {cat}: {tip}")
    return out


def approved_cues(path=os.path.join(os.path.dirname(__file__), "..", "cues.yaml")):
    """Every cue in cues.yaml, as plain strings."""
    def walk(x):
        if isinstance(x, dict):
            return [c for v in x.values() for c in walk(v)]
        if isinstance(x, list):
            return [c for v in x for c in walk(v)]
        return [x]
    return walk(yaml.safe_load(open(path, encoding="utf-8")))


def reason_for(finding, path=os.path.join(os.path.dirname(__file__), "..", "biomechanics.yaml")):
    """My approved biomechanical reason for a finding, picked by the words in it, or "" if none fits
    (or if I have not approved the principles yet)."""
    book = yaml.safe_load(open(path, encoding="utf-8"))
    if not book.get("approved"):
        return ""
    text = finding.lower()
    return next((p["reason"] for p in book["principles"] if any(w in text for w in p["words"])), "")


def check(tip, found, cues):
    """Keep a tip only if its numbers all come from its finding and its cue is approved word for word."""
    if not 0 <= tip["finding"] < len(found):
        return False
    allowed = set(NUMBER.findall(found[tip["finding"]]))
    if tip["cue"]:
        if tip["cue"] not in cues:
            return False
        allowed |= set(NUMBER.findall(tip["cue"]))
    used = set(NUMBER.findall(tip["tip"]))
    flipped = any(a in found[tip["finding"]] and b in tip["tip"] for a, b in (("above", "below"), ("below", "above")))
    return used <= allowed and not flipped


def ask_local_model(system, user):
    """Send one request to the local model and return its reply (a JSON string that follows SCHEMA)."""
    think = "low" if MODEL.startswith("gpt-oss") else False      # gpt-oss always thinks a little; Qwen3 can stop
    body = {"model": MODEL, "stream": False, "think": think, "format": SCHEMA, "keep_alive": KEEP_LOADED,
            "options": {"temperature": 0.2, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["message"]["content"]


def load_model():
    """Load the model into memory ahead of time, so the first upload does not wait for it.
    Ollama starts with Windows, but only loads a model on its first request. Errors are ignored:
    if Ollama is not running, the coaching step says so later."""
    try:
        req = urllib.request.Request(OLLAMA + "/api/generate", data=json.dumps({"model": MODEL, "keep_alive": KEEP_LOADED}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=900).read()
    except (urllib.error.URLError, OSError):
        pass


def write_feedback(report, ask=ask_local_model):
    """Tips for one performance: [{"finding", "tip", "cue", "reason", "about"}], each checked.
    Returns (tips, note). If the local model is not running, tips is empty and note says why."""
    found = findings(report)
    if not found:
        return [], "No mistakes found, so there is nothing to coach."
    cues = approved_cues()
    user = ("Findings (numbered from 0):\n" + "\n".join(f"{i}. {f}" for i, f in enumerate(found))
            + "\n\nApproved cues:\n" + "\n".join(f"- {c}" for c in cues))
    try:
        tips = json.loads(ask(SYSTEM, user)).get("tips", [])
    except (urllib.error.URLError, OSError):
        return [], "Coaching text is off: start Ollama (the local model) to turn it on."
    except (json.JSONDecodeError, KeyError, TypeError):
        return [], "The local model's reply could not be read, so no coaching text this time."
    kept = [dict(t, about=found[t["finding"]], reason=reason_for(found[t["finding"]])) for t in tips if check(t, found, cues)]
    note = f"{len(tips) - len(kept)} tip(s) dropped: a number or cue did not match." if len(kept) < len(tips) else ""
    return kept, note
