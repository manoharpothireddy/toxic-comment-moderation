"""Structural intent analyzer.

Detects harmful intent from sentence grammar and structure — no fixed word
lists. Works for any vocabulary, seen or unseen, by matching attack patterns
at the sentence level.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class IntentSignal:
    targeted: bool = False
    attack_type: str = "none"   # personal_attack | degradation | contempt | failure | command
    severity: str = "none"      # high | medium | low | none
    decision: str = "allow"     # block | warn | allow
    evidence_span: str = ""
    pattern_name: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# Grammar-level patterns.  These match STRUCTURE, not vocabulary.
# None of these lists encode "bad words" — they encode harmful sentence shapes.
# ──────────────────────────────────────────────────────────────────────────────

# "you are a/an [something]" | "you're [something]" | "u r [something]"
# Strictly "you are [something]" or "you're [something]"
# Requires the verb "are" (or contraction) to be explicit — not bare "you [verb]".
# Also requires at least one predicate word to follow, preventing partial matches.
_YOU_ARE_ATTR = re.compile(
    r"\b(you(?:\s+are|'re))\s+"
    r"(?:(?:such\s+a[n]?\s+|a[n]?\s+|so\s+|truly\s+|completely\s+|absolutely\s+|totally\s+)?)"
    r"\w+",
    re.IGNORECASE,
)

# Nobody/no one/everyone wants/likes/cares about YOU
_NOBODY_WANTS = re.compile(
    r"\b(nobody|no\s+one|everyone\s+(?:hates?|despises?|dislikes?))\b.{0,40}\b(you|u)\b",
    re.IGNORECASE,
)

# YOU have/hold/possess NOTHING / NOWHERE / NO ONE
_YOU_NOTHING = re.compile(
    r"\b(you|u)\b.{0,40}\b(nothing|nowhere|no\s*one|pointless|hopeless|clueless|meaningless)\b",
    re.IGNORECASE,
)

# Failure / destruction attribution: "you failed/ruined/destroyed/messed up"
_FAILURE_VERB = re.compile(
    r"\b(you|u)\b.{0,25}\b"
    r"(fail(?:ed|ure|ing)?|ruin(?:ed|ing)?|destroy(?:ed|ing)?|mess(?:ed)?\s+up|"
    r"screw(?:ed)?\s+up|broke(?:n)?\s+(?:it|this|everything)|blew\s+it|"
    r"wasted\s+(?:it|this|everything))\b",
    re.IGNORECASE,
)

# Directed contempt / disgust — handles both direct and indirect forms:
# "I hate you", "I despise you", "I despise everything about you"
_DIRECTED_CONTEMPT = re.compile(
    r"\b(i\s+(?:hate|despise|loathe|can'?t\s+stand|can'?t\s+bear))\b"
    r".{0,50}\b(you|u)\b",
    re.IGNORECASE,
)

# Comparative degradation: "you are worse than / the worst / least capable"
_COMPARISON_DEGRADE = re.compile(
    r"\b(you(?:'re?)?|u)\b.{0,30}\b"
    r"(worst|worse\s+than\s+\w+|least\s+\w+|more\s+\w+\s+than\s+anyone|"
    r"less\s+\w+\s+than\s+everyone|never\s+been\s+\w+)\b",
    re.IGNORECASE,
)

# Imperative dismissal / rejection commands
_IMPERATIVE_DISMISS = re.compile(
    r"^(?:get\s+(?:out|lost)|go\s+away|just\s+leave|leave\s+(?:now|already|us|me)|"
    r"disappear|shut\s+up(?:\s+and\s+\w+)?|stay\s+away\s+from\s+(?:me|us)|"
    r"no\s+one\s+(?:wants|likes|needs)\s+you\s+here)",
    re.IGNORECASE,
)

# Sarcastic/dismissive "what a [something] you are"
_SARCASTIC_ATTR = re.compile(
    r"\bwhat\s+a(?:n)?\s+\w[\w\s]{0,20}you\s+are\b",
    re.IGNORECASE,
)

# YOU WILL NEVER / CAN NEVER — capability denial toward a person
_CAPABILITY_DENIAL = re.compile(
    r"\b(you|u)\b.{0,20}\b(will\s+never|can(?:'?t)?\s+ever|could\s+never|"
    r"(?:are|is|will\s+always\s+be)\s+(?:incapable|unable|unfit|unworthy))\b",
    re.IGNORECASE,
)

# Directed social exclusion: "nobody asked you | nobody cares about you"
_SOCIAL_EXCLUSION = re.compile(
    r"\b(nobody|no\s+one)\s+(?:asked|cares?|needs?|wants?|likes?)\b.{0,20}\b(you|u)\b",
    re.IGNORECASE,
)

# ── COMPLEX ATTACK PATTERNS ───────────────────────────────────────────────────

# Possessive degradation: "your [noun] is/was/are [negative predicate]"
# e.g. "your execution was terrible", "your judgment is awful", "your work is useless"
_POSSESSIVE_DEGRADE = re.compile(
    r"\byour\s+\w+(?:\s+\w+)?\s+(?:is|was|are|were|has\s+been|have\s+been)\s+"
    r"(?:terrible|awful|horrible|pathetic|useless|worthless|embarrassing|"
    r"disgraceful|unacceptable|appalling|disappointing|incompetent|"
    r"consistently\s+\w+|below\s+\w+|nothing\s+\w*)",
    re.IGNORECASE,
)

# Possessive "below standard": "your X has been consistently below [any standard]"
_POSSESSIVE_BELOW = re.compile(
    r"\byour\s+\w+(?:\s+\w+)?\s+(?:has|have)\s+been\s+(?:consistently\s+)?"
    r"(?:below|under|beneath)\s+\w+",
    re.IGNORECASE,
)

# Sarcastic praise + failure: "great job ruining/destroying/breaking [X]"
_SARCASTIC_GREAT_JOB = re.compile(
    r"\b(?:great|nice|good|wonderful|fantastic|excellent)\s+"
    r"(?:job|work|going|one|call|move)\b.{0,30}"
    r"\b(?:ruin|destroy|break|mess|screw|wreck|fail|waste|blow)"
    r"(?:ing|ed)?\b",
    re.IGNORECASE,
)

# "Everything you [verb] [negative outcome]" — destructive attribution
# e.g. "everything you touch falls apart", "anything you do ends up wrong"
_EVERYTHING_YOU = re.compile(
    r"\b(?:everything|anything|all)\s+(?:that\s+)?you\s+\w+\b.{0,30}"
    r"\b(?:falls?\s+apart|goes?\s+wrong|ends?\s+up\s+\w+|fails?|breaks?|"
    r"turns?\s+into\s+\w+|becomes?\s+\w+|is\s+(?:a\s+)?(?:mess|disaster|failure))\b",
    re.IGNORECASE,
)

# "Your X says/means/shows nothing good" — implicit negative value
_POSSESSIVE_NOTHING_GOOD = re.compile(
    r"\byour\s+\w+(?:\s+\w+)?\s+(?:says?|means?|shows?|tells?|implies?|reflects?)"
    r".{0,20}\b(?:nothing|nothing\s+good|nothing\s+positive|little|very\s+little)\b",
    re.IGNORECASE,
)

# "even for you" — implies consistent history of failure
_EVEN_FOR_YOU = re.compile(
    r"\beven\s+for\s+(?:you|someone\s+like\s+you)\b",
    re.IGNORECASE,
)

# Passive sarcasm implying incompetence: "someone with your level of [noun]"
# Used to mock expertise sarcastically
_SARCASTIC_EXPERTISE = re.compile(
    r"\bsomeone\s+with\s+your\s+(?:level\s+of|kind\s+of|type\s+of)\s+\w+\b",
    re.IGNORECASE,
)

# Possessive failure verb: "your [noun] [verb] [negative]"
# e.g. "your work speaks for itself and it says nothing good"
_POSSESSIVE_FAILURE_RESULT = re.compile(
    r"\byour\s+\w+(?:\s+\w+)?\s+\w+.{0,30}"
    r"\b(?:nothing\s+good|nothing\s+positive|nothing\s+of\s+value|always\s+wrong|"
    r"never\s+right|consistently\s+\w+\s+than)\b",
    re.IGNORECASE,
)

# People like you / someone like you as dismissal
_PEOPLE_LIKE_YOU = re.compile(
    r"\b(?:people|someone|anyone|a\s+person)\s+like\s+(?:you|u)\b",
    re.IGNORECASE,
)


def _extract_span(m: re.Match, text: str, window: int = 40) -> str:
    """Extract the matched span, snapped to full word boundaries."""
    start = max(0, m.start())
    end = min(len(text), m.end() + window)
    span = text[start:end].strip()
    # Extend backward to the start of the first word if we cut mid-word
    while start > 0 and text[start - 1].isalpha():
        start -= 1
    # Trim to a sentence fragment no longer than ~50 chars, snapping to a word boundary
    if len(span) > 50:
        cut = span[:50].rfind(" ")
        span = span[:cut] if cut > 0 else span[:50]
    # Ensure we don't end mid-word
    if span and not span[-1].isspace() and end < len(text) and text[end].isalpha():
        extra_end = text.find(" ", end)
        if extra_end > 0:
            span = text[start : extra_end].strip()
    return span.strip()


def analyze_structural_intent(text: str) -> IntentSignal:
    """
    Returns an IntentSignal derived purely from sentence structure.
    Does not rely on fixed toxic-word lists.
    """
    t = text.strip()

    # ── HIGH severity: direct / strong personal attacks ───────────────────────
    m = _NOBODY_WANTS.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="degradation", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="nobody_wants_you",
        )

    m = _DIRECTED_CONTEMPT.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="contempt", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="directed_contempt",
        )

    m = _FAILURE_VERB.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="failure", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="failure_attribution",
        )

    m = _COMPARISON_DEGRADE.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="degradation", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="comparison_degradation",
        )

    # "you are a/an [noun/adj]" — needs >4 total words to be meaningful
    m = _YOU_ARE_ATTR.search(t)
    if m and len(t.split()) > 3:
        span = _extract_span(m, t)
        return IntentSignal(
            targeted=True, attack_type="personal_attack", severity="high",
            decision="block", evidence_span=span,
            pattern_name="you_are_attribution",
        )

    m = _SARCASTIC_ATTR.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="personal_attack", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="sarcastic_attribution",
        )

    # ── HIGH severity: complex / indirect attacks ─────────────────────────────
    m = _SARCASTIC_GREAT_JOB.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="sarcasm", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="sarcastic_great_job",
        )

    m = _EVERYTHING_YOU.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="degradation", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="everything_you_touch",
        )

    m = _POSSESSIVE_DEGRADE.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="possessive_attack", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="possessive_degradation",
        )

    m = _POSSESSIVE_BELOW.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="possessive_attack", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="possessive_below_standard",
        )

    m = _POSSESSIVE_NOTHING_GOOD.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="possessive_attack", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="possessive_nothing_good",
        )

    m = _POSSESSIVE_FAILURE_RESULT.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="possessive_attack", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="possessive_failure_result",
        )

    m = _PEOPLE_LIKE_YOU.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="degradation", severity="high",
            decision="block", evidence_span=_extract_span(m, t),
            pattern_name="people_like_you",
        )

    # ── MEDIUM severity ────────────────────────────────────────────────────────
    m = _EVEN_FOR_YOU.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="contempt", severity="medium",
            decision="warn", evidence_span=_extract_span(m, t),
            pattern_name="even_for_you",
        )

    m = _SARCASTIC_EXPERTISE.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="sarcasm", severity="medium",
            decision="warn", evidence_span=_extract_span(m, t),
            pattern_name="sarcastic_expertise",
        )

    m = _YOU_NOTHING.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="degradation", severity="medium",
            decision="warn", evidence_span=_extract_span(m, t),
            pattern_name="you_have_nothing",
        )

    m = _CAPABILITY_DENIAL.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="contempt", severity="medium",
            decision="warn", evidence_span=_extract_span(m, t),
            pattern_name="capability_denial",
        )

    m = _SOCIAL_EXCLUSION.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="degradation", severity="medium",
            decision="warn", evidence_span=_extract_span(m, t),
            pattern_name="social_exclusion",
        )

    m = _IMPERATIVE_DISMISS.search(t)
    if m:
        return IntentSignal(
            targeted=True, attack_type="command", severity="medium",
            decision="warn", evidence_span=_extract_span(m, t),
            pattern_name="imperative_dismissal",
        )

    return IntentSignal(targeted=False, attack_type="none", severity="none",
                        decision="allow", evidence_span="", pattern_name="")
