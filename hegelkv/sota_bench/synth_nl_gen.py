"""Procedural English revision histories. No benchmark records are used.

Only the ChatML envelope and tokenization conventions are shared with the
reader. All sentence templates, topics and possible values are split-local.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations, product
import random
from typing import Iterator

from .datasets import _HISTORY_CHAT, _encode, _encode_spans
from .open_domain_policy import parse_public_units


# At 64 tokens per page, 17 eligible pages plus one sink and a 512-token
# local window require a prefix of at least 1,664 tokens.
SMOKE_SESSIONS = (6, 14)
CACHE_SESSIONS = (36, 44)


@dataclass(frozen=True)
class SynthNLEpisode:
    """Gold indices refer to positions in the unfiltered public unit sequence.

    An unchanged fact uses current role ID 0. A reaffirmation can be the
    latest mention but never writes a new version. Supersession edges join
    consecutive distinct versions regardless of how the question was asked.
    Page IDs are physical remote pages. Page zero is the fixed sink.
    """

    episode_id: str
    split: str
    domain: str
    role: str
    role_id: int
    is_update: bool
    n_updates: int
    hard_neg_types: tuple[str, ...]
    prefix_ids: list[int]
    question_ids: list[int]
    unit_spans: list[tuple[int, int]]
    unit_session_idx: list[int]
    unit_can_write: list[bool]
    unit_page_weights: list[dict[int, float]]
    latest_unit_idx: int
    prev_unit_idx: int
    init_unit_idx: int
    stale_unit_mask: list[bool]
    superseded_unit_indices: list[int]
    latest_pages: list[int]
    stale_pages: list[int]
    init_pages: list[int]
    prev_pages: list[int]
    target_value: str
    stale_values: list[str]
    is_overwrite_unit: list[bool]
    supersede_pairs: list[tuple[int, int]]
    hard_negative_mask: list[bool]
    target_pages: list[int]
    n_pages: int
    eligible_page_ids: list[int]


# Each entry pairs two confusable subjects and gives both the same slot
# vocabulary. Five distinct choices leave room for three changes and a foil.
DOMAINS = {
    "train": {
        "appliances": (("hall washer", "hall dryer"), {
            "cycle length": ("24 minutes", "37 minutes", "49 minutes", "65 minutes", "78 minutes"),
            "program": ("gentle", "rapid", "eco", "cotton", "heavy duty")}),
        "garden beds": (("east bed", "east planter"), {
            "main crop": ("red chard", "leeks", "baby kale", "peas", "snap beans"),
            "mulch": ("pea straw", "pine bark", "leaf mold", "wood chips", "rice hulls")}),
        "transit passes": (("bus pass", "bus day pass"), {
            "fare zone": ("inner ring", "outer ring", "west loop", "riverbank", "north loop"),
            "reload amount": ("14 dollars", "22 dollars", "36 dollars", "42 dollars", "51 dollars")}),
        "study schedules": (("math review", "math seminar"), {
            "start time": ("07:20", "09:10", "12:35", "15:50", "18:45"),
            "study topic": ("algebra", "calculus", "logic", "geometry", "probability")}),
        "hobby clubs": (("paper club", "paper guild"), {
            "meeting site": ("the atrium", "the loft", "the annex", "the hall", "the lounge"),
            "group size": ("6 people", "9 people", "12 people", "15 people", "21 people")}),
        "kitchen stock": (("tea tin", "tea caddy"), {
            "tea blend": ("mint", "jasmine", "ginger", "oolong", "rooibos"),
            "shelf": ("top left", "top right", "middle left", "bottom left", "bottom right")}),
        "workouts": (("park run", "park walk"), {
            "distance": ("2 miles", "3 miles", "4 miles", "5 miles", "7 miles"),
            "warmup": ("lunges", "high knees", "leg swings", "ankle rolls", "side steps")}),
        "pantry plans": (("fruit box", "fruit bag"), {
            "delivery fee": ("4 dollars", "7 dollars", "9 dollars", "11 dollars", "13 dollars"),
            "main fruit": ("pears", "oranges", "plums", "apples", "kiwis")}),
    },
    "val": {
        "workshop tools": (("hand drill", "hand driver"), {
            "bit size": ("3 mm", "5 mm", "6 mm", "8 mm", "9 mm"),
            "storage spot": ("bin nine", "bay two", "rack four", "tray six", "shelf five")}),
        "music practice": (("flute study", "flute solo"), {
            "tempo": ("63 bpm", "76 bpm", "88 bpm", "104 bpm", "116 bpm"),
            "key": ("d minor", "a major", "g major", "e minor", "f major")}),
        "aquariums": (("reef tank", "reef cube"), {
            "water volume": ("22 liters", "35 liters", "57 liters", "84 liters", "96 liters"),
            "base layer": ("fine sand", "gravel", "shell grit", "coral chips", "coarse sand")}),
        "local errands": (("shop run", "shop pickup"), {
            "first stop": ("the bakery", "the dairy", "the grocer", "the mill", "the kiosk"),
            "spending cap": ("18 euros", "27 euros", "43 euros", "64 euros", "82 euros")}),
    },
    "test": {
        "camp gear": (("ridge tent", "ridge tarp"), {
            "fabric": ("nylon", "cotton duck", "polyester", "silk", "canvas"),
            "pole count": ("two poles", "three poles", "four poles", "five poles", "six poles")}),
        "photo kits": (("field lens", "field zoom"), {
            "filter size": ("46 mm", "52 mm", "58 mm", "67 mm", "77 mm"),
            "case color": ("sand brown", "teal", "navy", "ruby red", "moss green")}),
        "game leagues": (("dice league", "dice ladder"), {
            "round limit": ("8 turns", "10 turns", "14 turns", "17 turns", "20 turns"),
            "tie breaker": ("a rematch", "a coin toss", "a die roll", "bonus points", "play time")}),
        "bike upkeep": (("road bike", "road tandem"), {
            "tire pressure": ("54 psi", "61 psi", "73 psi", "79 psi", "86 psi"),
            "chain lube": ("wet oil", "dry wax", "hot wax", "drip wax", "ceramic oil")}),
    },
}

# {s} is a slot, {x} a subject and {v} a value. Plain statements are also
# sampled for revisions and repetitions, and change verbs occur in foils.
TEMPLATES = {
    "train": {
        "state": ("The {s} for my {x} is {v}.", "For my {x}, I picked {v} as the {s}.",
                  "My {x} has a {s} of {v}."),
        "revise": ("I changed the {s} for my {x} to {v}.", "My {x} now has a {s} of {v}.",
                   "I chose {v} as the {s} for my {x}."),
        "repeat": ("The {s} for my {x} is still {v}.", "I kept the {s} for my {x} at {v}."),
        "current": ("What is the {s} for my {x}?", "Remind me of the {s} for my {x}.",
                    "Which {s} did I settle on for my {x}?", "What is my {x}'s {s} now?"),
        "previous": ("What was the {s} for my {x} just before the last switch?",
                     "Which {s} did my {x} have one change ago?"),
        "initial": ("What {s} did my {x} start with?", "What was the original {s} for my {x}?"),
        "compare_first": ("List the first and latest {s} for my {x}.",
                          "How does the {s} of my {x} compare with the original one?"),
        "compare_prev": ("Give me the previous and current {s} for my {x}.",
                         "What was the {s} of my {x} before and after the latest switch?"),
        "reply": ("Thanks for the detail.", "That helps me follow your plans.", "Got it."),
        "followup": ("How did you decide on that? I'd be interested to know what worked well for you.",
                     "I can put together a short summary of your notes whenever you're ready to review them.",
                     "It sounds as though you've put some thought into this. How has it been working out?"),
        "chatter": ("I have a blank sketchbook. Can you suggest some scenes to draw?",
                    "I want to try short pencil studies. Give me a list of outdoor scenes.",
                    "I feel like drawing people today. What could I use for inspiration?",
                    "I need more ideas for my sketchbook. What could I draw in ink?",
                    "My pencil set arrived. Can you suggest some compositions to practice?",
                    "My drawing class needs ideas. What are some simple scenes we can sketch?"),
        "where": ("At the pier", "Beside the footpath", "Along the wall", "Near a bench",
                  "In the square", "By the bridge", "Close to the stream", "Under a willow"),
        "who": ("a baker", "an old friend", "a traveler", "a child", "a musician", "a sculptor"),
        "what": ("studies a faded map in the breeze", "leans down to tie a loose shoelace",
                 "opens a small blue parasol", "tosses crumbs to the hungry birds",
                 "holds a folded coat over one arm", "waves at a passing cyclist"),
    },
    "val": {
        "state": ("I chose {v} for the {s} of my {x}.", "For my {x} the {s} is {v}."),
        "revise": ("The new {s} of my {x} is {v}.", "I set the {s} of my {x} to {v}."),
        "repeat": ("I left the {s} of my {x} at {v}.", "My {x} still has a {s} of {v}."),
        "current": ("Can you recall my {x}'s {s}?", "What {s} have I chosen for my {x}?",
                    "Where did I land on the {s} for my {x}?"),
        "previous": ("What was my {x}'s {s} immediately before this one?",
                     "What {s} did I replace most recently for my {x}?"),
        "initial": ("Which {s} did I mention first for my {x}?", "What was my {x}'s {s} at first?"),
        "compare_first": ("Give the original and present {s} of my {x}.",
                          "What was the {s} of my {x} at the outset and what is it today?"),
        "compare_prev": ("List my {x}'s prior {s} alongside the latest one.",
                         "Which {s} did my {x} just have and what replaced it?"),
        "reply": ("I'll keep that in mind.", "Thanks for letting me know.", "All right."),
        "followup": ("What led you to that choice? Sometimes the reason is worth keeping in your notes too.",
                     "You can come back to this conversation when you want a reminder of the details.",
                     "Do you have any other details to add while we're on the subject?"),
        "chatter": ("I am drafting a story. Could you give me some opening lines?",
                    "Our group writes flash fiction. Please suggest a few first lines.",
                    "I have a free afternoon to write. How could I begin a mystery?",
                    "My writing partner needs inspiration. Give me some examples of story openings.",
                    "I want to practice short fiction. Could you offer a few lines to get me going?",
                    "My notebook is ready. Can you propose some story starters?"),
        "where": ("In the fog", "On a warm evening", "Before sunrise", "During a break",
                  "After the rain", "At dawn", "On a windy morning", "After supper"),
        "who": ("a carpenter", "a visitor", "a teacher", "a tailor", "a stranger", "a poet"),
        "what": ("discovers a letter under a loose brick", "follows a white cat down a lane",
                 "traces a set of muddy footprints", "hears a tap at the kitchen window",
                 "hurries up the steps to the station", "spots a shadow in the distance"),
    },
    "test": {
        "state": ("My pick for the {s} of my {x} is {v}.", "I went with {v} for my {x}'s {s}."),
        "revise": ("I switched my {x}'s {s} to {v}.", "For the {s} of my {x} I now use {v}."),
        "repeat": ("My {x}'s {s} remains {v}.", "I stuck with {v} for my {x}'s {s}."),
        "current": ("Tell me my {x}'s {s}.", "What {s} am I using for my {x}?",
                    "What did I finally pick as the {s} for my {x}?"),
        "previous": ("What {s} came right before the present one for my {x}?",
                     "Which {s} for my {x} did I just move away from?"),
        "initial": ("How did I first set the {s} for my {x}?", "Recall the earliest {s} of my {x}."),
        "compare_first": ("What {s} did my {x} have at first and what does it have now?",
                          "Show my {x}'s earliest and most recent {s}."),
        "compare_prev": ("Compare my {x}'s {s} with the one it had one step back.",
                         "What did I switch the {s} of my {x} from and to last time?"),
        "reply": ("I appreciate the context.", "Thanks for telling me.", "Understood."),
        "followup": ("Is there anything else you'd like to remember about how you came to that decision?",
                     "If you need a hand organizing these details later, I can help you make a checklist.",
                     "It can be useful to have these things written down. How is it going so far?"),
        "chatter": ("I enjoy pantomime. Could you list a few actions to act out?",
                    "Our drama class needs warmups. Suggest some silent acting prompts.",
                    "I joined a theater group. Can you suggest a few scenes for solo performances?",
                    "I'm working on my gestures. List some everyday activities I could mime.",
                    "I have a friend coming over to practice. What could we try acting out?",
                    "I have a rehearsal later. What are some short scenes to mime?"),
        "where": ("Inside a cafe", "In a waiting room", "Outside a library", "At a bus stop",
                  "Inside a museum", "In a courtyard", "By a fountain", "On a balcony"),
        "who": ("a guest", "a nurse", "a dancer", "a painter", "a singer", "an actor"),
        "what": ("tries to balance a stack of books", "unrolls a large sheet of paper",
                 "searches a pocket for a lost key", "peels an orange in one long strip",
                 "struggles to close a heavy suitcase", "tries to catch a falling hat"),
    },
}

FORBIDDEN_SENTINELS = (
    "LongMemEval", "NoLiMa", "knowledge-update", "haystack_session_ids", "needle_set",
    "[UPDATE]", "Vault", "Project X",
)
_ROLES = ("current", "previous", "initial", "compare", "non_update")
_MIX = ("current",) * 10 + ("previous",) * 3 + ("initial",) * 2 + ("compare",) * 3 + ("non_update",) * 2
_NEGATIVES = ("reaffirm", "diff_attr", "lookalike")


def split_pools(split: str) -> dict[str, set[str]]:
    """Expose the independent procedural vocabularies for offline audits."""
    domains = DOMAINS[split]
    return {
        "domains": set(domains),
        "topics": {x for subjects, _ in domains.values() for x in subjects},
        "slots": {s for _, slots in domains.values() for s in slots},
        "values": {v for _, slots in domains.values() for vs in slots.values() for v in vs},
        "templates": {t for group in TEMPLATES[split].values() for t in group},
    }


def assert_disjoint_splits() -> None:
    """Check the entire source pools, including unused draws, without opening any data files."""
    pools = {split: split_pools(split) for split in ("train", "val", "test")}
    seen = {}
    for split, groups in pools.items():
        seen[split] = {x.casefold() for group in groups.values() for x in group}
        for sentinel in FORBIDDEN_SENTINELS:
            if any(sentinel.casefold() in s for s in seen[split]):
                raise AssertionError(f"Forbidden text in {split} pool: {sentinel}")
    for a, b in combinations(pools, 2):
        overlap = seen[a] & seen[b]
        if overlap:
            raise AssertionError(f"Shared text in {a} and {b}: {sorted(overlap)}")


def _stamp(date):
    day = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[date.weekday()]
    return f"{date:%Y/%m/%d} ({day}) {date:%H:%M}"


def _render(tokenizer, rng, templates, turns, query, page_size, local_window, max_seq_len,
            min_sessions):
    """Encode header, sessions and question separately, as in the chat packer."""
    now = datetime(2020, 1, 1) + timedelta(days=rng.randrange(1100), minutes=rng.randrange(1440))
    header = _encode(tokenizer, _HISTORY_CHAT)
    parts, markers, chatter = [], [], []
    prompts = []
    scenes = list(product(templates["where"], templates["who"], templates["what"]))
    deck = []

    def scene():
        if not deck:
            deck.extend(rng.sample(scenes, len(scenes)))
        place, person, action = deck.pop()
        if rng.randrange(2):
            return f"{person.capitalize()} {action} {place.lower()}."
        return f"{place}, {person} {action}."

    for i, events in enumerate(turns):
        text = f"[Session {_stamp(now)}]\nUser: "
        now += timedelta(days=rng.randint(1, 13), minutes=rng.randrange(1440))
        if events:
            rng.shuffle(events)
            spans = []
            for _, sentence in events:
                spans.append((len(text), len(text) + len(sentence)))
                text += sentence + " "
            text = text.rstrip() + "\nAssistant: " + rng.choice(templates["reply"])
            if max_seq_len >= 1536:
                text += " " + rng.choice(templates["followup"])
            text += "\n\n"
            ids, bounds = _encode_spans(tokenizer, text, spans)
            markers.extend((i, kind, lo, hi) for (kind, _), (lo, hi) in zip(events, bounds))
        else:
            if not prompts:
                prompts.extend(templates["chatter"])
                rng.shuffle(prompts)
            text += prompts.pop() + "\nAssistant: " + scene()
            chatter.append((i, text))
            ids = _encode(tokenizer, text + "\n\n")
        parts.append(ids)

    question = _encode(tokenizer, f"\nQuestion (as of {_stamp(now)}): {query}\n"
                       "Provide only the concise, most up-to-date answer.<|im_end|>\n"
                       "<|im_start|>assistant\n")
    remaining = max_seq_len - len(header) - sum(map(len, parts)) - len(question)
    # Prefer dropping complete optional conversations to clipping any turn.
    # Keep the final conversation and all labeled facts at their original keys.
    dropped = 0
    while remaining < 0 and len(chatter) > 1 and len(parts) - dropped > min_sessions:
        i, _ = chatter.pop(0)
        remaining += len(parts[i])
        parts[i] = []
        dropped += 1
    if remaining < 0:
        raise ValueError("max_seq_len cannot hold the required sessions and question")

    # Reserve a conversational tail after the last fact, so even short
    # training examples have remote targets. Never cut through a sentence.
    latest = max(i for i, kind, _, _ in markers if kind in ("initial", "update", "reaffirm"))
    tail = [(i, t) for i, t in chatter if i > latest]
    target = local_window + page_size + rng.randrange(page_size)
    tail_size = sum(len(parts[i]) for i, _ in tail)
    while tail and tail_size < target and remaining > 0:
        j = rng.randrange(len(tail))
        i, text = tail[j]
        text += " " + scene()
        ids = _encode(tokenizer, text + "\n\n")
        added = len(ids) - len(parts[i])
        if added > remaining:
            break
        parts[i] = ids
        tail[j] = i, text
        tail_size += added
        remaining -= added

    prefix, starts = header, []
    for ids in parts:
        starts.append(len(prefix))
        prefix.extend(ids)
    bounds = [(kind, starts[i] + lo, starts[i] + hi) for i, kind, lo, hi in markers]
    return prefix, question, bounds


def _episode(tokenizer, rng, split, index, seed, role, domain, min_sessions, max_sessions,
             page_size, local_window, max_seq_len):
    templates = TEMPLATES[split]
    n = rng.randint(min_sessions, max_sessions)
    topics, slots = DOMAINS[split][domain]
    topic, foil = rng.sample(topics, 2)
    slot, other = rng.sample(list(slots), 2)
    changes = 0 if role == "non_update" else rng.randint(1, min(3, n - 2))
    values = rng.sample(slots[slot], changes + 2)
    foil_value = values.pop()
    turns = [[] for _ in range(n)]

    def add(i, kind, x, s, v, style):
        choices = templates[style]
        if style != "state":
            choices += templates["state"]
        turns[i].append((kind, rng.choice(choices).format(x=x, s=s, v=v)))

    # Keep version order causal while varying the number and position of
    # distractors. The last session is always available for irrelevant text.
    # Estimate how many ordinary sessions can precede the reserved tail.
    timeline = max(1, (max_seq_len - local_window - 128) // 80)
    limit = max(changes + 1, min(timeline, n - rng.randint(2, 6)))
    positions = sorted(rng.sample(range(limit), changes + 1))
    add(positions[0], "initial", topic, slot, values[0], "state")
    for i, value in zip(positions[1:], values[1:]):
        add(i, "update", topic, slot, value, "revise")
    if positions[-1] < n - 2 and rng.random() < .6:
        add(positions[-1] + 1, "reaffirm", topic, slot, values[-1], "repeat")
    add(rng.randrange(n - 1), "diff_attr", topic, other, rng.choice(slots[other]), "revise")
    add(rng.randrange(n - 1), "lookalike", foil, slot, foil_value, "revise")

    question_kind = "current" if not changes else role
    if role == "compare":
        question_kind = rng.choice(("compare_first", "compare_prev"))
    query = rng.choice(templates[question_kind]).format(x=topic, s=slot)
    prefix, question, bounds = _render(tokenizer, rng, templates, turns, query, page_size,
                                       local_window, max_seq_len, min_sessions)
    remote = max(0, len(prefix) - local_window) // page_size
    eligible = list(range(1, remote))
    units = parse_public_units(tokenizer, prefix, page_size, remote, eligible)
    labels = [""] * len(units)
    for kind, lo, hi in bounds:
        matches = [j for j, unit in enumerate(units) if unit.lo < hi and unit.hi > lo]
        if len(matches) != 1 or labels[matches[0]] or not units[matches[0]].can_write:
            raise ValueError(f"Ambiguous or unwritable {kind} at tokens {lo}..{hi}")
        labels[matches[0]] = kind

    versions = [i for i, kind in enumerate(labels) if kind in ("initial", "update")]
    latest = max(i for i, kind in enumerate(labels) if kind in ("initial", "update", "reaffirm"))
    initial = versions[0] if changes else -1
    previous = versions[-2] if changes else -1
    superseded = versions[:-1]
    stale = set(superseded) if role == "current" else set()

    def pages(indices):
        return sorted({p for i in indices if i >= 0 for p in units[i].page_weights})

    targets, answer = [latest], values[-1]
    if role == "previous":
        targets, answer = [previous], values[-2]
    elif role == "initial":
        targets, answer = [initial], values[0]
    elif role == "compare":
        first = question_kind == "compare_first"
        targets = [initial if first else previous, latest]
        answer = f"{values[0] if first else values[-2]} and {values[-1]}"
    negatives = tuple(kind for kind in _NEGATIVES if kind in labels)
    return SynthNLEpisode(
        episode_id=f"nl-{split}-{seed}-{index:07d}", split=split, domain=domain, role=role,
        role_id=_ROLES.index(role) if changes else 0, is_update=bool(changes), n_updates=changes,
        hard_neg_types=negatives if changes else negatives + ("non_update",),
        prefix_ids=prefix, question_ids=question, unit_spans=[(u.lo, u.hi) for u in units],
        unit_session_idx=[u.session_idx for u in units], unit_can_write=[u.can_write for u in units],
        unit_page_weights=[u.page_weights for u in units], latest_unit_idx=latest,
        prev_unit_idx=previous, init_unit_idx=initial,
        stale_unit_mask=[i in stale for i in range(len(units))],
        superseded_unit_indices=superseded, latest_pages=pages([latest]), stale_pages=pages(stale),
        init_pages=pages([initial]), prev_pages=pages([previous]),
        target_value=answer, stale_values=values[:-1],
        is_overwrite_unit=[kind == "update" for kind in labels],
        supersede_pairs=list(zip(versions, versions[1:])),
        hard_negative_mask=[kind in _NEGATIVES for kind in labels], target_pages=pages(targets),
        n_pages=remote, eligible_page_ids=eligible,
    )


def iter_synth_episodes(tokenizer, split: str, n_episodes: int, *, seed: int = 1,
                        page_size: int = 64, local_window: int = 512,
                        min_sessions: int = SMOKE_SESSIONS[0], max_sessions: int = SMOKE_SESSIONS[1],
                        max_seq_len: int = 4096) -> Iterator[SynthNLEpisode]:
    """Stream shuffled blocks of twenty with short histories by default."""
    if split not in DOMAINS or n_episodes < 0:
        raise ValueError("Expected train, val or test and a nonnegative episode count")
    if not 3 <= min_sessions <= max_sessions or min(page_size, max_seq_len) < 1 or local_window < 0:
        raise ValueError("Invalid page, window, session or sequence length")
    rng = random.Random(f"nl/{split}/{seed}")
    roles, domains = list(_MIX), list(DOMAINS[split])
    for i in range(n_episodes):
        if i % len(roles) == 0:
            rng.shuffle(roles)
        if i % len(domains) == 0:
            rng.shuffle(domains)
        yield _episode(tokenizer, rng, split, i, seed, roles[i % len(roles)], domains[i % len(domains)],
                       min_sessions, max_sessions, page_size, local_window, max_seq_len)


def generate_synth_episodes(tokenizer, split: str, n_episodes: int, *, seed: int = 1,
                            page_size: int = 64, local_window: int = 512,
                            min_sessions: int = SMOKE_SESSIONS[0], max_sessions: int = SMOKE_SESSIONS[1],
                            max_seq_len: int = 4096) -> list[SynthNLEpisode]:
    """Generate complete histories without consulting an external corpus."""
    return list(iter_synth_episodes(tokenizer, split, n_episodes, seed=seed, page_size=page_size,
                                    local_window=local_window, min_sessions=min_sessions,
                                    max_sessions=max_sessions, max_seq_len=max_seq_len))
