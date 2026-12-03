"""Synthetic Kestrel claims-triage data for Chapter 8.

Every note is generated from templates by this file, so the data is original and can be regenerated exactly.
The task: read a short first-notification-of-loss note and return a JSON object
    {"line": motor|home|travel, "urgency": urgent|standard|fast_track, "refer": true|false}
The labelling rules are deliberately simple and written down, because the point of the chapter is to compare
adaptation methods on the same task, not to model a real claims book.

Rules (applied in this order):
  urgency = "urgent"     if someone is injured, the home is uninhabitable, or the customer is flagged vulnerable
            "fast_track" if the estimate is under 1,000 pounds and nothing else applies
            "standard"   otherwise
  refer   = true         if the estimate is over 25,000 pounds, the policy started under 30 days ago,
                         or the account of events changed between calls
Two phrasing families exist. Family "A" is used for training and the in-distribution test split; family "B"
(different sentence templates and synonyms) appears only in the shifted test split, to measure whether a method
learned the rule or memorised the wording.
"""
import json, random

LINES = ["motor", "home", "travel"]
EVENTS = {
    "motor": ["a rear-end collision at a roundabout", "a side impact in a car park", "hitting a deer on a rural road",
              "a collision while reversing", "a windscreen shattered by a stone"],
    "home": ["an escape of water from a burst pipe", "a kitchen fire", "storm damage to the roof",
             "a break-in through the back door", "subsidence cracks in an extension"],
    "travel": ["a cancelled flight", "baggage lost in transit", "a hospital admission abroad",
               "a stolen passport and wallet", "a missed connection after a strike"],
}
EVENTS_B = {
    "motor": ["a shunt in slow traffic", "a scrape against a bollard", "a collision with a cyclist's bike",
              "damage from a pothole", "a hit-and-run while parked"],
    "home": ["water coming through the ceiling", "smoke damage after a pan fire", "a fallen tree on the garage",
             "burglary while the family was away", "a collapsed boundary wall"],
    "travel": ["a delayed return flight", "a suitcase that never arrived", "emergency dental treatment abroad",
               "theft of a camera from a hotel room", "a holiday curtailed for a family funeral"],
}
A = dict(
    open=["Claim reported by phone.", "First notification received online.", "Customer called the claims line."],
    event="The customer reports {event}.",
    amount="The estimated cost is {amount:,} pounds.",
    injury=["A passenger was taken to hospital.", "The customer has a suspected broken wrist.",
            "The third party reports whiplash."],
    uninhabitable=["The property is not safe to live in tonight.", "The family cannot stay in the house."],
    vulnerable=["The customer is flagged as vulnerable on the account.", "Notes show the customer is a carer and recently bereaved."],
    new_policy="The policy started {days} days ago.",
    old_policy="The policy has been in force for {years} years.",
    changed=["The account of events differs from the first call.", "The date of loss given today is not the one given last week."],
    none=["No injuries reported.", "Nobody was hurt."],
)
B = dict(
    open=["Notification taken by the broker.", "Webchat transcript summarised.", "Loss reported via the app."],
    event="Policyholder describes {event}.",
    amount="Repair quote comes to roughly {amount:,} pounds.",
    injury=["Someone needed treatment in A&E.", "The policyholder hurt their back and is off work."],
    uninhabitable=["They have had to move into a hotel.", "Electrics are off and the home is unusable."],
    vulnerable=["Customer disclosed a serious illness during the call.", "An elderly policyholder living alone, support flag set."],
    new_policy="Cover was taken out only {days} days before the loss.",
    old_policy="Long-standing customer, {years} years with Kestrel.",
    changed=["Their version of what happened has shifted since the first contact.", "Details conflict with the earlier statement."],
    none=["No one injured.", "No harm to people."],
)

def label(line, amount, injury, uninhabitable, vulnerable, days, changed):
    if injury or uninhabitable or vulnerable:
        urgency = "urgent"
    elif amount < 1000:
        urgency = "fast_track"
    else:
        urgency = "standard"
    refer = amount > 25000 or days < 30 or changed
    return {"line": line, "urgency": urgency, "refer": refer}

def make_example(rng, family="A"):
    T = A if family == "A" else B
    ev = EVENTS if family == "A" else EVENTS_B
    line = rng.choice(LINES)
    band = rng.choices([0, 1, 2], weights=[0.3, 0.55, 0.15])[0]
    amount = [rng.randint(150, 990), rng.randint(1000, 25000), rng.randint(25001, 90000)][band]
    injury = rng.random() < 0.2 and line != "home"
    uninhabitable = rng.random() < 0.25 and line == "home"
    vulnerable = rng.random() < 0.1
    days = rng.randint(2, 29) if rng.random() < 0.15 else rng.randint(400, 3000)
    changed = rng.random() < 0.12
    parts = [rng.choice(T["open"]), T["event"].format(event=rng.choice(ev[line])), T["amount"].format(amount=amount)]
    if injury: parts.append(rng.choice(T["injury"]))
    elif line != "home": parts.append(rng.choice(T["none"]))
    if uninhabitable: parts.append(rng.choice(T["uninhabitable"]))
    if vulnerable: parts.append(rng.choice(T["vulnerable"]))
    parts.append(T["new_policy"].format(days=days) if days < 30 else T["old_policy"].format(years=max(1, days // 365)))
    if changed: parts.append(rng.choice(T["changed"]))
    body = parts[:1] + rng.sample(parts[1:], len(parts) - 1)   # shuffle everything after the opener
    return {"note": " ".join(body), "family": family,
            "target": label(line, amount, injury, uninhabitable, vulnerable, days, changed)}

def target_text(t):
    return json.dumps(t, separators=(", ", ": "))

def splits(n_train=1200, n_test=150, seed=8):
    rng = random.Random(seed)
    train = [make_example(rng, "A") for _ in range(n_train)]
    seen = {e["note"] for e in train}
    test_in, test_shift = [], []
    while len(test_in) < n_test:
        e = make_example(rng, "A")
        if e["note"] not in seen: test_in.append(e)
    while len(test_shift) < n_test:
        test_shift.append(make_example(rng, "B"))
    return train, test_in, test_shift

INSTRUCTION = ("Triage this claim note. Reply with JSON only, with keys line (motor, home or travel), "
               "urgency (urgent, standard or fast_track) and refer (true or false).")

def parse(text):
    """Parse the first JSON object in a model's reply; return (dict or None)."""
    s = text.find("{"); e = text.find("}", s)
    if s < 0 or e < 0: return None
    try:
        d = json.loads(text[s:e + 1])
    except Exception:
        return None
    return d if isinstance(d, dict) else None

def score(preds, examples):
    """Exact-match on all three fields, per-field accuracy and JSON validity."""
    n = len(examples); ok = valid = 0; field = {"line": 0, "urgency": 0, "refer": 0}
    for p, e in zip(preds, examples):
        if p is None: continue
        valid += 1
        hit = all(p.get(k) == v for k, v in e["target"].items()); ok += hit
        for k in field: field[k] += p.get(k) == e["target"][k]
    return {"exact": ok / n, "valid": valid / n, **{k: v / n for k, v in field.items()}}
