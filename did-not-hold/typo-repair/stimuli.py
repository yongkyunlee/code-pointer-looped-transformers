"""Generate M8 stimuli without model feedback. The frozen JSON is the run input."""
import hashlib
import json
import random
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 418603
CLASSES = {
    "a tool": "hammer wrench chisel pliers mallet",
    "a vegetable": "carrot celery turnip radish potato",
    "a musical instrument": "violin trumpet flute clarinet banjo",
    "a piece of clothing": "jacket sweater scarf mitten blouse",
    "an animal": "rabbit turtle ferret lizard pigeon",
    "a vehicle": "wagon taxi truck scooter canoe",
    "a fruit": "banana lemon mango peach melon",
    "a piece of furniture": "sofa table stool desk dresser",
}
CLASS = {w: c for c, words in CLASSES.items() for w in words.split()}
NAMES = "Mara Omar Iris Leo Nina Hugo Rose Noah Maya Finn Tess Owen Ada Luca Ruth Eli".split()
FRAMES = [
    "{n} drew the {} in a notebook.", "{n} circled the {} on the page.",
    "{n} photographed the {} on Tuesday.", "{n} recognized the {} in the picture.",
    "{n} chose the {} for a poster.", "{n} pointed at the {} in the photograph.",
    "{n} sketched the {} from memory.", "{n} painted the {} on a card.",
]
FIG = [("hammer", "hamemr", "first"), ("carrot", "crot", "second"), ("violin", "vioolinnn", "third")]


def distance(a, b):
    """Unrestricted Damerau distance, with substitution costing a drop plus an insertion."""
    n, m = len(a), len(b)
    far = n + m + 2
    d = [[far] * (m+2) for _ in range(n+2)]
    for i in range(n+1):
        d[i+1][1] = i
    for j in range(m+1):
        d[1][j+1] = j
    previous = {}
    for i, x in enumerate(a, 1):
        match = 0
        for j, y in enumerate(b, 1):
            p, q = previous.get(y, 0), match
            if x == y:
                match = j
            d[i+1][j+1] = min(d[i][j] + 2*(x != y), d[i+1][j] + 1, d[i][j+1] + 1,
                              d[p][q] + (i-p-1) + 1 + (j-q-1))
        previous[x] = i
    return d[-1][-1]


def corrupt(word, count, rng, dictionary, used):
    while True:
        s = word
        ops = []
        for _ in range(count):
            op = rng.choice(["swap", "drop", "insert"])
            if op == "insert":
                k = rng.randrange(len(s)+1)
                letter = rng.choice(string.ascii_lowercase)
                s = s[:k] + letter + s[k:]
            elif op == "swap":
                k = rng.randrange(len(s)-1)
                s = s[:k] + s[k:k+2][::-1] + s[k+2:]
            else:
                k = rng.randrange(len(s))
                s = s[:k] + s[k+1:]
            ops.append(op)
        if len(s) >= 2 and s not in dictionary and (word, s) not in used and distance(word,s) == count:
            return s, ops


def form(sentence, word, question):
    before, after = sentence.split("{}")
    return dict(text=before + word + after + "\n" + question + "\nAnswer:", start=len(before),
                end=len(before)+len(word), word=word)


def generate(dictionary):
    rng = random.Random(SEED)
    rows, cal, used, scenes = [], [], set(), set()
    labels = list(CLASSES)
    for block in range(200):
        edits = block % 3 + 1
        if block < 3:
            word, fixed, ordinal = FIG[block]
            label = CLASS[word]
            sent = "Mara drew a hammer, a carrot and a violin.".replace(word, "{}")
            q = f"Is the {ordinal} item {label}?"
        else:
            label = labels[(block-3) % len(labels)]
            word = rng.choice(CLASSES[label].split())
            while True:
                sent = rng.choice(FRAMES).format("{}", n=rng.choice(NAMES))
                if (sent, word) not in scenes:
                    break
            q = f"Is the item {label}?"
        # The alternate clean word changes the correct answer to the same question.
        choices = [w for w in CLASS if CLASS[w] != label and w not in sent and
                   (sent, w) not in scenes and (block >= 3 or w[0] not in "aeiou")]
        foil = rng.choice(choices)
        for index, target in enumerate([word, foil]):
            if block < 3 and index == 0:
                typo, ops = fixed, [["swap"], ["drop"]*2, ["insert"]*3][block]
            else:
                typo, ops = corrupt(target, edits, rng, dictionary, used)
            assert distance(target,typo) == edits and typo not in dictionary
            assert (target,typo) not in used
            used.add((target,typo))
            scenes.add((sent,target))
            rows.append(dict(id=f"t{2*block+index:03}", block=block, edits=edits, operations=ops,
                             clean=form(sent,target,q), typo=form(sent,typo,q), yes=index==0))
    for i, word in enumerate(CLASS):
        for j in range(2):
            n = NAMES[(i+7*j) % len(NAMES)]
            if j == 0:
                a, b = "At noon, "+n+" sketched the {} in pencil.", n+" used a pencil at noon to draw the {}."
            else:
                a, b = n+" saw the {} in yesterday's photo.", "Yesterday's photo showed "+n+" the {}."
            q = f"Is the item {CLASS[word]}?"
            cal.append(dict(id=f"c{len(cal):03}", clean=form(a,word,q), other=form(b,word,q)))
    return dict(seed=SEED, figure_ids=["t000","t002","t004"], calibration=cal, test=rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    dictionary = Path("/usr/share/dict/words")
    data = generate(set(dictionary.read_text().lower().split()) | set(CLASS))
    data["dictionary_sha256"] = digest(dictionary)
    (ROOT/"prompts.json").write_text(json.dumps(data, indent=2)+"\n")

