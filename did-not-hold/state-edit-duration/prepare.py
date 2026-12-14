"""Construct the frozen panel using only tokenizer information."""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parent
PINS = json.loads((BASE / "models.json").read_text())
CACHE = Path.home() / ".cache/huggingface/hub"

def cachefile(spec, filename):
    return CACHE / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"] / filename

def digest(s):
    return sha256(s.encode()).hexdigest()

def stable_seed(s):
    return int(digest("M1-state/" + s)[:8], 16) % (2**31 - 1)

def vocab(name):
    spec = PINS[name].get("tokenizer", PINS[name])
    return Tokenizer.from_file(str(cachefile(spec, "tokenizer.json")))

COUNTRIES = """France:Paris Japan:Tokyo Italy:Rome Germany:Berlin Spain:Madrid Portugal:Lisbon
Austria:Vienna Greece:Athens China:Beijing Russia:Moscow Egypt:Cairo Ireland:Dublin
Canada:Ottawa Norway:Oslo Sweden:Stockholm Finland:Helsinki Denmark:Copenhagen
Poland:Warsaw Hungary:Budapest Thailand:Bangkok Belgium:Brussels Mexico:Mexico_City
Argentina:Buenos_Aires Chile:Santiago Turkey:Ankara Cuba:Havana Peru:Lima Kenya:Nairobi
Iraq:Baghdad Iran:Tehran India:New_Delhi Australia:Canberra"""
OPPOSITES = """hot:cold cold:hot up:down down:up left:right right:left wet:dry dry:wet high:low low:high
fast:slow slow:fast open:closed closed:open full:empty empty:full old:new new:old early:late late:early
black:white white:black day:night night:day light:dark dark:light win:lose lose:win
long:short short:long happy:sad sad:happy big:small small:big hard:soft soft:hard
inside:outside outside:inside first:last last:first positive:negative negative:positive"""
FRENCH = """chat:cat chien:dog rouge:red bleu:blue vert:green noir:black blanc:white pain:bread lait:milk
eau:water oui:yes non:no maison:house porte:door livre:book soleil:sun lune:moon
pomme:apple poisson:fish oiseau:bird deux:two trois:three quatre:four cinq:five six:six
sept:seven dix:ten mer:sea roi:king reine:queen feu:fire neige:snow"""
SPANISH = """gato:cat perro:dog rojo:red azul:blue verde:green negro:black blanco:white pan:bread leche:milk
agua:water casa:house puerta:door libro:book sol:sun luna:moon manzana:apple pez:fish
dos:two tres:three cuatro:four cinco:five seis:six siete:seven diez:ten mar:sea rey:king reina:queen"""
GEOT = ["The capital of {} is","The capital city of {} is","The national capital of {} is",
        "The capital of the country of {} is","In {}, the capital city is","The name of the capital of {} is",
        "The city that serves as the capital of {} is","Geography quiz: The capital of {} is",
        "Answer: The capital of {} is","On a map, the capital of {} is",
        "For the country of {}, the capital is","Country: {}. Capital:",
        "The country of {} has its capital in","As of today, the capital of {} is",
        "Name the capital of {}. Answer:","Question: What is the capital of {}? Answer:"]
OPPT = ["The opposite of {} is","An antonym of {} is","The opposite of the word {} is",
        "The word with the opposite meaning of {} is","In English, the opposite of {} is",
        "The antonym of {} is","Vocabulary quiz: The opposite of {} is","The opposite meaning of {} is"]
LANGT = ["The {lang} word '{w}' means","In English, the {lang} word '{w}' means",
         "Translated into English, {lang} '{w}' means","In {lang}, '{w}' means",
         "The English translation of the {lang} word '{w}' is","The {lang} word '{w}' translates into English as",
         "{lang}: {w}. English:","Translate '{w}' from {lang} to English:",
         "{lang} word: {w}. English translation:", "Translate from {lang}: {w}. In English:",
         "Vocabulary quiz. {lang}: {w}. English:", "Word in {lang}: {w}. Word in English:",
         "{lang} to English: {w} =", "Dictionary entry in {lang}: {w}. English equivalent:",
         "Translation exercise. From {lang}: {w}. Into English:", "The {lang} word {w} means",
         "In {lang}, {w} means", "The English word for {lang} {w} is",
         "Question: What does the {lang} word '{w}' mean in English? Answer:"]
ARIT = ["{a}+{b}=", "1+1=2\n{a}+{b}=", "2+2=4\n{a}+{b}=", "1+2=3\n2+3=5\n{a}+{b}=",
        "Complete: {a}+{b}=", "Sum: {a}+{b}=", "Calculate: {a}+{b}=", "Result: {a}+{b}="]

def entries(items):
    return [tuple(s.replace("_"," ").split(":")) for s in items.split()]

def buckets():
    for family, templates, items in [("capital", GEOT, COUNTRIES), ("opposite", OPPT, OPPOSITES)]:
        for t in templates:
            yield family, [(t.format(w), " "+a) for w,a in entries(items)]
    for lang, words in [("French", FRENCH), ("Spanish", SPANISH)]:
        for t in LANGT:
            yield "translation", [(t.format(lang=lang,w=w)," "+a) for w,a in entries(words)]
    for t in ARIT:
        for a in range(10):
            yield "addition", [(t.format(a=a,b=b),str(a+b)) for b in range(10) if a+b<10]

def controls(s):
    yield s[:1].swapcase()+s[1:]
    yield s.replace("The ", "A ", 1)
    yield s.replace("1+1=2", "0+2=2").replace("2+2=4","1+3=4")
    yield s.replace("Complete:", "Answer:").replace("Calculate:", "Compute:").replace("Sum:", "Result:")
    # A unary plus preserves the sum but can change the number of tokens.
    yield "+"+s
    if s[-1]=="=" and "+" in s.rpartition("\n")[-1]:
        stem, sep, expr=s.rpartition("\n")
        lead, colon, expr=expr.rpartition(":")
        x,y=expr.strip()[:-1].split("+")
        if x!=y:
            yield stem+sep+lead+colon+(" " if expr.startswith(" ") else "")+y+"+"+x+"="

def main():
    toks = [vocab(n) for n in PINS]
    @lru_cache(None)
    def enc(s):
        return [t.encode(s,add_special_tokens=False).ids for t in toks]
    def single(s,a):
        return all(len(b)==len(p)+1 and b[:-1]==p for p,b in zip(enc(s),enc(s+a)))
    def aligned(s,t,one=False):
        return all(len(i)==len(j) and i!=j and (not one or sum(a!=b for a,b in zip(i,j))==1)
                   for i,j in zip(enc(s),enc(t)))
    pool={}
    by_family={}
    for family, group in buckets():
        valid=[(p,a) for p,a in group if single(p,a)]
        for p,a in valid:
            if p in pool and pool[p]["answer"]!=a:
                raise ValueError(p)
            pool[p]=dict(text=p,answer=a,family=family,seed=stable_seed(p))
        for (p,a),(q,b) in combinations(valid,2):
            if a==b or not aligned(p,q,True):continue
            if p!="The capital of France is" and int(digest(p+q)[-1],16)%2:
                p,q,a,b=q,p,b,a
            control=next((c for c in controls(p) if c!=p and aligned(p,c) and single(c,a)),None)
            if control:
                by_family.setdefault(family,[]).append((p,q,a,b,control))
    pairs=[]
    seen=set()
    for family,options in by_family.items():
        def order(v):
            if v[:2] == ("The capital of France is","The capital of Japan is"):return ""
            return digest("M1-pair/"+"|".join(v))
        selected=0
        for p,q,a,b,c in sorted(options,key=order):
            if p in seen or q in seen:continue
            pairs.append(dict(id=f"{family}-{selected:03}",family=family,old=p,new=q,control=c,
                              old_answer=a,new_answer=b,seed=stable_seed(p)))
            seen.update([p,q])
            selected+=1
            if selected==50:break
        assert selected==50,(family,selected)
    assert len(pairs)==200 and pairs[0]["new"]=="The capital of Japan is"
    prompts=sorted(pool.values(),key=lambda p:digest("M1-wipe/"+p["text"]))
    for i,row in enumerate(prompts):
        row["id"]=f"wipe-{i:04}"
    for name,rows in [("pairs",pairs),("prompts",prompts)]:
        out=BASE/(name+".jsonl")
        out.write_text("".join(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n" for row in rows))
        print(name,len(rows),sha256(out.read_bytes()).hexdigest())
if __name__=="__main__":
    main()
