"""Freeze the prompt bank using tokenization only. No model predictions enter sampling."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "models.json").read_text())
SEED = 11037
TEMPLATES = {
    "capital": ("The capital of {} is", "{}'s capital city is", "The city serving as the capital of {} is"),
    "continent": ("{} is on the continent of", "The continent where {} is located is", "In which continent is {} located? Answer:"),
    "language": ("The official language of {} is", "{}'s official language is", "The language with official status in {} is"),
    "headquarters": ("{} is headquartered in the city of", "The city where {} has its headquarters is", "{} has its corporate headquarters in the city of"),
}
# Use the clean single-answer subset for language. Omit multilingual cases even
# when only one of the recognized languages is commonly predicted.
MULTIPLE = set("""Ireland|Canada|Finland|Belgium|Peru|Kenya|Iraq|India|Paraguay|Haiti|Switzerland|North Macedonia|Malta|Luxembourg|Belarus|Philippines|Pakistan|Sri Lanka|Afghanistan|Kyrgyzstan|Morocco|Algeria|Uganda|Rwanda|Burundi|Madagascar|Zimbabwe|Cameroon|Djibouti|Somalia|Lesotho|New Zealand|Fiji|Papua New Guinea|Samoa|Tonga|Bolivia|Singapore|Serbia|Norway|Botswana|Sudan|Mali""".split("|"))
ARTICLES = {"Netherlands","United Kingdom","United Arab Emirates","Dominican Republic","Bahamas","Philippines","Republic of the Congo","Democratic Republic of the Congo"}
SKIP_COMPANIES = {"Siemens","Banco Santander","UPS","Nike","Roland Corporation","Bandai Namco Holdings"}
def snapshot(name):
    p = PINS[name]
    return Path.home()/".cache/huggingface/hub"/("models--"+p["repo"].replace("/","--"))/"snapshots"/p["revision"]

def tokenizer(name):
    return Tokenizer.from_file(str(snapshot(name)/"tokenizer.json"))

def digest(label):
    return sha256(f"M11/{SEED}/{label}".encode()).hexdigest()

def source(name):
    for line in (ROOT/name).read_text().splitlines():
        if line and not line.startswith("#"):
            yield line.split("|")

def candidates():
    for country, capital, continent, lang, landmark in source("geography.tsv"):
        subject = ("the " if country in ARTICLES else "") + country
        clue = "the country containing " + landmark
        if country != capital and country not in {"Switzerland"}:
            yield "capital",subject,capital,clue
        if country not in {"Egypt"}:
            yield "continent",subject,continent,clue
        if capital != country and country not in {"Switzerland"}:
            yield "continent",capital,continent,"the capital of " + subject
        if lang != "-" and country not in MULTIPLE:
            yield "language",subject,lang,clue
    for region,capital,clue in source("regional-capitals.tsv"):
        yield "capital",region,capital,clue
    capitals={row[1] for row in source("geography.tsv")}
    for city,continent,landmark in source("cities.tsv"):
        if city not in capitals:
            yield "continent",city,continent,"the city containing "+landmark
    for name,city,product in source("companies.tsv"):
        if name not in SKIP_COMPANIES:
            yield "headquarters",name,city,"the company behind "+product

def prompts(relation, subject):
    def fill(template):
        text = template.format(subject)
        return text[:1].upper() + text[1:]
    return [fill(t) for t in TEMPLATES[relation]]

def span(tok,text,subject):
    i = text.casefold().index(subject.casefold())
    indices = [j for j,(a,b) in enumerate(tok.encode(text,add_special_tokens=False).offsets) if b>i and a<i+len(subject)]
    return indices[0], indices[-1]+1

def rows_json(path,rows):
    path.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows))

def main(model="regular"):
    # Cached tokenizers are fixed at preregistration. Additional arms recheck
    # the finished assignments against their own checkpoint before screening.
    toks=[tokenizer(model)]
    out = ROOT if model=="regular" else ROOT/"panels"/model
    out.mkdir(exist_ok=True, parents=True)
    @lru_cache(None)
    def encoded(text):
        return tuple(tuple(t.encode(text,add_special_tokens=False).ids) for t in toks)
    def single(text,word):
        return all(after[:-1]==before for before,after in zip(encoded(text),encoded(text+" "+word)))
    def layout(text,subject):
        sig=[]
        for t,ids in zip(toks,encoded(text)):
            i,j=span(t,text,subject)
            sig.append((ids[:i],j-i,ids[j:]))
        return tuple(sig)

    facts={}
    layouts=defaultdict(list)
    for rel,sub,answer,clue in candidates():
        base,p1,p2=prompts(rel,sub)
        ripple=prompts(rel,clue)[0]
        if rel=="capital" and sub=="France":
            ripple="The capital of the country where the Eiffel Tower stands is"
        if not all(single(p,answer) for p in [base,p1,p2,ripple]):
            continue
        fid=rel+"/"+sub
        assert fid not in facts
        facts[fid]=dict(id=fid,relation=rel,subject=sub,answer=answer,base=base,paraphrases=[p1,p2],ripple=ripple)
        layouts[rel,layout(base,sub)].append(fid)
    outputs=defaultdict(list)
    for fid,f in facts.items():
        rel=f["relation"]
        candidates_=[facts[k] for k in layouts[rel,layout(f["base"],f["subject"])] if facts[k]["answer"]!=f["answer"]]
        if fid=="capital/France":
            candidates_=[d for d in candidates_ if d["subject"]=="Japan"]
        choices=sorted(candidates_,key=lambda d:digest(fid+"/donor/"+d["id"]))
        donor=next((d for d in choices if all(single(p,d["answer"]) for p in [f["base"],*f["paraphrases"],f["ripple"]])),None)
        if donor is None:
            continue
        neighbors=sorted((d for d in facts.values() if d["relation"]==rel and d["id"] not in {fid,donor["id"]} and d["answer"]!=donor["answer"]),key=lambda d:digest(fid+"/neighbor/"+d["id"]))[:5]
        assert len(neighbors)==5
        outputs["facts"].append({k:f[k] for k in ("id","relation","subject","answer","base")}|{"target":donor["answer"]})
        outputs["donors"].append(dict(id=fid,donor_id=donor["id"],subject=donor["subject"],text=donor["base"],answer=donor["answer"]))
        outputs["paraphrases"].append(dict(id=fid,texts=f["paraphrases"]))
        outputs["neighbors"].append(dict(id=fid,items=[dict(subject=d["subject"],text=d["base"],answer=d["answer"]) for d in neighbors]))
        outputs["ripples"].append(dict(id=fid,text=f["ripple"],bridge=f["subject"]))
    assert len(outputs["facts"])>=300
    for name,rows in outputs.items():
        rows_json(out/(name+".jsonl"),rows)
    files=sorted(out/(name+".jsonl") for name in outputs)
    (out/"inputs.sha256").write_text("".join(sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in files))
    from collections import Counter
    print(len(outputs['facts']),Counter(f['relation'] for f in outputs['facts']))

if __name__=="__main__":
    import sys
    main(*sys.argv[1:])
