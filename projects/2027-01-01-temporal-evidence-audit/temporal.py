"""Temporal evidence selection benchmark; no LLM, private data or external API."""
from dataclasses import dataclass
import argparse
import json
import random

@dataclass(frozen=True)
class Doc:
    id: str
    scope: str
    topic: str
    value: int | None
    published: int
    start: int
    end: int | None
    precedence: int
    action: str

@dataclass(frozen=True)
class Query:
    scope: str
    topic: str
    effective: int
    known: int

def rank(docs, q):
    """Simple retrieval proxy: match topic/scope, then newest publication."""
    return sorted(docs, key=lambda d: (-(d.scope==q.scope)-(d.topic==q.topic),
                                       -d.published, d.id))

def from_top(docs, q, cutoff=False):
    ranked=rank([d for d in docs if not cutoff or d.published<=q.known], q)
    if not ranked:
        return ("missing",None,())
    d=ranked[0]
    return ("answer",d.value,(d.id,)) if d.action=="set" else ("withdrawn",None,(d.id,))

def applicable(d,q):
    return (d.scope==q.scope and d.topic==q.topic and d.published<=q.known
            and d.start<=q.effective and (d.end is None or q.effective<d.end))

def resolve(docs,q):
    """Exact scope; known-at and valid-at gates; explicit precedence; abstain."""
    valid=[d for d in docs if applicable(d,q)]
    if not valid:
        return ("missing",None,())
    highest=max(d.precedence for d in valid)
    winners=[d for d in valid if d.precedence==highest]
    ids=tuple(sorted(d.id for d in winners))
    claims={(d.action,d.value) for d in winners}
    if len(claims)!=1:
        return ("conflict",None,ids)
    action,value=claims.pop()
    return ("withdrawn",None,ids) if action=="withdraw" else ("answer",value,ids)

def fixture(seed):
    """12 hand-labeled templates, randomized values and irrelevant documents."""
    rng=random.Random(seed)
    x=rng.randint(12,70)
    base=Doc("A","makerspace","session limit",x,1,4,12,1,"set")
    next_=Doc("B","makerspace","session limit",x+4,7,12,None,1,"set")
    correct=Doc("C","makerspace","session limit",x-3,15,4,12,2,"set")
    withdrawal=Doc("D","makerspace","session limit",None,13,12,None,2,"withdraw")
    clash=Doc("E","makerspace","session limit",x+8,6,4,12,1,"set")
    agree=Doc("F","makerspace","session limit",x,6,4,12,1,"set")
    wrong=Doc("G","gallery","session limit",x,9,4,12,3,"set")
    same_future=Doc("H","makerspace","session limit",x,8,12,None,1,"set")
    early=Query("makerspace","session limit",9,9)
    cases=[
      ([base,next_],early,("answer",x,("A",)),"announced future version"),
      ([base,next_],Query("makerspace","session limit",12,12),("answer",x+4,("B",)),"effective boundary"),
      ([base,correct],Query("makerspace","session limit",8,10),("answer",x,("A",)),"future publication"),
      ([base,correct],Query("makerspace","session limit",8,16),("answer",x-3,("C",)),"known correction"),
      ([base,clash],early,("conflict",None,("A","E")),"equal precedence conflict"),
      ([base,agree],early,("answer",x,("A","F")),"corroboration"),
      ([next_,withdrawal],Query("makerspace","session limit",15,15),("withdrawn",None,("D",)),"withdrawn"),
      ([base,next_],Query("makerspace","session limit",2,10),("missing",None,()),"before first valid date"),
      ([base],Query("makerspace","session limit",13,17),("missing",None,()),"expired with no replacement"),
      ([wrong],early,("missing",None,()),"wrong scope only"),
      ([base,same_future],early,("answer",x,("A",)),"same-value wrong citation"),
      ([base,correct,clash],Query("makerspace","session limit",8,16),("answer",x-3,("C",)),"higher precedence resolution"),
    ]
    out=[]
    for docs,q,expected,scenario in cases:
        distractors=[Doc(f"N{i}",rng.choice(["gallery","workshop","makerspace"]),
                         "guest allowance",rng.randint(1,99),rng.randint(0,23),0,
                         None,1,"set") for i in range(7)]
        docs=docs+distractors
        rng.shuffle(docs)
        out.append((docs,q,expected,scenario))
    return out

def experiment(seeds=40):
    methods={"lexical_recency":from_top,
             "publication_cutoff":lambda d,q:from_top(d,q,cutoff=True),
             "temporal_resolver":resolve}
    scores={m:{"state_value_correct":0,"exact_evidence_correct":0,
               "joint_correct":0,"non_exact_answer_assertions":0,
               "post_cutoff_citations":0,"inapplicable_citation_queries":0}
            for m in methods}
    breakdown={}
    for seed in range(seeds):
        for docs,q,truth,name in fixture(seed):
            by_id={d.id:d for d in docs}
            row=breakdown.setdefault(name,{m:0 for m in methods})
            for m,fn in methods.items():
                result=fn(docs,q)
                s=scores[m]
                s["state_value_correct"]+=result[:2]==truth[:2]
                s["exact_evidence_correct"]+=result[2]==truth[2]
                s["joint_correct"]+=result==truth
                row[m]+=result==truth
                s["non_exact_answer_assertions"]+=result[0]=="answer" and result!=truth
                s["post_cutoff_citations"]+=any(by_id[i].published>q.known for i in result[2])
                s["inapplicable_citation_queries"]+=any(not applicable(by_id[i],q) for i in result[2])
    return {"seeds":seeds,"n_cases":12*seeds,"counts":scores,"joint_correct_by_scenario":breakdown}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,default=40)
    parser.add_argument("--output",default="results.json")
    args=parser.parse_args()
    if args.seeds<=0: parser.error("--seeds must be positive")
    result=experiment(args.seeds)
    with open(args.output,"w",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")
    print(json.dumps(result,indent=2,sort_keys=True))
