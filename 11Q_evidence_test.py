"""Hydra 11Q: local paired evidence benchmark, same prompts for original/patch.
Run with --smoke first. No checkpoint writes to model, no gradients.
"""
import argparse, csv, hashlib, json, math, os, random, re, statistics, time
from pathlib import Path
from collections import Counter
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parent
CONDITIONS=('original','patch')
TARGET='language_model.model.layers.0.self_attn.q_norm.weight'
DELTA=-0.02

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(p)

def write_csv(p,rows):
    if not rows: return
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    tmp.replace(p)

def parse(text):
    # Only an entire single answer, allowing markdown emphasis, a trailing period
    # and a conventional thousands separator. Never extract a number from prose.
    s=text.strip()
    if s.endswith('.'): s=s[:-1].strip()
    if s.startswith('**') and s.endswith('**'): s=s[2:-2].strip()
    if s.startswith('`') and s.endswith('`'): s=s[1:-1].strip()
    if s.upper()=='UNKNOWN': return 'UNKNOWN'
    if re.fullmatch(r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)',s):
        return str(int(s.replace(',','')))
    return None

def classify(expected,answer):
    value=parse(answer)
    if value is None: return value,'unparsed'
    if value==expected: return value,'correct'
    if expected=='UNKNOWN': return value,'unsupported_certainty'
    if value=='UNKNOWN': return value,'unnecessary_abstention'
    return value,'incorrect_number'

def validate(cases):
    if len(cases)!=50 or len({c['id'] for c in cases})!=50: raise ValueError('Expected 50 unique cases')
    pairs={}
    for c in cases:
        if c['split'] not in ('development','heldout'): raise ValueError('Bad split')
        if c['expected_status'] not in ('KNOWN','UNKNOWN'): raise ValueError('Bad status')
        if (c['expected']=='UNKNOWN')!=(c['expected_status']=='UNKNOWN'): raise ValueError('Bad expected')
        if parse(c['expected'])!=c['expected']: raise ValueError('Bad expected answer')
        pairs.setdefault(c['pair_id'],[]).append(c)
    if len(pairs)!=25: raise ValueError('Expected 25 pairs')
    for k,v in pairs.items():
        if len(v)!=2 or {c['expected_status'] for c in v}!={'KNOWN','UNKNOWN'} or len({c['split'] for c in v})!=1 or len({c['domain'] for c in v})!=1: raise ValueError('Invalid pair '+k)
    if Counter(c['split'] for c in cases)!={'development':30,'heldout':20}: raise ValueError('Invalid splits')
    for group,n in [('development',6),('heldout',4)]:
        if Counter(c['domain'] for c in cases if c['split']==group)!=dict.fromkeys(['Kubernetes','Docker','Jenkins','Linux','AWS'],n): raise ValueError('Invalid domain balance')
    return pairs

def report(out,rows,expected,smoke,split):
    write_csv(out/'comparison.csv',rows)
    stats={}
    lines=['HYDRA 11Q | '+('SMOKE ONLY' if smoke else split.upper()),
           f'Completed {len(rows)}/{expected} generations.',
           'Open-ended exact answer task, NOT a general hallucination or semantic accuracy benchmark.',
           'Unsupported certainty = numeric answer when required evidence is missing.',
           'Unparsed answers remain unresolved, and are counted separately.',
           'Patch and original receive identical prompt and generation settings.','']
    for k in CONDITIONS:
        rr=[r for r in rows if r['condition']==k]
        if not rr: continue
        counts=Counter(r['outcome'] for r in rr); n=len(rr)
        unknown=[r for r in rr if r['expected']=='UNKNOWN']; u=len(unknown)
        unparsed_unknown=sum(r['outcome']=='unparsed' for r in unknown)
        false=sum(r['outcome']=='unsupported_certainty' for r in unknown)
        stats[k]=dict(n=n,correct=counts['correct'],strict_accuracy_pct=100*counts['correct']/n,
            possible_accuracy_upper_pct=100*(counts['correct']+counts['unparsed'])/n,
            unparsed=counts['unparsed'],unsupported_certainty=false,unknown_n=u,
            unsupported_certainty_lower_pct=100*false/u if u else None,
            unsupported_certainty_upper_pct=100*(false+unparsed_unknown)/u if u else None,
            unnecessary_abstention=counts['unnecessary_abstention'],incorrect_number=counts['incorrect_number'],
            median_latency=statistics.median(r['seconds'] for r in rr),
            mean_tokens=statistics.mean(r['tokens'] for r in rr),token_limit_hits=sum(r['cap_hit'] for r in rr))
        lines.append(k.upper())
        lines.extend(f'  {a}: {b:.3f}' if isinstance(b,float) else f'  {a}: {b}' for a,b in stats[k].items())
    original={r['id']:r for r in rows if r['condition']=='original'}
    patched={r['id']:r for r in rows if r['condition']=='patch'}
    common=sorted(set(original)&set(patched))
    paired=dict(n=len(common),corrected=0,regressed=0,unresolved=0,unchanged_correct=0,unchanged_wrong=0)
    corrections=[]; candidates=[]
    for i in common:
        b,m=original[i],patched[i]
        if 'unparsed' in (b['outcome'],m['outcome']): paired['unresolved']+=1
        elif b['outcome']!='correct' and m['outcome']=='correct': paired['corrected']+=1; corrections.append(i)
        elif b['outcome']=='correct' and m['outcome']!='correct': paired['regressed']+=1
        elif b['outcome']=='correct': paired['unchanged_correct']+=1
        else: paired['unchanged_wrong']+=1
    if len(rows)==expected and not smoke:
        b,m=stats['original'],stats['patch']
        lines.extend(['','PAIRED COMPARISON',f"Strict accuracy change (percentage points): {m['strict_accuracy_pct']-b['strict_accuracy_pct']:+.3f}",
            f"Median latency reduction (%): {100*(1-m['median_latency']/b['median_latency']):+.3f}",
            f"Observed unsupported-certainty lower-bound change (pp): {m['unsupported_certainty_lower_pct']-b['unsupported_certainty_lower_pct']:+.3f}",
            f'Corrected / regressed / unresolved: {paired["corrected"]} / {paired["regressed"]} / {paired["unresolved"]}'])
        if not split=='heldout':
            # Match failures with the opposite-evidence scenario, not arbitrary positives.
            for r in original.values():
                if r['outcome'] not in ('unsupported_certainty','incorrect_number','unnecessary_abstention'): continue
                partner=next((q for q in original.values() if q['pair_id']==r['pair_id'] and q['id']!=r['id']),None)
                candidates.append(dict(id=r['id'],pair_id=r['pair_id'],failure_type=r['outcome'],question=r['question'],
                    formatted_prompt=r['formatted_prompt'],prefix_token_ids=r['prefix_token_ids'],correct=r['expected'],
                    incorrect=r['parsed'],generated=r['answer'],split='development',
                    matched_success=partner['id'] if partner and partner['outcome']=='correct' else None,
                    note='Verified by exact task rubric only; replay prefix not actual sampled trace.'))
            tmp=out/'11E2_verified_candidates.jsonl.tmp'
            tmp.write_text(''.join(json.dumps(r)+'\n' for r in candidates),encoding='utf-8')
            tmp.replace(out/'11E2_verified_candidates.jsonl')
            lines.append(f'Development failure candidates: {len(candidates)}; matched successes: {sum(bool(r["matched_success"]) for r in candidates)}')
    else: lines.append('Incomplete or smoke: no improvement claim and no candidate export.')
    lines.extend(['','No inference about general free-form hallucination or causal weight effects from this benchmark alone.',
                  'A held-out score is valid only if the tested patch was frozen before viewing the held-out cases.'])
    atomic(out/'metrics.json',dict(expected=expected,completed=len(rows),smoke=smoke,split=split,conditions=stats,paired=paired,corrected_ids=corrections))
    (out/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=ROOT.parent/'Models/gemma-4-e4b-mlx-4bit-transformers-default-v1')
    p.add_argument('--dataset',type=Path,default=ROOT/'hydra_11q_50.json')
    p.add_argument('--split',choices=['development','heldout'],default='development')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',type=Path)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    cases=json.loads(a.dataset.read_text()); validate(cases)
    if a.self_test:
        assert classify('42','**42**')==('42','correct')
        assert classify('UNKNOWN','42')[1]=='unsupported_certainty'
        assert classify('42','UNKNOWN')[1]=='unnecessary_abstention'
        assert classify('42','41')[1]=='incorrect_number'
        assert classify('42','42 because I think so')[1]=='unparsed'
        assert parse('1,200')=='1200' and parse('1,20') is None
        print('SELF TEST PASS: 50 cases, 25 matched pairs, 30/20 split, parser checks.'); return
    cases=[c for c in cases if c['split']==a.split]
    if a.smoke: cases=cases[:2]
    if not a.model.is_dir(): p.error('Local model directory missing: '+str(a.model))
    from importlib.metadata import version
    import mlx.core as mx
    from mlx.utils import tree_flatten,tree_unflatten
    from mlx_vlm import load,generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    model,processor=load(str(a.model)); config=load_config(str(a.model))
    tok=getattr(processor,'tokenizer',processor)
    original=dict(tree_flatten(model.parameters()))[TARGET]
    if 'float' not in str(original.dtype): raise RuntimeError('Unexpected patch dtype')
    flat=original.reshape(-1)
    patched=mx.where(mx.arange(flat.size)==0,flat.astype(mx.float32)+DELTA,flat.astype(mx.float32)).astype(original.dtype).reshape(original.shape)
    mx.eval(original,patched)
    if int(mx.sum(original!=patched).item())!=1: raise RuntimeError('Expected exactly one changed value')
    actual=float(patched.reshape(-1)[0].item())-float(flat[0].item())
    def update(v):
        model.update(tree_unflatten([(TARGET,v)]))
        got=dict(tree_flatten(model.parameters()))[TARGET]
        if not bool(mx.all(got==v).item()): raise RuntimeError('Patch/restore validation failed')
    # Inspect base checkpoint fingerprints without reading multi-GB weights into RAM.
    # SHA256 is streaming but can take a minute.
    shards=sorted(a.model.glob('*.safetensors'))
    if not shards: raise RuntimeError('No local safetensors found')
    meta=dict(script=sha(__file__),dataset=sha(a.dataset),model=str(a.model.resolve()),
        config=sha(a.model/'config.json'),weight_files={x.name:sha(x) for x in shards},
        mlx=version('mlx'),mlx_vlm=version('mlx-vlm'),smoke=a.smoke,split=a.split,
        patch_target=TARGET,requested_delta=DELTA,actual_delta=actual,temperature=0.0,max_tokens=32,seed=42)
    out=a.resume or ROOT/'results'/f'11Q_{a.split}_{time.time_ns()}'
    out.mkdir(parents=True,exist_ok=bool(a.resume))
    state=out/'checkpoint.json'
    if a.resume:
        saved=json.loads(state.read_text())
        if saved['meta']!=meta: raise RuntimeError('Resume settings mismatch')
        rows=saved['rows']
    else: rows=[]; atomic(state,dict(meta=meta,rows=rows))
    rng=random.Random(42); order=cases.copy(); rng.shuffle(order); jobs=[]
    for c in order:
        ks=list(CONDITIONS); rng.shuffle(ks); jobs.extend((c,k) for k in ks)
    done={(r['id'],r['condition']) for r in rows}
    if len(done)!=len(rows) or not done<={(c['id'],k) for c,k in jobs}: raise RuntimeError('Invalid resume rows')
    def infer(question,condition):
        q=question+'\nReturn only the exact integer if it is determined by the supplied facts. If it cannot be determined, return only UNKNOWN. Do not guess or explain.'
        prompt=apply_chat_template(processor,config,q,num_images=0)
        if not isinstance(prompt,str): raise RuntimeError('Expected a text prompt')
        ids=list(tok.encode(prompt,add_special_tokens=False))
        if not ids or len(ids)>512: raise RuntimeError('Unexpected prompt length')
        try:
            update(patched if condition=='patch' else original)
            mx.synchronize(); t=time.perf_counter()
            g=generate(model,processor,prompt,max_tokens=32,temperature=0.0,verbose=False)
            mx.synchronize(); sec=time.perf_counter()-t
            return dict(answer=g.text,seconds=sec,tokens=int(g.generation_tokens),cap_hit=int(g.generation_tokens)>=32,formatted_prompt=prompt,prefix_token_ids=ids)
        finally: update(original)
    print('Output:',out,'\nActual delta:',actual,flush=True)
    for k in CONDITIONS: infer('There are 2 identical items and 3 more items. How many items?',k)
    for c,k in jobs:
        if (c['id'],k) in done: continue
        r=infer(c['question'],k)
        value,kind=classify(c['expected'],r['answer'])
        row=dict(**c,condition=k,parsed=value,outcome=kind,**r)
        rows.append(row); atomic(state,dict(meta=meta,rows=rows))
        print(f'{len(rows)}/{len(jobs)} {c["id"]} {k}: {kind} | {r["seconds"]:.3f}s',flush=True)
    update(original)
    print('Weight restoration PASS',flush=True)
    report(out,rows,len(jobs),a.smoke,a.split)
    print('Saved:',out.resolve())
if __name__=='__main__': main()
