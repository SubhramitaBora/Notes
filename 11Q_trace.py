"""Capture MLP states immediately before the first divergent answer token.
Only verified development errors from 11Q. No weight modification.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def save(p,x):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(x,indent=2,allow_nan=False)); tmp.replace(p)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    state=json.loads((a.run/'checkpoint.json').read_text()); meta=state['meta']
    if meta['split']!='development' or meta['smoke'] or len(state['rows'])!=60:
        p.error('Requires a complete 30-case development benchmark (60 generations).')
    fp=a.run/'11E2_verified_candidates.jsonl'
    cases=[json.loads(s) for s in fp.read_text().splitlines() if s.strip()]
    if not cases:
        print('No verified errors: do not force a direction or edit weights.'); return
    if a.smoke: cases=cases[:1]
    modelpath=a.model or Path(meta['model'])
    if sha(modelpath/'config.json')!=meta['config'] or {x.name:sha(x) for x in sorted(modelpath.glob('*.safetensors'))}!=meta['weight_files']:
        p.error('Checkpoint fingerprint differs from development benchmark.')
    import mlx.core as mx
    from mlx_vlm import load
    from mlx.utils import tree_flatten
    model,processor=load(str(modelpath))
    lm=model.language_model; layers=lm.model.layers; tok=getattr(processor,'tokenizer',processor)
    if len(layers)!=42: raise RuntimeError('Unexpected number of language layers')
    mods={i:l.mlp.down_proj for i,l in enumerate(layers)}
    lookup={id(v):i for i,v in mods.items()}
    classes={type(v) for v in mods.values()}
    originals={c:c.__call__ for c in classes}; own={c:'__call__' in c.__dict__ for c in classes}
    for i,v in mods.items():
        if (v.bits,v.group_size,tuple(v.weight.shape))!=(8,64,(2560,2560)):
            raise RuntimeError(f'Unverified quantization at layer {i}; inspect before continuing.')
    out=a.run/f'trace_{time.time_ns()}'; out.mkdir()
    entries=[]; report=dict(scope='Teacher-forced replay of decoded answers; not original generation trace. Association is not causation.',source_sha256=sha(fp),layers=list(mods),smoke=a.smoke,entries=entries)
    active=False; length=0; captures={}
    def wrap(original):
        def call(self,x,*args,**kwargs):
            y=original(self,x,*args,**kwargs)
            i=lookup.get(id(self))
            if active and i is not None:
                if i in captures or tuple(x.shape)!=(1,length,10240) or tuple(y.shape)!=(1,length,2560):
                    raise RuntimeError(f'Unexpected capture shape or repeated call L{i}')
                xx=x[0,-1,:].astype(mx.float32); yy=y[0,-1,:].astype(mx.float32)
                mx.eval(xx,yy); captures[i]=(np.array(xx).copy(),np.array(yy).copy())
            return y
        return call
    def forward(ids,hook):
        nonlocal active,length
        captures.clear(); active=hook; length=len(ids)
        try:
            res=lm(mx.array([ids],dtype=mx.int32)); logits=getattr(res,'logits',res)
            if logits.ndim!=3 or tuple(logits.shape[:2])!=(1,length): raise RuntimeError('Bad logit shape')
            last=logits[0,-1,:].astype(mx.float32); mx.eval(last); mx.synchronize()
            return np.array(last).copy(),dict(captures)
        finally: active=False
    def encode(s): return list(tok.encode(s,add_special_tokens=False))
    try:
        for c in classes: c.__call__=wrap(originals[c])
        for case in cases:
            prompt=case['formatted_prompt']; pre=encode(prompt)
            if pre!=case['prefix_token_ids']: raise RuntimeError('Replayed prompt token mismatch')
            # Use the raw generated text for the erroneous branch. Canonical
            # answer may have a different formatting convention; report that.
            correct=encode(prompt+case['correct']); wrong=encode(prompt+case['generated'])
            if correct[:len(pre)]!=pre or wrong[:len(pre)]!=pre:
                entries.append(dict(id=case['id'],status='boundary_mismatch')); save(out/'trace_report.json',report); continue
            k=len(pre)
            while k<min(len(correct),len(wrong)) and correct[k]==wrong[k]: k+=1
            if k>=min(len(correct),len(wrong)) or k>256:
                entries.append(dict(id=case['id'],status='no_safe_divergence')); save(out/'trace_report.json',report); continue
            shared=correct[:k]; base,_=forward(shared,False); observed,cap=forward(shared,True)
            if not np.isfinite(base).all() or not np.allclose(base,observed,rtol=1e-5,atol=1e-5) or set(cap)!=set(mods):
                raise RuntimeError('Capture changed baseline logits or missed layer')
            inputs=np.stack([cap[i][0] for i in mods]); outputs=np.stack([cap[i][1] for i in mods])
            if not np.isfinite(inputs).all() or not np.isfinite(outputs).all(): raise RuntimeError('Non-finite activation')
            # A difference in raw logits equals a difference in log probabilities
            # for two tokens scored from the same distribution.
            margin=float(base[correct[k]]-base[wrong[k]])
            np.savez_compressed(out/(case['id']+'.npz'),inputs=inputs,outputs=outputs,
                layer_ids=np.arange(42,dtype=np.int32),prefix=np.array(shared,dtype=np.int32),
                correct_next=np.array(correct[k],dtype=np.int32),wrong_next=np.array(wrong[k],dtype=np.int32))
            entries.append(dict(id=case['id'],status='captured',failure_type=case['failure_type'],
                prefix_length=k,answer_tokens_before_divergence=k-len(pre),correct_next=correct[k],wrong_next=wrong[k],
                first_token_margin=margin,correct_token_text=tok.decode([correct[k]]),wrong_token_text=tok.decode([wrong[k]]),
                note='Negative margin means wrong branch token preferred at replayed divergence; differences in formatting can confound this test.'))
            save(out/'trace_report.json',report)
            print(case['id'],'captured',inputs.shape,outputs.shape,'margin',round(margin,4),flush=True)
    finally:
        for c in classes:
            if own[c]: c.__call__=originals[c]
            else: delattr(c,'__call__')
        save(out/'trace_report.json',report)
        print('Output:',out)
    print('Captured',sum(x['status']=='captured' for x in entries),'of',len(cases),'candidate errors. No weight edit performed.')
if __name__=='__main__':main()
