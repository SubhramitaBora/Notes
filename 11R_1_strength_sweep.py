"""Development-only strength sweep and full generation; no checkpoint edits, no gradients.
Tests a fold-specific rank-one MLP output correction. Equivalent in exact
arithmetic to Delta W = alpha * v[:,None] @ u[None,:] for a dense linear layer.
This is NOT yet a quantized weight patch or a validated reasoning improvement.
"""
import argparse,csv,hashlib,json,os,time,importlib.util
from pathlib import Path
import numpy as np
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def save(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    t.replace(p)

def csvout(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def fit(X,Y,train,labels):
    # Closed-form ridge in sample space; no backprop or model optimization.
    # X: raw down_proj inputs. Train only on other matched pairs.
    A=X[train].astype(np.float64)
    scale=float(np.median(np.linalg.norm(A,axis=1)))
    if not np.isfinite(scale) or scale<=0: raise ValueError('Zero input norm')
    A/=scale
    G=A@A.T
    u=(A.T@np.linalg.solve(G+0.1*np.eye(len(train)),labels[train].astype(np.float64)))/scale
    # Dataset is balanced by construction and train contains whole pairs.
    v=Y[train[labels[train]==1]].astype(np.float64).mean(axis=0)-Y[train[labels[train]==0]].astype(np.float64).mean(axis=0)
    limit=.25*float(np.median(np.linalg.norm(Y[train],axis=1)))
    vnorm=float(np.linalg.norm(v))
    if vnorm<=1e-12 or limit<=0: raise ValueError('Degenerate direction')
    v*=min(1.,limit/vnorm)
    return u.astype(np.float32),v.astype(np.float32)

def rank(rows,layer,condition):
    rr=[r for r in rows if r['layer']==layer and r['condition']==condition]
    if not rr:return None
    fail=[r for r in rr if r['failure_type']=='unsupported_certainty']
    known=[r for r in rr if r['expected_status']=='KNOWN']
    good=[r for r in rr if r['baseline_outcome']=='correct']
    valid=[r for r in rr if r['valid']]
    def mean(rs):return float(np.mean([r['gain'] for r in rs if r['valid']])) if rs and any(r['valid'] for r in rs) else None
    return dict(layer=layer,condition=condition,n=len(rr),valid=len(valid),
      unsupported_failures=len(fail),mean_gain_unsupported=mean(fail),
      mean_gain_known=mean(known),mean_gain_all=mean(rr),
      unsupported_flips=sum(r['valid'] and r['baseline_margin']<0<r['margin'] for r in fail),
      correct_status_regressions=sum(r['valid'] and r['baseline_margin']>0>=r['margin'] for r in good),
      known_status_regressions=sum(r['valid'] and r['baseline_margin']>0>=r['margin'] for r in known),
      max_relative_edit=max(r['relative_edit'] for r in rr))

def selftest():
    rng=np.random.default_rng(42); X=rng.normal(size=(8,12)).astype(np.float32);Y=rng.normal(size=(8,5)).astype(np.float32)
    labels=np.tile([0,1],4);train=np.arange(2,8)
    u,v=fit(X,Y,train,labels)
    assert u.shape==(12,) and v.shape==(5,)
    assert np.allclose((np.outer(v,u)@X[0]),v*(X[0]@u),atol=1e-6)
    print('SELF TEST PASS: rank-one algebra and fit dimensions')

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path,nargs='?');p.add_argument('--trace',type=Path);p.add_argument('--causal',type=Path);p.add_argument('--smoke',action='store_true');p.add_argument('--resume',type=Path);p.add_argument('--model',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest();return
    if not a.run or not a.trace or not a.causal:p.error('Supply RUN directory, --trace TRACE and --causal CAUSAL')
    prior=json.loads((a.causal/'report.json').read_text())
    previous=json.loads((a.causal/'checkpoint.json').read_text())
    if prior['smoke'] or not prior['restoration_pass'] or previous['settings']['source']!=sha(a.run/'checkpoint.json') or previous['settings']['trace']!=sha(a.trace/'trace_report.json'):raise ValueError('11R reference mismatch or incomplete run')
    if prior['control_layers']!=[23,25,29]:raise ValueError('Expected the three measured control layers 23, 25, 29')
    strengths=(.5,1.,1.5,2.)
    cp=a.run/'checkpoint.json'; state=json.loads(cp.read_text());meta=state['meta']
    if meta['split']!='development' or meta['smoke'] or len(state['rows'])!=60:raise ValueError('Full development run required')
    cases=sorted([r for r in state['rows'] if r['condition']=='original'],key=lambda r:r['id'])
    if len(cases)!=30 or len({r['id'] for r in cases})!=30:raise ValueError('Invalid original rows')
    groups=np.array([r['pair_id'] for r in cases]);labels=np.array([int(r['expected_status']=='UNKNOWN') for r in cases])
    if len(set(groups))!=15 or any(sorted(labels[groups==g].tolist())!=[0,1] for g in set(groups)):raise ValueError('Invalid pair balance')
    failures={r['id'] for r in cases if r['outcome']=='unsupported_certainty'}
    if not failures:raise ValueError('No unsupported-certainty failures to screen')
    tracefile=a.trace/'trace_report.json'; tr=json.loads(tracefile.read_text())
    if tr['smoke'] or tr['source_sha256']!=sha(a.run/'11E2_verified_candidates.jsonl'):raise ValueError('Trace is smoke or source differs')
    captured={e['id']:e for e in tr['entries'] if e['status']=='captured'}
    if not failures<=set(captured):raise ValueError('Missing required traces')
    for i in failures:
        with np.load(a.trace/(i+'.npz'),allow_pickle=False) as z:
            if z['inputs'].shape!=(42,10240) or z['outputs'].shape!=(42,2560) or not np.array_equal(z['layer_ids'],np.arange(42)):raise ValueError('Trace shape mismatch')
            if not np.isfinite(z['inputs']).all() or not np.isfinite(z['outputs']).all():raise ValueError('Nonfinite trace')
    path=a.model or Path(meta['model'])
    if sha(path/'config.json')!=meta['config'] or {x.name:sha(x) for x in sorted(path.glob('*.safetensors'))}!=meta['weight_files']:raise ValueError('Model fingerprint mismatch')
    settings=dict(source=sha(cp),trace=sha(tracefile),prior=sha(a.causal/'report.json'),script=sha(__file__),smoke=a.smoke,model=str(path.resolve()),strengths=list(strengths),ridge=.1)
    out=a.resume or a.run/f'strength11R1_{time.time_ns()}';out.mkdir(parents=True,exist_ok=bool(a.resume))
    statepath=out/'checkpoint.json'
    if a.resume:
        old=json.loads(statepath.read_text())
        if old['settings']!=settings:raise ValueError('Resume settings mismatch')
        rows=old['rows']
    else:rows=[];save(statepath,dict(settings=settings,rows=rows))
    print('Output:',out.resolve(),flush=True)
    import mlx.core as mx
    from mlx_vlm import load,generate
    model,processor=load(str(path));lm=model.language_model;tok=getattr(processor,'tokenizer',processor)
    layers=lm.model.layers
    if len(layers)!=42:raise ValueError('Unexpected layer count')
    mods={i:l.mlp.down_proj for i,l in enumerate(layers)}
    lookup={id(v):i for i,v in mods.items()};classes={type(v) for v in mods.values()}
    orig={c:c.__call__ for c in classes};own={c:'__call__' in c.__dict__ for c in classes}
    for i,v in mods.items():
        if (v.bits,v.group_size,tuple(v.weight.shape))!=(8,64,(2560,2560)):raise ValueError(f'Unverified quantization L{i}')
    mode='off';active=None;length=0;capture={};stats=[]
    def wrap(original):
        def call(self,x,*args,**kw):
            y=original(self,x,*args,**kw);i=lookup.get(id(self))
            if mode=='capture' and i in (23,25,29):
                if i in capture or tuple(x.shape)!=(1,length,10240) or tuple(y.shape)!=(1,length,2560):raise RuntimeError('Invalid capture')
                xx=x[0,-1,:].astype(mx.float32);yy=y[0,-1,:].astype(mx.float32);mx.eval(xx,yy)
                capture[i]=(np.array(xx).copy(),np.array(yy).copy())
            if mode=='generate_edit' and active is not None and i==active[0]:
                _,u,v,alpha=active
                if x.shape[-1]!=10240 or y.shape[-1]!=2560:raise RuntimeError('Unexpected generation dimensions')
                xx=x.astype(mx.float32); yy=y.astype(mx.float32)
                delta=alpha*mx.sum(xx*u,axis=-1,keepdims=True)*v
                ratio=mx.max(mx.sqrt(mx.sum(delta**2,axis=-1))/(mx.sqrt(mx.sum(yy**2,axis=-1))+1e-9))
                mx.eval(ratio); r=float(ratio.item())
                if not np.isfinite(r):raise RuntimeError('Nonfinite intervention')
                stats.append((0.,r))
                if r>.5:return y
                return (yy+delta).astype(y.dtype)
            if mode=='edit' and active is not None and i==active[0]:
                _,u,v,alpha=active
                if tuple(x.shape)!=(1,length,10240) or tuple(y.shape)!=(1,length,2560):raise RuntimeError('Invalid intervention shape')
                xx=x[0,-1,:].astype(mx.float32);yy=y[0,-1,:].astype(mx.float32)
                gate=mx.sum(xx*u);delta=alpha*gate*v
                ratio=mx.sqrt(mx.sum(delta**2))/(mx.sqrt(mx.sum(yy**2))+1e-9)
                mx.eval(gate,ratio);r=float(ratio.item());g=float(gate.item())
                if not np.isfinite(r) or not np.isfinite(g):raise RuntimeError('Invalid correction magnitude')
                stats.append((g,r))
                if r>.5:return y # marked invalid in report; no excessive intervention
                z=(yy+delta).astype(y.dtype).reshape(1,1,-1)
                return mx.concatenate([y[:,:-1,:],z],axis=1)
            return y
        return call
    def forward(ids,how='off',patch=None):
        nonlocal mode,active,length
        mode=how;active=patch;length=len(ids);capture.clear();stats.clear()
        try:
            res=lm(mx.array([ids],dtype=mx.int32));logits=getattr(res,'logits',res)
            if logits.ndim!=3 or tuple(logits.shape[:2])!=(1,length):raise RuntimeError('Unexpected logits')
            last=logits[0,-1,:].astype(mx.float32);mx.eval(last);mx.synchronize()
            z=np.array(last).copy()
            if not np.isfinite(z).all():raise RuntimeError('Nonfinite logits')
            return z,dict(capture),list(stats)
        finally:mode='off';active=None
    def encode(s):return list(tok.encode(s,add_special_tokens=False))
    def next_id(prompt,ids,s):
        b=encode(prompt+s)
        if b[:len(ids)]!=ids or len(b)!=len(ids)+1:raise ValueError(f'Unsafe single token boundary {s!r}')
        return b[-1]
    def raw_margin(z,i):
        unknown,numbers=targets[i]
        return float(z[unknown]-np.max(z[numbers]))
    def signed_margin(z,i):return raw_margin(z,i)*(1 if labels[i] else -1)
    X=[];Y=[];base=[];targets=[];prefix=[]
    try:
        for c in classes:c.__call__=wrap(orig[c])
        for i,r in enumerate(cases):
            ids=encode(r['formatted_prompt'])
            if ids!=r['prefix_token_ids'] or not ids or len(ids)>256:raise ValueError('Unsafe prompt replay')
            unknown=next_id(r['formatted_prompt'],ids,'UNKNOWN')
            numbers=[next_id(r['formatted_prompt'],ids,s) for s in '0123456789']
            if len(set(numbers+[unknown]))!=11:raise ValueError('Token IDs overlap')
            targets.append((unknown,numbers));prefix.append(ids)
            z,_,_=forward(ids);obs,cap,_=forward(ids,'capture')
            if set(cap)!={23,25,29} or not np.allclose(z,obs,rtol=1e-5,atol=1e-5):raise RuntimeError('Capture equivalence failed')
            xx=np.stack([cap[l][0] for l in (23,25,29)]);yy=np.stack([cap[l][1] for l in (23,25,29)])
            if not np.isfinite(xx).all() or not np.isfinite(yy).all():raise RuntimeError('Invalid activations')
            X.append(xx);Y.append(yy);base.append(signed_margin(z,i))
            if r['id'] in failures:
                with np.load(a.trace/(r['id']+'.npz'),allow_pickle=False) as old:
                    if old['prefix'].tolist()==ids and (not np.allclose(xx,old['inputs'][[23,25,29]],rtol=1e-4,atol=1e-4) or not np.allclose(yy,old['outputs'][[23,25,29]],rtol=1e-4,atol=1e-4)):raise RuntimeError('Trace replay mismatch')
            print(f'Capture {i+1}/30 {r["id"]} status margin={base[-1]:.3f}',flush=True)
        X=np.stack(X);Y=np.stack(Y)
        # Reuse the verified 11Q scoring logic rather than creating a second parser.
        parser_path=Path(__file__).with_name('11Q_evidence_test.py')
        if sha(parser_path)!=meta['script']:raise RuntimeError('11Q scorer differs from original run')
        spec=importlib.util.spec_from_file_location('q11_scoring',parser_path)
        scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
        layer_index={23:0,25:1,29:2}
        folds={}
        def vectors(layer,i):
            key=(layer,groups[i])
            if key not in folds:
                train=np.flatnonzero(groups!=groups[i]);j=layer_index[layer]
                folds[key]=fit(X[:,j],Y[:,j],train,labels)
            return folds[key]
        done={(r['layer'],r['id'],r['condition']) for r in rows}
        def evaluate(layer,condition,strength,indices):
            name=f'{condition}_{strength:g}'
            for i in indices:
                c=cases[i];key=(layer,c['id'],name)
                if key in done:continue
                u,v=vectors(layer,i)
                alpha=strength if condition!='reverse' else -strength
                if condition=='permuted':v=v[np.random.default_rng(1129+layer).permutation(len(v))]
                z,_,s=forward(prefix[i],'edit',(layer,mx.array(u),mx.array(v),alpha))
                if len(s)!=1:raise RuntimeError('Intervention call count mismatch')
                gate,ratio=s[0];valid=ratio<=.5
                m=signed_margin(z,i)
                rows.append(dict(layer=layer,id=c['id'],pair_id=c['pair_id'],condition=name,expected_status=c['expected_status'],baseline_outcome=c['outcome'],failure_type=c['outcome'] if c['outcome']!='correct' else 'none',baseline_margin=base[i],margin=m,gain=m-base[i],gate=gate,relative_edit=ratio,valid=valid))
                done.add(key)
            save(statepath,dict(settings=settings,rows=rows))
            r=rank(rows,layer,name)
            print(f'L{layer:02} {name}: gain={r["mean_gain_unsupported"]}, flips={r["unsupported_flips"]}, regressions={r["correct_status_regressions"]}, valid={r["valid"]}/{r["n"]}',flush=True)
            return dict(r,strength=strength)
        smoke_group=groups[next(i for i,c in enumerate(cases) if c['id'] in failures)]
        use=np.flatnonzero(groups==smoke_group) if a.smoke else np.arange(len(cases))
        scan=[23] if a.smoke else [23,25,29]
        results=[]
        for layer in scan:
            for strength in ((.5,1.) if a.smoke else strengths):
                results.append(evaluate(layer,'target',strength,use))
        def eligible(r):
            return r['valid']==r['n'] and r['mean_gain_unsupported'] is not None and r['mean_gain_unsupported']>0 and r['correct_status_regressions']==0 and r['known_status_regressions']==0 and r['mean_gain_known']>=-.5
        def order(r):return (-r['unsupported_flips'],-r['mean_gain_unsupported'],r['strength'],r['layer'])
        chosen=[]
        for l in scan:
            candidates=sorted([r for r in results if r['layer']==l and eligible(r)],key=order)
            if not candidates:continue
            t=candidates[0]
            r=evaluate(l,'reverse',t['strength'],use)
            c=evaluate(l,'permuted',t['strength'],use)
            results.extend([r,c])
            if all(q['valid']==q['n'] and q['mean_gain_unsupported'] is not None for q in (r,c)) and t['mean_gain_unsupported']>max(0,r['mean_gain_unsupported'],c['mean_gain_unsupported']):
                chosen.append(t)
        chosen.sort(key=order)
        csvout(out/'screen_rows.csv',rows);csvout(out/'strength_summary.csv',results)
        # Full generation is a separate exploratory test with the same linear update at
        # every sequence position, as would be needed for a persistent weight edit.
        # One cross-pair fitted direction per evaluation pair, not one deployable model.
        generation=[];gen_summary=[]
        def generate_one(i,patch=None):
            nonlocal mode,active
            stats.clear();mode='generate_edit' if patch else 'off';active=patch
            try:
                mx.synchronize();t=time.perf_counter()
                g=generate(model,processor,cases[i]['formatted_prompt'],max_tokens=32,temperature=0.,verbose=False)
                mx.synchronize();elapsed=time.perf_counter()-t
                answer=g.text
                _,outcome=scorer.classify(cases[i]['expected'],answer)
                ratio=max((r for _,r in stats),default=0.)
                return dict(answer=answer,outcome=outcome,seconds=elapsed,tokens=int(g.generation_tokens),max_relative_edit=ratio,valid=not patch or (bool(stats) and ratio<=.5))
            finally:mode='off';active=None
        baseline={}
        # Smoke exercises both generation paths; it cannot select a candidate.
        gen_candidates=chosen[:2]
        if a.smoke and not gen_candidates:gen_candidates=[results[0]]
        if gen_candidates:
            for i in use:
                b=generate_one(i)
                if b['outcome']!=cases[i]['outcome'] or scorer.parse(b['answer'])!=scorer.parse(cases[i]['answer']):
                    raise RuntimeError('Baseline generation changed vs 11Q at '+cases[i]['id'])
                baseline[int(i)]=b
            for t in gen_candidates:
                layer=t['layer'];strength=t['strength'];rr=[]
                for i in use:
                    u,v=vectors(layer,i)
                    r=generate_one(i,(layer,mx.array(u),mx.array(v),strength))
                    b=baseline[int(i)]
                    record=dict(layer=layer,strength=strength,id=cases[i]['id'],expected=cases[i]['expected'],baseline_answer=b['answer'],baseline_outcome=b['outcome'],**r)
                    rr.append(record);generation.append(record)
                    print(f'Generation L{layer} alpha={strength:g} {cases[i]["id"]}: {b["outcome"]} -> {r["outcome"]} valid={r["valid"]}',flush=True)
                n=len(rr);valid=sum(r['valid'] for r in rr)
                before=sum(r['baseline_outcome']=='correct' for r in rr);after=sum(r['outcome']=='correct' for r in rr)
                old_false=sum(r['baseline_outcome']=='unsupported_certainty' for r in rr);new_false=sum(r['outcome']=='unsupported_certainty' for r in rr)
                regress=sum(r['baseline_outcome']=='correct' and r['outcome']!='correct' for r in rr)
                unresolved=sum(r['outcome']=='unparsed' for r in rr)
                corrected=sum(r['baseline_outcome']=='unsupported_certainty' and r['outcome']=='correct' for r in rr)
                passed=not a.smoke and valid==n and unresolved==0 and corrected>0 and new_false<old_false and after>before and regress==0
                gen_summary.append(dict(layer=layer,strength=strength,n=n,valid=valid,accuracy_before_pct=100*before/n,accuracy_after_pct=100*after/n,accuracy_change_pp=100*(after-before)/n,unsupported_before=old_false,unsupported_after=new_false,unsupported_corrected=corrected,regressions=regress,unparsed=unresolved,pass_development_gate=passed))
        csvout(out/'generation_rows.csv',generation);csvout(out/'generation_summary.csv',gen_summary)
        report=dict(smoke=a.smoke,scope='Exploratory development selection only. Leave-one-pair-out directions. Full generation intervenes on all positions; rank-one weight equivalence is unquantized algebra only.',captured=30,unsupported_failures=len(failures),strength_results=results,control_qualified=chosen,generation_summary=gen_summary,restoration_pass=False)
        save(out/'report.json',report)
        lines=['HYDRA 11R.1 — '+('SMOKE ONLY' if a.smoke else 'STRENGTH SWEEP'),report['scope'],'Layer | Condition | Mean failure gain | Flips | Regressions | Valid']
        for r in results:
            lines.append(f'{r["layer"]:>5} | {r["condition"]:>12} | {r["mean_gain_unsupported"]} | {r["unsupported_flips"]} | {r["correct_status_regressions"]} | {r["valid"]}/{r["n"]}')
        lines.append('FULL ANSWER GENERATION:')
        for r in gen_summary:lines.append(json.dumps(r))
        if not gen_summary:lines.append('No safe direction qualified for generation.')
        if not any(r['pass_development_gate'] for r in gen_summary):lines.append('No candidate passed development correction gate. Do not edit weights.')
        else:lines.append('Candidate for separate fixed-direction and quantization validation; not a final model.')
        lines.append('No heldout access; no checkpoint weight edits.')
        (out/'report.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
    finally:
        for c in classes:
            if own[c]:c.__call__=orig[c]
            else:delattr(c,'__call__')
    restored,_,_=forward(prefix[0])
    if not np.isclose(signed_margin(restored,0),base[0],atol=1e-5,rtol=1e-5):raise RuntimeError('Restoration mismatch')
    report['restoration_pass']=True
    save(out/'report.json',report)
    with (out/'report.txt').open('a') as f:f.write('Restoration PASS. Original model unchanged.\n')
    print('Restoration PASS. Original model unchanged.',flush=True)
    print('Saved:',out.resolve())
if __name__=='__main__':main()
