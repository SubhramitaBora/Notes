#!/usr/bin/env python3
"""Read Hydra 11P checkpoint; export measured performance, not quality scores."""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path


def summarize(rows):
    times = sorted(r['seconds'] for r in rows)
    first = [r['ttft'] for r in rows if r['ttft'] is not None]
    return dict(median=st.median(times), p95=times[math.ceil(.95*len(times))-1],
                tokens=st.mean(r['tokens'] for r in rows),
                tps=st.mean(r['tps'] for r in rows),
                first=st.median(first) if first else None,
                memory=max(r['peak_mib'] for r in rows),
                caps=sum(r['cap_hit'] for r in rows), n=len(rows), first_n=len(first))


def comparison(a,b):
    result=[]
    def add(label,key,unit='',digits=4):
        x,y=a[key],b[key]
        fmt=lambda v: 'N/A' if v is None else f'{v:.{digits}f}{unit}'
        if x is None or y is None or x==0:
            change='N/A (no baseline)' if x==0 else 'N/A'
        else:
            p=100*(y-x)/x
            change=f'{abs(p):.2f}% '+('reduction' if p<0 else 'increase' if p>0 else 'change')
        result.append([label,fmt(x),fmt(y),change])
    add('Median latency','median',' s'); add('P95 latency','p95',' s')
    add('Average output tokens','tokens',digits=2)
    result.append(['Speedup','1.00x',f'{a["median"]/b["median"]:.2f}x','Relative to before'])
    add('Tokens per second','tps',digits=2); add('Time to first text','first',' s')
    add('Peak MLX memory','memory',' MiB',2)
    add('Token-limit hits','caps',digits=0)
    result[-1][1]=f'{a["caps"]}/{a["n"]}'; result[-1][2]=f'{b["caps"]}/{b["n"]}'
    return result


def table(headers,rows):
    widths=[max(len(str(r[i])) for r in [headers]+rows) for i in range(len(headers))]
    line='+-'+'-+-'.join('-'*w for w in widths)+'-+'
    render=lambda r:'| '+' | '.join(str(v).ljust(w) for v,w in zip(r,widths))+' |'
    return '\n'.join([line,render(headers),line,*map(render,rows),line])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path); a=p.parse_args()
    state=json.loads((a.run/'checkpoint.json').read_text()); rows=state['rows']; meta=state['meta']
    if meta['smoke']: p.error('Smoke run is not a full benchmark. Select the 300-test run.')
    groups={k:[r for r in rows if r['condition']==k] for k in ('P0','P1','P2','P3','P4')}
    keys=lambda rr:{(r['id'],r['rep']) for r in rr}
    base=keys(groups['P0'])
    if len(rows)!=300 or len(base)!=60 or len({i for i,_ in base})!=20 or any(len(rr)!=60 or keys(rr)!=base for rr in groups.values()):
        p.error('Incomplete or unmatched benchmark; expected 20 questions x 3 repetitions x 5 conditions.')
    if any({rep for i,rep in base if i==qid}!={1,2,3} for qid,_ in base): p.error('Invalid repetitions')
    for r in rows:
        for key in ('seconds','tokens','tps','peak_mib','cap_hit','ttft'):
            v=r[key]
            if key=='ttft' and v is None: continue
            if not isinstance(v,(int,float)) or not math.isfinite(v) or v<0: p.error(f'Invalid {key}')
        if r['seconds']<=0 or r['cap_hit'] not in (0,1): p.error('Invalid latency or cap flag')
    s={k:summarize(rr) for k,rr in groups.items()}
    lines=['HYDRA 11P | MANAGER PERFORMANCE REPORT',f'Source: {a.run.resolve() / "checkpoint.json"}',
           '20 questions x 3 repetitions x 5 conditions = 300 executions',
           f'Model: {meta.get("model","Not recorded")}', '']
    sections=[('Combined optimization','P0','P3'),('Concise generation only','P0','P1'),('Weight editing only','P0','P2'),('Additional patch under concise prompting','P1','P3'),('MLX prefill optimization','P0','P4')]
    csv_rows=[]
    for title,x,y in sections:
        rr=comparison(s[x],s[y]); lines.extend([title,table(['Metric',f'Before ({x})',f'After ({y})','Change'],rr),''])
        lines.append(f'First text observed: {s[x]["first_n"]}/60 before; {s[y]["first_n"]}/60 after.\n')
        csv_rows.extend([[title,x,y,*r] for r in rr])
    lines.extend(['INTERPRETATION AND LIMITATIONS',
        'P3 combines a reversible weight patch and concise prompting; its gain is not weight-only.',
        'P0 vs P2 measures weight-only performance; P1 vs P3 measures the incremental patch effect.',
        'Speedup is median response completion time ratio, not per-token acceleration.',
        'Tokens per second includes prefill; first text is a TTFT proxy; peak MLX memory is not total system RAM.',
        'Token-limit hits indicate reaching the cap, not confirmed truncation.',
        'Semantic quality and hallucination reduction are not established by this report.',
        'Original choice accuracy omitted because the initial parser missed formatted choices.',
        'Repeated measurements are not independent questions; no statistical significance claimed.',
        f'Patch target: {meta.get("patch","Not recorded")}; actual delta: {meta.get("actual_delta","Not recorded")}',
        'No inference, weight changes or source-file changes performed.'])
    report='\n'.join(lines)+'\n'; txt=a.run/'manager_metrics.txt'; out=a.run/'manager_metrics.csv'
    txt.write_text(report,encoding='utf-8')
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['Comparison','Before configuration','After configuration','Metric','Before','After','Change']); w.writerows(csv_rows)
    print(report); print('Saved:',txt); print('Saved:',out)

if __name__=='__main__': main()
