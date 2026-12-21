"""Closed-world validation for each fresh server and the whole campaign."""
import json,sys,hashlib,statistics
from pathlib import Path
import tasks,prepare,readout,mtp_check,telemetry

DIGEST='596dff90b4f8f8cff2f16417f6faa4d3eaa16029b7b72d8f1b78517f431235e8'

def need(ok,why):
    if not ok: raise ValueError(why)

def load(p): return json.loads(p.read_text())

def save(p,x):
    tmp=p.with_suffix('.tmp')
    with tmp.open('x') as f: json.dump(x,f,indent=1,allow_nan=False)
    tmp.rename(p)

def roster():
    plan=prepare.prepare()
    need(not readout.validate_plan(plan),'bad plan')
    need(hashlib.sha256((json.dumps(plan,sort_keys=True,indent=2)+'\n').encode()).hexdigest()==DIGEST,'input plan changed')
    return plan

def audit(root,rep,label,kind):
    path=root/f'{label}-rep{rep}'
    n=1 if label=='chat' else int(label[1:])
    mtp_check.check(str(path)+'.log',n+1)
    probes,errors=readout.load_jsonl([str(path)+'.jsonl'])
    need(not errors and probes,'missing probe stream')
    for p in probes:
        need(p['rep']==rep and p['arm']==('chat_only' if label=='chat' else label) and p['mode']==('chat_only' if label=='chat' else 'loaded'),'wrong probe tags')
        need(p.get('data_origin',p.get('backend')) in (('real','nvidia','real_hardware') if kind=='nvidia' else ('mock','test','mock_fixture')),'probe origin')
    if label=='chat':
        c=load(root/f'chat-only-rep{rep}.json')
        t0,t1=c['t_win0'],c['t_win1']
        need(c['rep']==rep and c.get('status','complete')=='complete','baseline status')
        if kind=='nvidia': need(59.99<=t1-t0<=61,'baseline duration')
        stats=readout.summarise_probes(probes,t0,t1,'chat_only',rep,'chat_only')
        need(stats['valid_n']>=20 and not stats['malformed_n'],stats)
        return dict(rep=rep,arm=label,start=t0,end=t1,probes=stats)
    a=load(root/f'arm-{label}-rep{rep}.json'); jobs=prepare.job_list(8 if rep==100 else 240,rep)
    need(a.get('status')=='complete' and not a.get('not_run'), 'arm incomplete or out of memory')
    need((a['slots'],a['arm'],a['rep'],a['telemetry']['kind'])==(n,label,rep,kind),'wrong run')
    rec,_=readout.evaluate_arm(a,jobs,probes,True)
    need(rec['verdict']=='OK',(rec['invalid_reasons'],rec['incomplete_reasons']))
    t0,t1=a['t_arm0'],a['t_arm1']; samples=a['samples']
    need(samples[0]['t']<=t0<t1<=samples[-1]['t'] and all(0<q['t']-p['t']<=3 for p,q in zip(samples,samples[1:])), 'telemetry gap')
    need(abs(telemetry.integrate_joules(samples,t0,t1)-a['telemetry']['joules'])<0.01,'energy mismatch')
    log,errs=readout.load_jsonl([str(path)+'.events.jsonl'])
    need(not errs and log and log[-1]['ev']=='journal_end' and log[-1]['dropped']==0,'worker capture missing')
    need(all(e['seq']==i for i,e in enumerate(log,1)),'event gap')
    ends=[e for e in log if e['ev']=='job_end']
    need(len(ends)==len(jobs) and {e['job_id']:e['status'] for e in ends}=={s['job_id']:('verified' if s['verified'] else 'failed') for s in a['sessions']},'event mismatch')
    need(sum(e['ev']=='gpu' for e in log)==len(samples),'GPU event mismatch')
    need(sum(e['ev']=='request' for e in log)==sum(len(s['requests']) for s in a['sessions']),'request event mismatch')
    good=[]; events=[]
    for j,s in zip(jobs,a['sessions'],strict=True):
        need(all(s[k]==v for k,v in j.items()),'job order')
        need(all(r['http']==200 and not r['error'] for r in s['requests']),'request failure')
        folder=root/a['attempt_dir']/j['job_id']; f,seed=j['family'],j['seed']
        need(all((folder/k).read_text()==v for k,v in tasks.build(f,seed)[0].items()),'input changed')
        done=any(t['name']=='finish' and t['ok'] for t in s['tools'])
        if done: need(tasks.verify(str(folder),f,seed)==(s['verified'],s['fail_class']),'verifier mismatch')
        else: need(s['verified'] is False and s['fail_class'] in ('turn_budget','wall_budget','truncated','no_tool_call'),'invalid non-finish')
        if s['verified']: good.append(s['t1']-t0)
        events.extend([(s['t0'],1),(s['t1'],-1)])
    peak=active=0
    for _,d in sorted(events):
        active+=d;peak=max(active,peak)
    need(peak==n,'worker overlap')
    stats=readout.summarise_probes(probes,t0,t1,'loaded',rep,label)
    return dict(rep=rep,arm=label,start=t0,end=t1,verified=len(good),attempted=len(jobs),first=min(good),half=sorted(good)[119] if len(good)>=120 else None,rate=len(good)/(t1-t0),probes=stats)

def finish(root,kind):
    plan=roster();rows=[];ratios=[];loaded=[];chat=[]
    for b in plan:
        rep=b['rep'];rates={}
        for label in ['chat']+['S'+str(i) for i in b['order']]:
            x=audit(root,rep,label,kind)
            need(x==load(root/f'checked-{label}-rep{rep}.json'),'changed results')
            need(not rows or rows[-1]['end']<=x['start'],'out of order')
            rows.append(x)
            if label!='chat': rates[label]=x['rate']
            (chat if label=='chat' else loaded).append(str(root/f'{label}-rep{rep}.jsonl'))
        ratios.append(rates['S4']/rates['S1'])
    rc,s=readout.run_readout(str(root),'followup',loaded,chat,plan=plan)
    need(rc==0 and s['overall'] in ('READOUT_OK','READOUT_OK_PROBE_P95_WITHHELD') and s['data_origin']==('real_hardware' if kind=='nvidia' else 'mock_fixture'),(s['overall'],s['global_invalid_reasons'],s['global_incomplete_reasons']))
    s['audited']=rows;s['ratios_4_over_1']=ratios;s['median_ratio']=statistics.median(ratios)
    s['target_by_configuration']={}
    for label in ('chat','S1','S2','S4'):
        p=[x['probes'] for x in rows if x['arm']==label]
        s['target_by_configuration'][label]='exceeded' if any(x['error_n'] or (x['ttft_p95_s'] or 0)>1 for x in p) else 'unknown' if any(x['ttft_p95_s'] is None for x in p) else 'within'
    (root/'summary.md').write_text(readout.render_markdown(s));save(root/'summary.json',s)
    print(s['overall'],s['data_origin'],len(rows),'windows')

if __name__=='__main__':
    if sys.argv[1]=='plan':
        for b in roster(): print(b['rep'],*b['order'])
    else:
        root=Path(sys.argv[1]);kind=sys.argv[2];need(kind in ('nvidia','mock'),'origin')
        if len(sys.argv)==3: finish(root,kind)
        else:
            rep,label=int(sys.argv[3]),sys.argv[4]; x=audit(root,rep,label,kind)
            save(root/f'checked-{label}-rep{rep}.json',x);print('CHECKED',rep,label,x.get('verified'),x['probes']['valid_n'])
