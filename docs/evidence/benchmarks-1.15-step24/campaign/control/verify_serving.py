"""Rescore serving choices from monotonic client-received events after the two measured JVMs finish."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT=Path('/private/tmp/step24')
RUN=Path('/private/tmp/step24-serving/results')


def write(path, rows):
    with path.open('w',newline='') as f:
        c=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        c.writeheader()
        c.writerows(rows)


def p95(xs):
    return sorted(xs)[math.ceil(.95*len(xs))-1]


def load(source):
    folder=Path(json.loads((RUN/source/'latest.json').read_text())['attempt'])
    trials=defaultdict(lambda:defaultdict(list))
    groups={}
    for r in csv.DictReader((folder/'groups.csv').open()):
        if int(r['block'])<0:continue
        key=(r['trace'],r['arm'],source,int(r['block']))
        assert key not in groups
        groups[key]=(int(r['start']),int(r['end']))
    for r in csv.DictReader((folder/'events.csv').open()):
        if int(r['block'])<0:continue
        key=(r['trace'],r['arm'],source,int(r['block']))
        values=[int(r[x]) for x in ('arrival','admission','work_begin','logits_ready','server_released','client_received')]
        assert values==sorted(values)
        trials[key][int(r['user'])].append((int(r['step']),values[0],values[-1]))
    outcomes={}
    for key,us in trials.items():
        start,end=groups[key]
        first=[];last=[];intervals=[]
        for u in sorted(us):
            traj=sorted(us[u])
            assert [t[0] for t in traj]==list(range(24))
            assert len({t[1] for t in traj})==1
            arrival=traj[0][1]
            times=[t[-1] for t in traj]
            assert times==sorted(times)
            first.append((times[0]-arrival)/1e6)
            last.append((times[-1]-arrival)/1e6)
            intervals.extend((b-a)/1e6 for a,b in zip(times,times[1:]))
        assert min(t[1] for v in us.values() for t in v)==start and max(t[2] for v in us.values() for t in v)==end
        outcomes[key]=(first,last,intervals,(end-start)/1e6)
    assert outcomes.keys()==groups.keys()
    return outcomes


def main():
    result=load('primary')|load('confirm');trials=[];summaries=[]
    for (trace,arm,source,block),(first,last,interval,duration) in result.items():
        ref=result[(trace,'independent',source,block)]
        trials.append(dict(trace=trace,arm=arm,process=source,block=block,first_arriver_ms=first[0],
            mean_first_ms=mean(first),group_ms=duration,positions_per_second=24000*len(first)/duration,
            first_arriver_saved_ms=ref[0][0]-first[0],mean_first_saved_ms=mean(ref[0])-mean(first),group_saved_ms=ref[-1]-duration))
    for trace,arm in sorted({(r['trace'],r['arm']) for r in trials}):
        tt=[r for r in trials if (r['trace'],r['arm'])==(trace,arm)]
        assert len(tt)==8
        obs=[v for k,v in result.items() if k[:2]==(trace,arm)]
        first=[t for x,_,_,_ in obs for t in x]; later=[t for _,_,x,_ in obs for t in x]
        summaries.append(dict(trace=trace,arm=arm,pairs=len(tt),user_first_p50_ms=median(first),user_first_p95_ms=p95(first),
            interval_p95_ms=p95(later),first_arriver_mean_saved_ms=mean(r['first_arriver_saved_ms'] for r in tt),
            first_arriver_wins=sum(r['first_arriver_saved_ms']>0 for r in tt),group_mean_saved_ms=mean(r['group_saved_ms'] for r in tt),
            group_wins=sum(r['group_saved_ms']>0 for r in tt),positions_per_s=24000*len(obs[0][0])/mean(r['group_ms'] for r in tt)))
    folder=ROOT/'audit'
    folder.mkdir(exist_ok=True)
    write(folder/'serving-trials.csv',trials)
    write(folder/'serving-summary.csv',summaries)
    print(f'Validated {len(result)} serving trials and {len(summaries)} scenario/arm summaries.')


if __name__=='__main__':main()
