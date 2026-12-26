"""Partition physical CPU cores, then sample scheduler counters at phase boundaries."""
import os, time
from pathlib import Path
import psutil

def read(p, fallback=''):
    try: return Path(p).read_text().strip()
    except OSError: return fallback

def plan():
    current=sorted(os.sched_getaffinity(0))
    cores={}
    for c in current:
        d=Path(f'/sys/devices/system/cpu/cpu{c}')
        node=next((q.name for q in d.glob('node[0-9]*')), 'node0')
        key=(node,read(d/'topology/physical_package_id'),read(d/'topology/core_id',str(c)))
        cores.setdefault(key,[]).append(c)
    groups=[cores[k] for k in sorted(cores,key=lambda t:(t[0],t[1],int(t[2])))]
    n,i=int(os.environ["LANES"]),int(os.environ["LANE"])
    part=groups[i*len(groups)//n:(i+1)*len(groups)//n]
    assert len(part)>=4
    api=min(4,max(1,len(part)//5))
    flatten=lambda g:sorted(c for row in g for c in row)
    return dict(client=part[0],api=flatten(part[1:api+1]),engine=flatten(part[api+1:]),
                lane=flatten(part),system=current,physical=part,
                model=next((r.split(':',1)[1].strip() for r in read('/proc/cpuinfo').splitlines() if r.startswith('model name')),'unknown'))

def bind(server,sets,how):
    # Restore the original scheduler domain for deployment checks.
    tree=psutil.Process(server.pid)
    roles={'client':[psutil.Process()],'api':[tree],'engine':tree.children(recursive=True)}
    actual={}
    for role,processes in roles.items():
        mask=sets[role if how=='pin' else how]
        counts=[0,0]
        for pr in processes:
            for p in Path('/proc',str(pr.pid),'task').glob('[0-9]*'):
                try:
                    tid=int(p.name)
                    os.sched_setaffinity(tid,mask)
                    counts[0]+=1
                    counts[1]+=os.sched_getaffinity(tid)==set(mask)
                except ProcessLookupError: pass
        actual[role]=counts
    return actual

def snapshot(server):
    proc=psutil.Process(server.pid)
    stats={}
    for name,pids in [('api',[proc]),('client',[psutil.Process()]),('engine',proc.children(recursive=True))]:
        total=[0]*7
        for p in pids:
            for t in Path('/proc',str(p.pid),'task').glob('[0-9]*'):
                sched=read(t/'schedstat').split()
                if len(sched)!=3: continue
                v=[int(i) for i in sched]
                counts={s.split(':')[0]:int(s.split(':')[1]) for s in read(t/'status').splitlines() if 'ctxt_switches:' in s}
                mig=next((int(s.split(':')[1]) for s in read(t/'sched').splitlines() if s.startswith('se.nr_migrations') and ':' in s),0)
                row=v+[counts.get('voluntary_ctxt_switches',0),counts.get('nonvoluntary_ctxt_switches',0),mig,1]
                total=[x+y for x,y in zip(total,row)]
        stats[name]=total
    stats.update(t=time.monotonic_ns(),mhz=psutil.cpu_freq().current if psutil.cpu_freq() else None,load=os.getloadavg()[0],cgroup=read('/sys/fs/cgroup/cpu.stat'))
    return stats
