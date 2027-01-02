"""Preserve ConceptNet's pairwise potentials on a binary CPT network."""
from math import isfinite

from reference import parse

from ..conceptnet import measure
from ..workloads import timed
from .loopy import OPTIONS


def expressions(source,target,edges,*,observe=False):
    """Each additional parent predicts a copy constrained equal to the child."""
    first = {b for _,_,a,b,_ in edges if a==source}
    if source in first or target in first or target==source or not first:
        raise ValueError('invalid root or unmasked target')
    names = {source:'X0'}
    tables = ['(CPT X0 () ((Point 0.5)))' if observe else '(CPT X0 () ((Row R0 (0) (stv 1 1))))']
    ids,copies,seen = [],[],set()
    for i,rel,a,b,c in edges:
        if (rel!='IsA' or type(i)!=int or i<=0 or i in ids or not 0<=c<=1 or
                a not in names or (a!=source and (a not in first or b in first or b==source))
                or (a,b) in seen):
            raise ValueError('expected unique stamped, ordered two-hop IsA links')
        seen.add((a,b))
        ids.append(i)
        repeated = b in names
        child = names.setdefault(b,'X'+str(len(names)))
        out = f'Copy{i}' if repeated else child
        tables.append(f'(CPT {out} ({names[a]}) ((Point 0.02) (Row R{i} ({i}) (stv 1 {c}))))')
        if repeated:
            # Summing out Copy with Same=1 multiplies the original potential
            # into the joint, with one parameter draw and one original stamp.
            tables.append(f'(CPT Same{i} ({child} {out}) ((Point 1) (Point 0) (Point 0) (Point 1)))')
            copies.append(i)
    if target not in names:
        raise ValueError('unretrieved target')
    goal = names[target]
    if observe:
        ids.append(0)
    else:
        ids.insert(0,0)
    observations = ('(X0 1 0) ' if observe else '')+' '.join(f'(Same{i} 1 {-i})' for i in copies)
    inputs = f'({" ".join(tables)}) {goal} ({observations})'
    ids.extend(-i for i in copies)
    return goal,ids,(f'(SOBP.run {inputs})',f'(SOLBP.run {inputs} {OPTIONS})')


def posterior(method,goal,ids,ms,result,*,observe=False):
    row = dict(ms=ms)
    if isinstance(result,str):
        row['status'] = result
        return row
    if method=='SOLBP':
        tag,status,k,dm,dv,support,covariance,result = result
        if tag!='SOLBP' or bool(result)!=(status=='Converged'):
            raise ValueError('invalid SOLBP output')
        row.update(status=status,sweeps=int(k),dm=dm,dv=dv,support=support,covariance=covariance)
        if not result:
            return row
    tag,name,params,stamps,status,(moment,m,v) = result
    expected = [f'R{i}' for i in ids if i>0 or (i==0 and not observe)]
    if (tag!='Posterior' or name!=goal or status!='Ok' or moment!='M' or stamps!=ids
            or params!=expected or not isfinite(v)
            or not 0<=m<=1 or not 0<=v<=m*(1-m)+1e-12):
        raise ValueError('invalid posterior or changed provenance')
    row.setdefault('status',status)
    row.update(mean=m,variance=v,ids=ids)
    return row


def solve(execute,jobs):
    """Run all four methods on each full neighborhood in one bounded batch."""
    specs = [expressions(*job) for job in jobs]
    answers = iter(timed(execute,[q for _,_,pair in specs for q in pair],True))
    rows = []
    for (goal,ids,_),base in zip(specs,measure(execute,jobs)):
        proof = base['pln']
        native = dict(ms=base['pln_ms'],proof=proof,status='Ok' if proof else 'Abstain')
        bp = dict(ms=base['bp_ms'],status=base['bp_status'],sweeps=int(base['sweeps']))
        if bp['status']=='Converged':
            bp['mean'] = base['bp']
        row = dict(cycles=sum(i<0 for i in ids),PLN=native,BP=bp)
        for method in ('SOBP','SOLBP'):
            row[method] = posterior(method,goal,ids,*next(answers))
        rows.append(row)
    return rows


def clamped(execute,jobs):
    """Use an observed root instead of an incoming point-mass message."""
    specs = [expressions(*job,observe=True) for job in jobs]
    answers = timed(execute,[pair[1] for _,_,pair in specs],True)
    return [posterior('SOLBP',goal,ids,*answer,observe=True)
            for (goal,ids,_),answer in zip(specs,answers)]


def rejection_trace(execute,extension,jobs):
    """Replay failures with one print on the existing covariance rejection branch."""
    marker = '(M $p $v) InvalidCovariance))'
    if extension.count(marker)!=1:
        raise ValueError('unexpected SOLBP covariance guard')
    traced = extension.replace(marker,
        '(M $p $v) (progn (println! (Outside $p $v)) InvalidCovariance)))')
    probes = [f'!(println! (Replay {i} {expressions(*j)[2][1]}))' for i,j in enumerate(jobs)]
    out = execute('rejected',traced+'\n'+'\n'.join(probes),False)
    rows,events = [],[]
    for line in out.splitlines():
        if line.startswith('(Outside '):
            events.append(parse(line)[1:])
        if line.startswith('(Replay '):
            _,i,result = parse(line)
            if i!=len(rows) or result[:2]!=['SOLBP','InvalidCovariance'] or not events:
                raise ValueError('failed to reproduce covariance rejection')
            p,v = events[0]
            rows.append(dict(sweeps=int(result[2]),mean=p,variance=v,bound=p*(1-p)))
            events.clear()
    if len(rows)!=len(jobs) or events:
        raise ValueError('incomplete covariance trace')
    return rows
