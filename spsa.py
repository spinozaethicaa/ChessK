import math
import random


ETA=.1
STABILITY=200.
ALPHA=.602
GAMMA=.101
DEV_ELO0=0.
DEV_ELO1=30.
DEV_BOUND=math.log(.95/.05)
CORE=(5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23)
PHASE=(29,30,31,37,38,39,40,41,42,43)


def tuning_spec(module,baseline):
    spec=[]
    def add(slot,name,c,low,high,integer=False):
        spec.append(dict(slot=slot,name=name,c=float(c),low=float(low),high=float(high),integer=integer))
    for j,name in zip((1,2,3,4),('knight','bishop','rook','queen')):
        add(j,'material.'+name,10,baseline[j]*.75,baseline[j]*1.25)
    for j in CORE:
        add(j,f'eval.{j}',max(5.,abs(baseline[j])*.15),-250,250)
    for j in PHASE:
        add(j,f'eval.endgame.{j}',6,-250,250)
    for j,name in zip(range(144,152),('mobility_knight','mobility_bishop','mobility_rook','mobility_queen','king_attack','mop_up','unstoppable_passer','pawn_attacked_piece')):
        add(j,'dynamic.'+name,max(1.,abs(baseline[j])*.15),-40,40)
    if hasattr(module,'EXTRA_NAMES'):
        for i,name in enumerate(module.EXTRA_NAMES):
            add(module.EXTRA_OPEN+i,'extra.'+name,6,-150,150)
            add(module.EXTRA_END+i,'extra.endgame.'+name,6,-150,150)
    if hasattr(module,'network_loaded') and module.network_loaded():
        add(172,'nnue.scale',10,0,200)
    if hasattr(module,'SEARCH_SLOTS'):
        for slot,name,default,(low,high) in zip(module.SEARCH_SLOTS,module.SEARCH_NAMES,module.SEARCH_DEFAULTS,module.SEARCH_LIMITS):
            add(slot,'search.'+name,max(.7,default*.12),low,high,True)
    return spec


def initial_theta(spec,weights,module):
    current=module.search_parameters(weights) if hasattr(module,'search_parameters') else None
    theta=[]
    for row in spec:
        value=weights[row['slot']] if row['slot']<len(weights) else 0.
        if row['integer'] and not value and current is not None:
            value=float(current[module.SEARCH_SLOTS.index(row['slot'])])
        theta.append(min(row['high'],max(row['low'],value)))
    return theta


def apply_theta(weights,spec,theta):
    result=list(weights)
    for row,value in zip(spec,theta):
        value=min(row['high'],max(row['low'],value))
        result[row['slot']]=float(round(value)) if row['integer'] else round(value,3)
    return result


def schedule(k):
    return ETA/(1+k/STABILITY)**ALPHA,1/(1+k)**GAMMA


def perturbation(seed,k,size):
    rng=random.Random(seed*1000003+k)
    return [1 if rng.random()<.5 else -1 for _ in range(size)]


def perturbed(spec,theta,delta,c_scale):
    plus=[min(row['high'],max(row['low'],t+row['c']*c_scale*d)) for row,t,d in zip(spec,theta,delta)]
    minus=[min(row['high'],max(row['low'],t-row['c']*c_scale*d)) for row,t,d in zip(spec,theta,delta)]
    return plus,minus


def update(spec,theta,delta,result,eta):
    return [min(row['high'],max(row['low'],t+eta*row['c']*d*result/2)) for row,t,d in zip(spec,theta,delta)]


def score_to_elo(score):
    score=min(.999,max(.001,score))
    return -400*math.log10(1/score-1)


def elo_to_score(elo):
    return 1/(1+10**(-elo/400))


def sprt(pairs,elo0=DEV_ELO0,elo1=DEV_ELO1):
    n=len(pairs)
    if n<2:
        return dict(pairs=n,score=.5,elo=0.,se=.5,llr=0.)
    mean=sum(pairs)/n
    variance=max(.005,sum((x-mean)**2 for x in pairs)/(n-1))
    s0,s1=elo_to_score(elo0),elo_to_score(elo1)
    llr=n*(mean*(s1-s0)-(s1*s1-s0*s0)/2)/variance
    return dict(pairs=n,score=mean,elo=score_to_elo(mean),se=math.sqrt(variance/n),llr=llr)


def sprt_decision(stats,max_pairs):
    if stats['llr']>=DEV_BOUND:
        return 'accepted',f"LLR {stats['llr']:.2f} >= {DEV_BOUND:.2f}: evidence favours +{DEV_ELO1:g} Elo over +{DEV_ELO0:g}."
    if stats['llr']<=-DEV_BOUND:
        return 'rejected',f"LLR {stats['llr']:.2f} <= {-DEV_BOUND:.2f}: evidence favours no gain."
    if stats['pairs']>=max_pairs:
        return 'rejected',f"Inconclusive after {stats['pairs']} pairs (LLR {stats['llr']:.2f}); the dev base is kept."
    return 'continue','Inconclusive; more pairs needed.'


def movers(spec,before,after,top=5):
    rows=sorted(((abs(b-a)/row['c'],row['name'],a,b) for row,a,b in zip(spec,before,after)),reverse=True)[:top]
    return [dict(name=name,before=round(a,2),after=round(b,2),steps=round(step,2)) for step,name,a,b in rows if step>0]
