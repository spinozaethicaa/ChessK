from engine import Position, search, DEFAULT_WEIGHTS


MOVE_SCORES = {}


def move_value(fen,move,teacher,stop):
    key = (fen,move,tuple(teacher))
    if key in MOVE_SCORES:
        return MOVE_SCORES[key]
    p = Position(fen)
    p.play(move)
    if not p.moves():
        value = 30000 if p.in_check() else 0
    elif p.drawn():
        value = 0
    else:
        result = search(p,time_ms=1000,max_depth=2,weights=teacher,should_stop=stop,cpu_budget=True)
        if stop() or result['depth'] < 2 and abs(result['score']) < 29000:
            return None
        value = -result['score']
    if len(MOVE_SCORES) >= 4096:
        MOVE_SCORES.clear()
    MOVE_SCORES[key] = value
    return value


def select_positions(items,limit=12):
    groups = {}
    for item in items:
        groups.setdefault(item.get('group','legacy'),[]).append(item)
    result = []
    for offset in range(limit):
        for rows in groups.values():
            if offset < len(rows):
                result.append(rows[offset])
                if len(result) == limit:
                    return result
    return result


def passes_audit(candidate,incumbent):
    return not candidate['cancelled'] and not incumbent['cancelled'] and candidate['tactics_solved'] >= incumbent['tactics_solved'] and candidate['regret_count'] >= 6 and candidate['regret_positions'] == incumbent['regret_positions'] and candidate['mean_regret_cp'] <= incumbent['mean_regret_cp']+5 and candidate['blunders'] <= incumbent['blunders']


TACTICS = [
    '7k/5Q2/6K1/8/8/8/8/8 w - - 0 1',
    '6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1',
    '8/8/8/8/8/6k1/5q2/7K b - - 0 1',
    '4r1k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1',
]


def audit(weights,items,stop=lambda:False,teacher_weights=None):
    solved = 0
    completed = 0
    agreement = 0
    compared = 0
    regrets = []
    regret_positions = []
    teacher = teacher_weights or DEFAULT_WEIGHTS
    for fen in TACTICS:
        if stop():
            return dict(cancelled=True)
        p = Position(fen)
        r = search(p,time_ms=1000,max_depth=2,weights=weights,should_stop=stop,cpu_budget=True)
        if not r['depth'] or stop():
            return dict(cancelled=True)
        p.play(r['move'])
        solved += int(p.in_check() and not p.moves())
        completed += 1
    for item in select_positions(items):
        if stop():
            return dict(cancelled=True)
        if not item.get('move'):
            continue
        r = search(Position(item['fen']),time_ms=1000,max_depth=2,weights=weights,should_stop=stop,cpu_budget=True)
        if r['depth'] != 2 or stop():
            continue
        agreement += int(r['move'] == item['move'])
        compared += 1
        reference = move_value(item['fen'],item['move'],teacher,stop)
        chosen = move_value(item['fen'],r['move'],teacher,stop)
        if reference is not None and chosen is not None:
            regrets.append(max(0,reference-chosen))
            regret_positions.append(item['fen'])
    return dict(cancelled=bool(stop()),tactics_solved=solved,tactics_total=completed,move_matches=agreement,move_count=compared,move_agreement=agreement/compared if compared else None,regret_count=len(regrets),regret_positions=regret_positions,mean_regret_cp=sum(regrets)/len(regrets) if regrets else None,blunders=sum(r>100 for r in regrets))


def arena(candidate,incumbent,starts,stop=lambda:False):
    points = 0.
    outcomes = []
    for fen in starts[:2]:
        for side in (1,-1):
            p = Position(fen)
            outcome = .5
            reason = 'move_limit'
            for ply in range(60):
                if stop():
                    return dict(cancelled=True)
                legal = p.moves()
                if not legal:
                    outcome = (0. if p.turn == side else 1.) if p.in_check() else .5
                    reason = 'checkmate' if p.in_check() else 'stalemate'
                    break
                if p.drawn():
                    reason = 'draw'
                    break
                r = search(p,time_ms=50,max_depth=2,weights=candidate if p.turn == side else incumbent,should_stop=stop,cpu_budget=True)
                if stop():
                    return dict(cancelled=True)
                p.play(r['move'])
            outcomes.append(dict(candidate_side=side,score=outcome,reason=reason))
            points += outcome
    return dict(cancelled=False,score=points/len(outcomes),games=len(outcomes),outcomes=outcomes,meaning='Small regression screen; not an Elo or strength estimate.')
