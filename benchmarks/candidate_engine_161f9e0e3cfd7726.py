import time
from dataclasses import dataclass

START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
DEFAULT_WEIGHTS = [100., 320., 335., 500., 950., 8., 12., 16.]+[0.]*152
OFFSETS = {2: (-33,-31,-18,-14,14,18,31,33), 3: (-17,-15,15,17), 4: (-16,-1,1,16), 5: (-17,-16,-15,-1,1,15,16,17), 6: (-17,-16,-15,-1,1,15,16,17)}
SQUARES = tuple(s for s in range(128) if not s & 0x88)
SEARCH_VALUES = (0,100,320,330,500,950,20000)
SEARCH_SLOT = 152
SEARCH_NAMES = ('reverse_futility','futility_1','futility_2','late_moves_1','late_moves_2','delta_margin','reduction_index','aspiration')
SEARCH_DEFAULTS = (120,200,400,8,14,200,4,40)
SEARCH_LIMITS = ((40,300),(60,500),(120,900),(3,30),(5,40),(50,600),(2,12),(15,150))


def search_parameters(weights):
    values = list(weights[SEARCH_SLOT:SEARCH_SLOT+8])
    values += [0.]*(8-len(values))
    return tuple(int(round(min(high,max(low,value)))) if value else default for value,default,(low,high) in zip(values,SEARCH_DEFAULTS,SEARCH_LIMITS))


def square_name(s):
    return 'abcdefgh'[s & 7] + str(8-(s >> 4))


def square_index(s):
    return (8-int(s[1]))*16 + 'abcdefgh'.index(s[0])


@dataclass(slots=True)
class Move:
    start: int
    end: int
    captured: int = 0
    promotion: int = 0
    ep: bool = False
    castle: bool = False
    double: bool = False

    def uci(self):
        return square_name(self.start)+square_name(self.end)+(' pnbrqk'[self.promotion] if self.promotion else '')


class Position:
    def __init__(self, fen=START):
        rows, turn, castle, ep, half, full = fen.split()
        self.board = [0]*128
        if len(rows.split('/')) != 8:
            raise ValueError('Geçersiz FEN')
        for r, row in enumerate(rows.split('/')):
            f = 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                else:
                    if f >= 8:
                        raise ValueError('Geçersiz FEN')
                    self.board[r*16+f] = (1 if ch.isupper() else -1)*' pnbrqk'.index(ch.lower())
                    f += 1
            if f != 8:
                raise ValueError('Geçersiz FEN')
        if self.board.count(6) != 1 or self.board.count(-6) != 1:
            raise ValueError('Geçersiz şah sayısı')
        self.turn = 1 if turn == 'w' else -1
        self.castle = '' if castle == '-' else castle
        self.ep = -1 if ep == '-' else square_index(ep)
        self.half, self.full = int(half), int(full)
        self.history, self.keys = [], []
        self.kings = {1:self.board.index(6),-1:self.board.index(-6)}
        self.keys.append(self.key())

    def fen(self):
        rows = []
        for r in range(8):
            row, empty = '', 0
            for f in range(8):
                p = self.board[r*16+f]
                if not p:
                    empty += 1
                else:
                    if empty:
                        row += str(empty)
                    empty = 0
                    ch = ' pnbrqk'[abs(p)]
                    row += ch.upper() if p > 0 else ch
            if empty:
                row += str(empty)
            rows.append(row)
        return f"{'/'.join(rows)} {'w' if self.turn == 1 else 'b'} {self.castle or '-'} {square_name(self.ep) if self.ep >= 0 else '-'} {self.half} {self.full}"

    def key(self):
        return (tuple(self.board), self.turn, self.castle, self.ep)

    def attacked(self, s, by):
        b = self.board
        for d in ((15,17) if by == 1 else (-15,-17)):
            if not (s+d) & 0x88 and b[s+d] == by:
                return True
        for d in OFFSETS[2]:
            if not (s+d) & 0x88 and b[s+d] == by*2:
                return True
        for d in OFFSETS[5]:
            t, n = s+d, 1
            while not t & 0x88:
                p = b[t]
                if p:
                    a = abs(p)
                    if p*by > 0 and (a == 5 or n == 1 and a == 6 or a == 3 and abs(d) not in (1,16) or a == 4 and abs(d) in (1,16)):
                        return True
                    break
                t += d
                n += 1
        return False

    def in_check(self, side=None):
        side = self.turn if side is None else side
        return self.attacked(self.kings[side], -side)

    def pseudo(self, captures=False):
        moves, b, side = [], self.board, self.turn

        def add(s, t, **kw):
            if abs(b[t]) == 6:
                return
            if abs(b[s]) == 1 and t >> 4 in (0,7):
                moves.extend(Move(s,t,b[t],promotion=p,**kw) for p in (5,4,3,2))
            else:
                moves.append(Move(s,t,b[t],**kw))

        for s in SQUARES:
            p = b[s]
            if p*side <= 0:
                continue
            a = abs(p)
            if a == 1:
                d, t = -16*side, s-16*side
                if not t & 0x88 and not b[t] and (not captures or t >> 4 in (0,7)):
                    add(s,t)
                    if not captures and s >> 4 == (6 if side == 1 else 1) and not b[t+d]:
                        add(s,t+d,double=True)
                for dx in (-1,1):
                    t = s+d+dx
                    if t & 0x88:
                        continue
                    if b[t]*side < 0:
                        add(s,t)
                    elif t == self.ep:
                        moves.append(Move(s,t,-side,ep=True))
            else:
                for d in OFFSETS[a]:
                    t = s+d
                    while not t & 0x88:
                        if b[t]*side > 0:
                            break
                        if not captures or b[t]:
                            add(s,t)
                        if b[t] or a in (2,6):
                            break
                        t += d
                if a == 6 and not captures and s == (116 if side == 1 else 4) and not self.attacked(s,-side):
                    if ('K' if side == 1 else 'k') in self.castle and b[s+3] == side*4 and not b[s+1] and not b[s+2] and not self.attacked(s+1,-side) and not self.attacked(s+2,-side):
                        add(s,s+2,castle=True)
                    if ('Q' if side == 1 else 'q') in self.castle and b[s-4] == side*4 and not b[s-1] and not b[s-2] and not b[s-3] and not self.attacked(s-1,-side) and not self.attacked(s-2,-side):
                        add(s,s-2,castle=True)
        return moves

    def make(self,m):
        b, side, piece = self.board, self.turn, self.board[m.start]
        self.history.append((m,piece,self.castle,self.ep,self.half,self.full))
        b[m.end], b[m.start] = side*(m.promotion or abs(piece)), 0
        if m.ep:
            b[m.end+16*side] = 0
        if m.castle:
            right = m.end > m.start
            b[m.start+(1 if right else -1)] = side*4
            b[m.start+(3 if right else -4)] = 0
        if abs(piece) == 6:
            self.kings[side] = m.end
            for c in ('KQ' if side == 1 else 'kq'):
                self.castle = self.castle.replace(c,'')
        for s,c in ((0,'q'),(7,'k'),(112,'Q'),(119,'K')):
            if m.start == s or m.end == s:
                self.castle = self.castle.replace(c,'')
        self.ep = (m.start+m.end)//2 if m.double else -1
        self.half = 0 if abs(piece) == 1 or m.captured else self.half+1
        self.full += side == -1
        self.turn = -side
        self.keys.append(self.key())

    def undo(self):
        if not self.history:
            return None
        m,piece,self.castle,self.ep,self.half,self.full = self.history.pop()
        self.turn = -self.turn
        self.board[m.start], self.board[m.end] = piece, 0 if m.ep else m.captured
        if abs(piece) == 6:
            self.kings[self.turn] = m.start
        if m.ep:
            self.board[m.end+16*self.turn] = -self.turn
        if m.castle:
            right = m.end > m.start
            self.board[m.start+(3 if right else -4)] = self.turn*4
            self.board[m.start+(1 if right else -1)] = 0
        self.keys.pop()
        return m

    def moves(self,captures=False):
        result, side = [], self.turn
        for m in self.pseudo(captures):
            self.make(m)
            if not self.in_check(side):
                result.append(m)
            self.undo()
        return result

    def play(self,text):
        m = next((m for m in self.moves() if m.uci() == text),None)
        if m:
            self.make(m)
        return m

    def drawn(self):
        if self.half >= 100 or self.keys.count(self.keys[-1]) >= 3:
            return True
        count,knights,colors = 0,0,0
        for s in SQUARES:
            a = abs(self.board[s])
            if a in (1,4,5):
                return False
            if a in (2,3):
                count += 1
                if a == 2:
                    knights += 1
                else:
                    colors |= 1 << (((s >> 4)+(s & 7))%2)
        return count <= 1 or not knights and colors in (1,2)

    def status(self):
        moves = self.moves()
        if not moves:
            return 'mate' if self.in_check() else 'stalemate'
        return 'draw' if self.drawn() else 'check' if self.in_check() else 'playing'

    def san(self,m):
        a = abs(self.board[m.start])
        if m.castle:
            text = 'O-O' if m.end > m.start else 'O-O-O'
        else:
            text = '' if a == 1 else ' PNBRQK'[a]
            others = [x for x in self.moves() if x.start != m.start and x.end == m.end and abs(self.board[x.start]) == a]
            if a != 1 and others:
                text += square_name(m.start)[0] if all((x.start & 7) != (m.start & 7) for x in others) else square_name(m.start)[1] if all((x.start >> 4) != (m.start >> 4) for x in others) else square_name(m.start)
            if m.captured:
                text += (square_name(m.start)[0] if a == 1 else '')+'x'
            text += square_name(m.end)
            if m.promotion:
                text += '='+ ' PNBRQK'[m.promotion]
        self.make(m)
        if self.in_check():
            text += '+' if self.moves() else '#'
        self.undo()
        return text


def features(pos,extended=True):
    f = [0.]*(160 if extended else 8)
    material = sum((0,1,3,3,5,9,0)[abs(pos.board[s])] for s in SQUARES)
    pawns = [[s for s in SQUARES if pos.board[s] == side] for side in (1,-1)] if extended else None
    files = [[sum(s & 7 == file for s in group) for file in range(8)] for group in pawns] if extended else None
    bishops = [0,0]
    for s in SQUARES:
        p = pos.board[s]
        if not p:
            continue
        side, a, file = (1 if p > 0 else -1),abs(p),s & 7
        rank = 7-(s >> 4) if side == 1 else s >> 4
        center = 3.5-(abs(file-3.5)+abs((s >> 4)-3.5))/2
        if a < 6:
            f[a-1] += side
        if a == 1:
            f[5] += side*(rank-1)*.65
            f[6] += side*center*.3
        if a in (2,3):
            f[6] += side*center
        if a == 6:
            f[7] += side*(center if material < 12 else -rank*.7+(2 if file in (2,6) and rank == 0 else 0))
        if not extended:
            continue
        f[48+(a-1)*16+(rank//2)*4+min(file,7-file)] += side
        c = 0 if side == 1 else 1
        if a == 2:
            f[8] += side*center
        if a == 3:
            f[9] += side*center
            bishops[c] += 1
        if a in (2,3) and rank == 0:
            f[20] -= side
        if a == 4:
            f[10] += side*rank/7
            if not files[c][file]:
                f[13 if not files[1-c][file] else 14] += side
            if rank == 6:
                f[21] += side
        if a == 5:
            f[11] += side*center
        if a == 1:
            ahead = any(abs((t & 7)-file) <= 1 and ((t >> 4)-(s >> 4))*side < 0 for t in pawns[1-c])
            if not ahead:
                f[15] += side*(rank/6)**2
            if not (files[c][file-1] if file else 0) and not (files[c][file+1] if file < 7 else 0):
                f[16] -= side
            if files[c][file] > 1:
                f[17] -= side*(files[c][file]-1)/files[c][file]
            if any(abs((t & 7)-file) == 1 and abs((t >> 4)-(s >> 4)) <= 1 for t in pawns[c]):
                f[18] += side
            if file in (3,4) and rank in (3,4):
                f[23] += side
        if a == 6:
            if material >= 12:
                f[19] += side*sum(abs((t & 7)-file) <= 1 and (t >> 4) == (s >> 4)-side for t in pawns[c])
            else:
                f[22] += side*center
    if extended:
        f[12] = int(bishops[0] >= 2)-int(bishops[1] >= 2)
        phase = 1-min(1.,material/78)
        f[24:48] = [x*phase for x in f[:24]]
        from benchmarks.candidate_fast_161f9e0e3cfd7726 import dynamic_features
        f[144:] = dynamic_features(pos)
    return f


def feature_bias(f):
    return round(f[12]*25+f[17]*14+f[16]*10)


def evaluate(pos,weights=None,plan=None):
    from benchmarks.candidate_fast_161f9e0e3cfd7726 import compile_weights,evaluate_position
    if plan is None:
        selected = weights or DEFAULT_WEIGHTS
        plan = compile_weights(tuple(selected)+tuple([0.]*(160-len(selected))))
    return evaluate_position(pos,plan)


def search(pos,time_ms=1500,max_depth=12,weights=None,on_info=None,should_stop=None,cpu_budget=False):
    weights = weights or DEFAULT_WEIGHTS
    from benchmarks.candidate_fast_161f9e0e3cfd7726 import compile_weights
    evaluation_plan = compile_weights(tuple(weights)+tuple([0.]*(160-len(weights))))
    start = time.perf_counter()
    budget_clock = time.thread_time if cpu_budget else time.perf_counter
    deadline = budget_clock()+time_ms/1000
    nodes, completed, best_score = 0,0,0
    signature = tuple(weights)
    context = getattr(pos,'search_context',None)
    if context is None or context[0] != signature:
        context = (signature,{},{},{})
        pos.search_context = context
    tt,evaluations,history = context[1:]
    infos,killers = [],{}
    extension_limit = 2
    reverse_margin,futility_1,futility_2,late_1,late_2,delta_margin,reduction_index,aspiration = search_parameters(weights)
    futility_margins = (0,futility_1,futility_2)
    late_moves = (999,late_1,late_2)
    if len(pos.keys) != len(set(pos.keys)):
        tt.clear()
    if history and max(history.values())>12000:
        for key in history:
            history[key] //= 2

    def code(m):
        return (m.start << 10)|(m.end << 3)|m.promotion

    def order(moves,hash_move=None,ply=0):
        board,turn,kill = pos.board,pos.turn,killers.get(ply,())
        return sorted(moves,key=lambda m:(100000 if code(m) == hash_move else 0)+(10000+abs(m.captured)*100-abs(board[m.start])*10 if m.captured else 7000 if (m.start,m.end) in kill else min(6000,history.get((turn,m.start,m.end),0)))+(8000 if m.promotion else 0),reverse=True)

    def static():
        key = pos.keys[-1][0]
        value = evaluations.get(key)
        if value is None:
            value = evaluate(pos,weights,evaluation_plan)
            if len(evaluations) >= 16000:
                evaluations.clear()
            evaluations[key] = value
        return value*pos.turn

    def has_legal_move():
        side = pos.turn
        for move in pos.pseudo():
            pos.make(move)
            valid = not pos.in_check(side)
            pos.undo()
            if valid:
                return True
        return False

    def repeated():
        keys = pos.keys
        current = keys[-1]
        index = len(keys)-3
        floor = max(0,len(keys)-1-pos.half)
        while index >= floor:
            if keys[index] == current:
                return True
            index -= 2
        return False

    def insufficient():
        count,knights,colors = 0,0,0
        board = pos.board
        for s in SQUARES:
            a = board[s]
            if a:
                a = a if a > 0 else -a
                if a == 1 or a == 4 or a == 5:
                    return False
                if a == 2 or a == 3:
                    count += 1
                    if a == 2:
                        knights += 1
                    else:
                        colors |= 1 << (((s >> 4)+(s & 7))%2)
        return count <= 1 or not knights and colors in (1,2)

    def negamax(depth,alpha,beta,ply,qleft=5,allow_null=True):
        nonlocal nodes
        nodes += 1
        if nodes%64 == 0 and (budget_clock() >= deadline or should_stop and should_stop()):
            raise TimeoutError
        if ply and (pos.half >= 100 or repeated() or insufficient()):
            return 0
        check = pos.in_check()
        if check and depth > 0 and ply < extension_limit:
            depth += 1
        key = (pos.keys[-1],pos.half)
        entry = tt.get(key)
        original = alpha
        if depth > 0 and entry and entry[0] >= depth and pos.half < 80:
            value = entry[1]
            value = value-ply if value > 29000 else value+ply if value < -29000 else value
            if entry[3] == 0 or entry[3] == 1 and value >= beta or entry[3] == 2 and value <= alpha:
                return value
        pv = beta-alpha > 1
        stand = 0
        if depth <= 0 and not check:
            stand = static()
            if stand >= beta:
                return beta
            alpha = max(alpha,stand)
            if qleft <= 0:
                return alpha
        if ply >= 40:
            return static()
        futile = False
        if depth > 0 and not check and not pv and abs(beta) < 29000:
            stand = static()
            if depth <= 3 and stand-reverse_margin*depth >= beta:
                return stand
            if allow_null and depth >= 3 and stand >= beta:
                major = sum(1 for s in SQUARES if pos.board[s]*pos.turn > 0 and 2 <= abs(pos.board[s]) <= 5)
                if major >= 2:
                    old_turn,old_ep,old_half = pos.turn,pos.ep,pos.half
                    pos.turn,pos.ep,pos.half = -pos.turn,-1,0
                    pos.keys.append(pos.key())
                    try:
                        value = -negamax(depth-3,-beta,-beta+1,ply+1,qleft,False)
                    finally:
                        pos.keys.pop()
                        pos.turn,pos.ep,pos.half = old_turn,old_ep,old_half
                    if value >= beta and abs(value) < 29000:
                        return beta
            if depth <= 2 and abs(alpha) < 29000 and stand+futility_margins[depth] <= alpha:
                futile = True
        captures_only = depth <= 0 and not check
        moves = pos.pseudo(captures_only)
        chosen,legal_count = None,0
        side = pos.turn
        board = pos.board
        kill = killers.get(ply,())
        late_limit = late_moves[depth] if 0 < depth <= 2 and not pv and not check else 999
        for m in order(moves,entry[2] if entry else None,ply):
            if captures_only and not m.promotion:
                victim = SEARCH_VALUES[abs(m.captured)]
                if stand+victim+delta_margin <= alpha:
                    continue
                if SEARCH_VALUES[abs(board[m.start])] > victim and pos.attacked(m.end,-side):
                    continue
            pos.make(m)
            if pos.in_check(side):
                pos.undo()
                continue
            legal_count += 1
            quiet = not m.captured and not m.promotion
            gives_check = None
            if quiet and legal_count > 1 and (futile or legal_count > late_limit):
                gives_check = pos.in_check()
                if not gives_check:
                    pos.undo()
                    continue
            try:
                if legal_count == 1 or depth <= 1:
                    value = -negamax(depth-1,-beta,-alpha,ply+1,qleft-1 if depth <= 0 else qleft)
                else:
                    reduced = depth >= 3 and legal_count >= reduction_index and not check and quiet and (m.start,m.end) not in kill
                    if reduced:
                        if gives_check is None:
                            gives_check = pos.in_check()
                        reduced = not gives_check
                    reduction = (2 if depth >= 6 and legal_count >= 10 else 1) if reduced else 0
                    value = -negamax(depth-1-reduction,-alpha-1,-alpha,ply+1,qleft)
                    if reduction and value > alpha:
                        value = -negamax(depth-1,-alpha-1,-alpha,ply+1,qleft)
                    if alpha < value < beta:
                        value = -negamax(depth-1,-beta,-alpha,ply+1,qleft)
            finally:
                pos.undo()
            if value > alpha:
                alpha,chosen = value,code(m)
            if alpha >= beta:
                if depth > 0 and not m.captured and not m.promotion:
                    move_key = (m.start,m.end)
                    killers[ply] = [move_key]+[k for k in killers.get(ply,()) if k != move_key][:1]
                    history[(pos.turn,m.start,m.end)] = history.get((pos.turn,m.start,m.end),0)+depth*depth
                break
        if not legal_count:
            if check:
                return -30000+ply
            return 0 if not captures_only or not has_legal_move() else alpha
        if depth > 0:
            if len(tt) > 50000:
                tt.clear()
            score = alpha+ply if alpha > 29000 else alpha-ply if alpha < -29000 else alpha
            tt[key] = (depth,score,chosen,1 if alpha >= beta else 0 if alpha > original else 2)
        return alpha

    root = pos.moves()
    if not root or pos.drawn():
        return dict(move=None,score=0,nodes=0,depth=0,elapsed=0,infos=[])
    best = root[0]
    for depth in range(1,max_depth+1):
        extension_limit = 2*depth
        candidate = best
        window = aspiration if depth >= 3 else 32000
        try:
            while True:
                lower = max(-32000,best_score-window)
                upper = min(32000,best_score+window)
                alpha = lower
                for index,m in enumerate(order(root,code(candidate))):
                    if budget_clock() >= deadline or should_stop and should_stop():
                        raise TimeoutError
                    pos.make(m)
                    try:
                        if index == 0 or depth == 1:
                            score = -negamax(depth-1,-upper,-alpha,1)
                        else:
                            score = -negamax(depth-1,-alpha-1,-alpha,1)
                            if alpha < score < upper:
                                score = -negamax(depth-1,-upper,-alpha,1)
                    finally:
                        pos.undo()
                    if score > alpha:
                        alpha,candidate = score,m
                    if alpha >= upper:
                        break
                if lower < alpha < upper:
                    break
                window *= 4
        except TimeoutError:
            break
        best,best_score,completed = candidate,alpha,depth
        info = dict(depth=depth,score=best_score,nodes=nodes,move=best.uci(),elapsed=round((time.perf_counter()-start)*1000))
        infos.append(info)
        if on_info:
            on_info(info)
        if abs(best_score) > 29000 or budget_clock() >= deadline:
            break
    return dict(move=best.uci(),score=best_score,nodes=nodes,depth=completed,elapsed=round((time.perf_counter()-start)*1000),infos=infos)


def perft(pos,depth):
    if depth == 0:
        return 1
    n = 0
    for m in pos.moves():
        pos.make(m)
        n += perft(pos,depth-1)
        pos.undo()
    return n


def from_moves(moves):
    if not isinstance(moves,list) or len(moves) > 1500:
        raise ValueError('Geçersiz hamle listesi')
    pos, records = Position(),[]
    for text in moves:
        m = next((m for m in pos.moves() if m.uci() == text),None)
        if m is None:
            raise ValueError(f'Geçersiz hamle: {text}')
        san = pos.san(m)
        pos.make(m)
        records.append(dict(uci=text,san=san))
    return pos,records


def state(pos,records):
    status = pos.status()
    return dict(fen=pos.fen(),board=pos.board,turn=pos.turn,status=status,check=pos.board.index(pos.turn*6) if pos.in_check() else None,legal=[dict(uci=m.uci(),start=m.start,end=m.end,promotion=m.promotion) for m in pos.moves()] if status in ('playing','check') else [],records=records,score=evaluate(pos))
