import math
import random
import time
from dataclasses import dataclass

START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
DEFAULT_WEIGHTS = [100., 320., 335., 500., 950., 8., 12., 16.]+[0.]*184
WEIGHT_COUNT = len(DEFAULT_WEIGHTS)
EXTRA_NAMES = ('threats_minor','threats_rook','hanging','king_open_files','pawn_storm','king_zone_attacks','passed_free','passed_supported','rook_behind_passer','outpost_knight','outpost_bishop','passer_king_race')
EXTRA_OPEN = 160
EXTRA_END = 176
OFFSETS = {2: (-33,-31,-18,-14,14,18,31,33), 3: (-17,-15,15,17), 4: (-16,-1,1,16), 5: (-17,-16,-15,-1,1,15,16,17), 6: (-17,-16,-15,-1,1,15,16,17)}
SQUARES = tuple(s for s in range(128) if not s & 0x88)
SEARCH_VALUES = (0,100,320,330,500,950,20000)
SEE_VALUES = (0,100,320,330,500,950,20000)
_ZOBRIST = random.Random(0x4D454E444F5441)
ZOBRIST_PIECES = tuple(tuple(_ZOBRIST.getrandbits(62) if not s & 0x88 else 0 for s in range(128)) for _ in range(13))
ZOBRIST_TURN = _ZOBRIST.getrandbits(62)
ZOBRIST_CASTLE = {c:_ZOBRIST.getrandbits(62) for c in 'KQkq'}
ZOBRIST_EP = tuple(_ZOBRIST.getrandbits(62) for _ in range(8))
_CASTLE_HASHES = {}


def castle_hash(rights):
    value = _CASTLE_HASHES.get(rights)
    if value is None:
        value = 0
        for c in rights:
            value ^= ZOBRIST_CASTLE[c]
        _CASTLE_HASHES[rights] = value
    return value
SEARCH_SLOT = 152
SEARCH_SLOTS = (152,153,154,155,156,157,158,159,188,189,190,191)
SEARCH_NAMES = ('reverse_futility','futility_1','futility_2','late_moves_1','late_moves_2','delta_margin','reduction_index','aspiration','lazy_margin','lmr_divisor','probcut_margin','singular_margin')
SEARCH_DEFAULTS = (120,200,400,8,14,200,4,40,180,225,200,2)
SEARCH_LIMITS = ((40,300),(60,500),(120,900),(3,30),(5,40),(50,600),(2,12),(15,150),(40,1000),(120,500),(80,500),(1,6))
_LMR_TABLES = {}


class Tablebase:
    def __init__(self,folder):
        self.tables = {}
        for kind,name in ((5,'kqk'),(4,'krk'),(1,'kpk')):
            path = folder/(name+'.bin')
            if path.is_file() and path.stat().st_size == 524288:
                self.tables[kind] = path.read_bytes()
        self.max_pieces = 3 if self.tables else 0

    def probe(self,pos):
        if pos.count != 3:
            return None
        board = pos.board
        white_king = black_king = square = -1
        kind = colour = 0
        for s in SQUARES:
            p = board[s]
            if p:
                if p == 6:
                    white_king = s
                elif p == -6:
                    black_king = s
                else:
                    kind,colour,square = (p,1,s) if p > 0 else (-p,-1,s)
        table = self.tables.get(kind)
        if table is None:
            return None
        if colour == 1:
            strong,weak,piece = (white_king>>4)*8+(white_king&7),(black_king>>4)*8+(black_king&7),(square>>4)*8+(square&7)
            stm = 0 if pos.turn == 1 else 1
        else:
            strong,weak,piece = (7-(black_king>>4))*8+(black_king&7),(7-(white_king>>4))*8+(white_king&7),(7-(square>>4))*8+(square&7)
            stm = 0 if pos.turn == -1 else 1
        value = table[((strong*64+weak)*64+piece)*2+stm]
        if not value:
            return 0
        return 30001-value if stm == 0 else value-30001


def load_tablebase():
    from pathlib import Path
    here = Path(__file__).resolve().parent
    for folder in (here/'tablebases',here/'benchmarks'/'tablebases'):
        if folder.is_dir():
            base = Tablebase(folder)
            if base.tables:
                return base
    return None


TABLEBASE = load_tablebase()


def reduction_table(divisor):
    table = _LMR_TABLES.get(divisor)
    if table is None:
        table = tuple(tuple(int(.75+math.log(d)*math.log(n)/(divisor/100)) if d and n else 0 for n in range(64)) for d in range(64))
        _LMR_TABLES[divisor] = table
    return table


def network_loaded():
    from fast_eval import NETWORK
    return NETWORK is not None


def search_parameters(weights):
    values = [weights[slot] if slot < len(weights) else 0. for slot in SEARCH_SLOTS]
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
        self.board_hash = 0
        self.count = 0
        for s in SQUARES:
            if self.board[s]:
                self.board_hash ^= ZOBRIST_PIECES[self.board[s]+6][s]
                self.count += 1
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
        return self.board_hash ^ (ZOBRIST_TURN if self.turn == -1 else 0) ^ castle_hash(self.castle) ^ (ZOBRIST_EP[self.ep & 7] if self.ep >= 0 else 0)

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

    def pinned(self):
        side, b = self.turn, self.board
        king = self.kings[side]
        result = set()
        for d in OFFSETS[5]:
            t, own = king+d, -1
            while not t & 0x88:
                p = b[t]
                if p:
                    if p*side > 0:
                        if own >= 0:
                            break
                        own = t
                    else:
                        if own >= 0:
                            a = p if p > 0 else -p
                            if a == 5 or a == 4 and d in (-16,-1,1,16) or a == 3 and d in (-17,-15,15,17):
                                result.add(own)
                        break
                t += d
        return result

    def pseudo(self, captures=False, quiet=False):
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
                if not t & 0x88 and not b[t] and (not captures or t >> 4 in (0,7)) and not (quiet and t >> 4 in (0,7)):
                    add(s,t)
                    if not captures and s >> 4 == (6 if side == 1 else 1) and not b[t+d]:
                        add(s,t+d,double=True)
                if quiet:
                    continue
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
                        if (not captures or b[t]) and not (quiet and b[t]):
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
        self.history.append((m,piece,self.castle,self.ep,self.half,self.full,self.board_hash))
        placed = side*(m.promotion or abs(piece))
        h = self.board_hash ^ ZOBRIST_PIECES[piece+6][m.start] ^ ZOBRIST_PIECES[placed+6][m.end]
        if b[m.end]:
            h ^= ZOBRIST_PIECES[b[m.end]+6][m.end]
            self.count -= 1
        b[m.end], b[m.start] = placed, 0
        if m.ep:
            self.count -= 1
            h ^= ZOBRIST_PIECES[6-side][m.end+16*side]
            b[m.end+16*side] = 0
        if m.castle:
            right = m.end > m.start
            rook = ZOBRIST_PIECES[side*4+6]
            h ^= rook[m.start+(1 if right else -1)] ^ rook[m.start+(3 if right else -4)]
            b[m.start+(1 if right else -1)] = side*4
            b[m.start+(3 if right else -4)] = 0
        self.board_hash = h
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
        m,piece,self.castle,self.ep,self.half,self.full,self.board_hash = self.history.pop()
        if m.captured:
            self.count += 1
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
        result, side, b = [], self.turn, self.board
        check = self.in_check()
        pins = () if check else self.pinned()
        for m in self.pseudo(captures):
            if not check and not m.ep and b[m.start] != 6*side and m.start not in pins:
                result.append(m)
                continue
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


def least_attacker(b,target,side,removed):
    for d in ((15,17) if side == 1 else (-15,-17)):
        t = target+d
        if not t & 0x88 and b[t] == side and t not in removed:
            return 1,t
    for d in OFFSETS[2]:
        t = target+d
        if not t & 0x88 and b[t] == 2*side and t not in removed:
            return 2,t
    best_value,best = 99999,(0,-1)
    for d in OFFSETS[5]:
        diagonal = d in (-17,-15,15,17)
        t,n = target+d,1
        while not t & 0x88:
            p = b[t]
            if p and t not in removed:
                if p*side > 0:
                    a = p if p > 0 else -p
                    if (a == 5 or a == 3 and diagonal or a == 4 and not diagonal or a == 6 and n == 1) and SEE_VALUES[a] < best_value:
                        best_value,best = SEE_VALUES[a],(a,t)
                break
            t += d
            n += 1
    return best


def see(pos,m):
    b = pos.board
    side = pos.turn
    target = m.end
    gains = [100 if m.ep else SEE_VALUES[abs(m.captured)]]
    removed = {m.start}
    if m.ep:
        removed.add(target+16*side)
    on_square = SEE_VALUES[m.promotion or abs(b[m.start])]
    turn = -side
    while True:
        attacker,square = least_attacker(b,target,turn,removed)
        if not attacker:
            break
        gains.append(on_square-gains[-1])
        if attacker == 6 and least_attacker(b,target,-turn,removed | {square})[0]:
            gains.pop()
            break
        on_square = SEE_VALUES[attacker]
        removed.add(square)
        turn = -turn
    while len(gains) > 1:
        last = gains.pop()
        gains[-1] = -max(-gains[-1],last)
    return gains[0]


def features(pos,extended=True):
    f = [0.]*(WEIGHT_COUNT if extended else 8)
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
        from fast_eval import dynamic_features
        extra = [0.]*len(EXTRA_NAMES)
        f[144:160] = dynamic_features(pos,None,None,extra)
        f[EXTRA_OPEN:EXTRA_OPEN+len(extra)] = extra
        f[EXTRA_END:EXTRA_END+len(extra)] = [x*phase for x in extra]
    return f


def feature_bias(f):
    return round(f[12]*25+f[17]*14+f[16]*10)


def evaluate(pos,weights=None,plan=None):
    from fast_eval import compile_weights,evaluate_position
    if plan is None:
        selected = weights or DEFAULT_WEIGHTS
        plan = compile_weights(tuple(selected)+tuple([0.]*(WEIGHT_COUNT-len(selected))))
    return evaluate_position(pos,plan)


def search(pos,time_ms=1500,max_depth=12,weights=None,on_info=None,should_stop=None,cpu_budget=False,soft_ms=None,root_moves=None):
    weights = weights or DEFAULT_WEIGHTS
    from fast_eval import compile_weights,evaluate_lazy
    evaluation_plan = compile_weights(tuple(weights)+tuple([0.]*(WEIGHT_COUNT-len(weights))))
    start = time.perf_counter()
    budget_clock = time.thread_time if cpu_budget else time.perf_counter
    deadline = budget_clock()+time_ms/1000
    nodes, completed, best_score = 0,0,0
    signature = tuple(weights)
    context = getattr(pos,'search_context',None)
    if context is None or context[0] != signature or len(context) < 7:
        context = (signature,{},{},{},{},{},[0])
        pos.search_context = context
    tt,evaluations,history,counters,continuation,generation = context[1:]
    generation[0] += 1
    current_generation = generation[0]
    tablebase = TABLEBASE
    infos,killers = [],{}
    extension_limit = 2
    reverse_margin,futility_1,futility_2,late_1,late_2,delta_margin,reduction_index,aspiration,lazy_margin,lmr_divisor,probcut_margin,singular_margin = search_parameters(weights)
    lmr = reduction_table(lmr_divisor)
    futility_margins = (0,futility_1,futility_2)
    late_moves = (999,late_1,late_2)
    if len(pos.keys) != len(set(pos.keys)):
        tt.clear()
    if history and max(history.values())>12000:
        for key in history:
            history[key] //= 2
    if continuation and max(continuation.values())>12000:
        for key in continuation:
            continuation[key] //= 2

    def code(m):
        return (m.start << 10)|(m.end << 3)|m.promotion

    def order(moves,hash_move=None,ply=0):
        board,turn,kill = pos.board,pos.turn,killers.get(ply,())
        if pos.history:
            last = pos.history[-1]
            counter = counters.get((last[0].start,last[0].end))
            prev_piece,prev_end = last[1],last[0].end
        else:
            counter,prev_piece,prev_end = None,0,0
        def score(m):
            value = 100000 if code(m) == hash_move else 0
            if m.captured:
                value += 10000+abs(m.captured)*100-abs(board[m.start])*10
            elif (m.start,m.end) in kill:
                value += 7000
            elif counter == (m.start,m.end):
                value += 6500
            else:
                value += min(6000,history.get((turn,m.start,m.end),0)+continuation.get((prev_piece,prev_end,board[m.start],m.end),0)//2)
            if m.promotion:
                value += 8000
            return value
        return sorted(moves,key=score,reverse=True)

    def static():
        key = pos.board_hash
        value = evaluations.get(key)
        if value is None:
            value = evaluate(pos,weights,evaluation_plan)
            if len(evaluations) >= 60000:
                evaluations.clear()
            evaluations[key] = value
        return value*pos.turn

    def static_lazy(alpha,beta):
        key = pos.board_hash
        value = evaluations.get(key)
        if value is None:
            low,high = (alpha,beta) if pos.turn == 1 else (-beta,-alpha)
            value,exact = evaluate_lazy(pos,evaluation_plan,low,high,lazy_margin)
            if exact:
                if len(evaluations) >= 60000:
                    evaluations.clear()
                evaluations[key] = value
        return value*pos.turn

    def staged(hash_move,ply):
        captures = pos.pseudo(True)
        quiets = None
        first = None
        if hash_move is not None:
            for m in captures:
                if code(m) == hash_move:
                    first = m
                    break
            if first is None:
                quiets = pos.pseudo(False,True)
                for m in quiets:
                    if code(m) == hash_move:
                        first = m
                        break
        if first is not None:
            yield first
        for m in order(captures,None,ply):
            if m is not first:
                yield m
        if quiets is None:
            quiets = pos.pseudo(False,True)
        for m in order(quiets,None,ply):
            if m is not first:
                yield m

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

    def negamax(depth,alpha,beta,ply,qleft=5,allow_null=True,excluded=None):
        nonlocal nodes
        nodes += 1
        if nodes%64 == 0 and (budget_clock() >= deadline or should_stop and should_stop()):
            raise TimeoutError
        if ply and (pos.half >= 100 or repeated() or insufficient()):
            return 0
        if tablebase is not None and ply and pos.count <= tablebase.max_pieces:
            known = tablebase.probe(pos)
            if known is not None:
                return known-ply if known > 29000 else known+ply if known < -29000 else known
        check = pos.in_check()
        if check and depth > 0 and ply < extension_limit:
            depth += 1
        key = (pos.keys[-1],pos.half)
        entry = tt.get(key)
        original = alpha
        if excluded is None and depth > 0 and entry and entry[0] >= depth and pos.half < 80:
            value = entry[1]
            value = value-ply if value > 29000 else value+ply if value < -29000 else value
            if entry[3] == 0 or entry[3] == 1 and value >= beta or entry[3] == 2 and value <= alpha:
                return value
        pv = beta-alpha > 1
        stand = 0
        if depth <= 0 and not check:
            stand = static_lazy(alpha,beta)
            if stand >= beta:
                return beta
            alpha = max(alpha,stand)
            if qleft <= 0:
                return alpha
        if ply >= 40:
            return static()
        futile = False
        if depth > 0 and not check and not pv and abs(beta) < 29000 and excluded is None:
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
            if depth >= 5:
                cut = beta+probcut_margin
                side = pos.turn
                for m in pos.pseudo(True):
                    if m.promotion or see(pos,m) < cut-stand:
                        continue
                    pos.make(m)
                    if pos.in_check(side):
                        pos.undo()
                        continue
                    try:
                        value = -negamax(depth-4,-cut,-cut+1,ply+1,qleft)
                    finally:
                        pos.undo()
                    if value >= cut:
                        return value
            if depth <= 2 and abs(alpha) < 29000 and stand+futility_margins[depth] <= alpha:
                futile = True
        captures_only = depth <= 0 and not check
        hash_move = entry[2] if entry else None
        if captures_only:
            candidates = order(pos.pseudo(True),hash_move,ply)
        elif check:
            candidates = order(pos.pseudo(),hash_move,ply)
        else:
            candidates = staged(hash_move,ply)
        singular = False
        if excluded is None and ply and depth >= 6 and entry and hash_move is not None and entry[0] >= depth-3 and entry[3] in (0,1) and abs(entry[1]) < 29000:
            target = entry[1]-singular_margin*depth
            if negamax(depth//2,target-1,target,ply,qleft,False,hash_move) < target:
                singular = True
        chosen,legal_count = None,0
        side = pos.turn
        board = pos.board
        king_piece = 6*side
        pins = None
        kill = killers.get(ply,())
        last = pos.history[-1] if pos.history else None
        late_limit = late_moves[depth] if 0 < depth <= 2 and not pv and not check else 999
        for m in candidates:
            if excluded is not None and code(m) == excluded:
                continue
            mover = board[m.start]
            if captures_only and not m.promotion:
                victim = SEARCH_VALUES[abs(m.captured)]
                if stand+victim+delta_margin <= alpha:
                    continue
                if SEARCH_VALUES[abs(mover)] > victim and see(pos,m) < 0:
                    continue
            if check or m.ep or mover == king_piece:
                pos.make(m)
                if pos.in_check(side):
                    pos.undo()
                    continue
            else:
                if pins is None:
                    pins = pos.pinned()
                pos.make(m)
                if m.start in pins and pos.in_check(side):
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
                extension = 1 if singular and hash_move is not None and code(m) == hash_move else 0
                if legal_count == 1 or depth <= 1:
                    value = -negamax(depth-1+extension,-beta,-alpha,ply+1,qleft-1 if depth <= 0 else qleft)
                else:
                    reduced = depth >= 3 and legal_count >= reduction_index and not check and quiet and (m.start,m.end) not in kill
                    if reduced:
                        if gives_check is None:
                            gives_check = pos.in_check()
                        reduced = not gives_check
                    reduction = 0
                    if reduced:
                        reduction = max(1,lmr[min(depth,63)][min(legal_count,63)]-(1 if pv else 0))
                        reduction = min(reduction,depth-2)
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
                    if last is not None:
                        counters[(last[0].start,last[0].end)] = move_key
                        follow = (last[1],last[0].end,mover,m.end)
                        continuation[follow] = continuation.get(follow,0)+depth*depth
                break
        if not legal_count:
            if check:
                return -30000+ply
            return 0 if not captures_only or not has_legal_move() else alpha
        if depth > 0 and excluded is None:
            if len(tt) > 120000:
                tt.clear()
            score = alpha+ply if alpha > 29000 else alpha-ply if alpha < -29000 else alpha
            flag = 1 if alpha >= beta else 0 if alpha > original else 2
            old = tt.get(key)
            if old is None or len(old) < 5 or old[4] != current_generation or depth >= old[0]-1 or flag == 0:
                tt[key] = (depth,score,chosen,flag,current_generation)
        return alpha

    root = pos.moves()
    if root_moves is not None:
        root = [m for m in root if m.uci() in root_moves]
    if not root or pos.drawn():
        return dict(move=None,score=0,nodes=0,depth=0,elapsed=0,infos=[],pv=[])

    def principal_variation(first,limit=10):
        line,made = [first.uci()],0
        pos.make(first)
        made += 1
        try:
            seen = {pos.keys[-1]}
            while len(line) < limit:
                entry = tt.get((pos.keys[-1],pos.half))
                if not entry or entry[2] is None:
                    break
                move = next((m for m in pos.moves() if code(m) == entry[2]),None)
                if move is None:
                    break
                pos.make(move)
                made += 1
                if pos.keys[-1] in seen:
                    break
                seen.add(pos.keys[-1])
                line.append(move.uci())
        finally:
            for _ in range(made):
                pos.undo()
        return line
    best = root[0]
    soft_deadline = budget_clock()+soft_ms/1000 if soft_ms else None
    stable,previous_best,previous_score = 0,None,None
    if soft_ms and len(root) == 1:
        max_depth = 1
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
        info = dict(depth=depth,score=best_score,nodes=nodes,move=best.uci(),elapsed=round((time.perf_counter()-start)*1000),pv=principal_variation(best))
        infos.append(info)
        if on_info:
            on_info(info)
        if abs(best_score) > 29000 or budget_clock() >= deadline:
            break
        if soft_deadline is not None:
            stable = stable+1 if previous_best is not None and best.uci() == previous_best and best_score >= previous_score-30 else 0
            previous_best,previous_score = best.uci(),best_score
            if budget_clock() >= soft_deadline and stable >= 1:
                break
    return dict(move=best.uci(),score=best_score,nodes=nodes,depth=completed,elapsed=round((time.perf_counter()-start)*1000),infos=infos,pv=infos[-1]['pv'] if infos else [best.uci()])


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
