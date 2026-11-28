from functools import lru_cache
from nnue_net import NETWORK


DELTAS = (-17,-16,-15,-1,1,15,16,17)
PIECE_RAYS = {3:(0,2,5,7),4:(1,3,4,6),5:tuple(range(8))}


def ray_mask(square,delta):
    result = 0
    square += delta
    while not square&0x88:
        result |= 1<<square
        square += delta
    return result


RAYS = tuple(tuple(ray_mask(s,d) if not s&0x88 else 0 for d in DELTAS) for s in range(128))
KNIGHT_MASKS = tuple(sum(1<<(s+d) for d in (-33,-31,-18,-14,14,18,31,33) if not (s+d)&0x88) if not s&0x88 else 0 for s in range(128))
KING_ZONES = tuple(sum(1<<(s+d) for d in (0,)+DELTAS if not (s+d)&0x88) if not s&0x88 else 0 for s in range(128))


PAWN_ATTACKS = (
    tuple(sum(1<<t for t in (s-17,s-15) if 0<=t<128 and not t&0x88) if not s&0x88 else 0 for s in range(128)),
    tuple(sum(1<<t for t in (s+15,s+17) if 0<=t<128 and not t&0x88) if not s&0x88 else 0 for s in range(128)),
)
SQUARE_LIST = tuple(s for s in range(128) if not s&0x88)
PIECE_VALUES = (0,100,320,335,500,950,0,0,0,0,0,0,0)
ZONE_WEIGHTS = (0,0,2,2,3,5)
SLIDER_MASKS = {a:tuple(sum(RAYS[s][d] for d in PIECE_RAYS[a]) if not s&0x88 else 0 for s in range(128)) for a in (3,4,5)}
SLIDER_CACHE = {}
SLIDER_CACHE_LIMIT = 200000
MATERIAL_UNITS = (0,1,3,3,5,9,0,0,0,0,0,0,0,0,0,9,5,3,3,1)
SLIDER_RAYS = {a:tuple((d,DELTAS[d]>0) for d in PIECE_RAYS[a]) for a in (3,4,5)}


KNIGHT_TARGETS = tuple(tuple(s+d for d in (-33,-31,-18,-14,14,18,31,33) if not (s+d)&0x88) if not s&0x88 else () for s in range(128))
KING_TARGETS = tuple(tuple(s+d for d in (-17,-16,-15,-1,1,15,16,17) if not (s+d)&0x88) if not s&0x88 else () for s in range(128))
ZONE_SETS = tuple(frozenset((s,)+KING_TARGETS[s]) if not s&0x88 else frozenset() for s in range(128))
SLIDE_DIRECTIONS = {3:(-17,-15,15,17),4:(-16,-1,1,16),5:(-17,-16,-15,-1,1,15,16,17)}


def dynamic_features(pos,active=None,pieces=None,extra=None):
    board = pos.board
    if pieces is None:
        pieces = [(board[s],s) for s in SQUARE_LIST if board[s]]
    need_attacks = active is None or any(active[:5]) or active[7] or extra is not None
    need_passed = active is None or active[6]
    white_king = black_king = 0
    material_white = material_black = 0
    queen_white = queen_black = False
    white_pawns = []
    black_pawns = []
    officers = []
    values = PIECE_VALUES
    pawn_white = [0]*128
    pawn_black = [0]*128
    for p,s in pieces:
        if p>0:
            material_white += values[p]
            if p==1:
                white_pawns.append(s)
                if s>=17 and not (s-17)&0x88:
                    pawn_white[s-17] = 1
                if s>=15 and not (s-15)&0x88:
                    pawn_white[s-15] = 1
            elif p==6:
                white_king = s
            else:
                if p==5:
                    queen_white = True
                officers.append((p,s,p,1,0))
        else:
            material_black += values[-p]
            if p==-1:
                black_pawns.append(s)
                if s+15<128 and not (s+15)&0x88:
                    pawn_black[s+15] = 1
                if s+17<128 and not (s+17)&0x88:
                    pawn_black[s+17] = 1
            elif p==-6:
                black_king = s
            else:
                if p==-5:
                    queen_black = True
                officers.append((p,s,-p,-1,1))
    f = [0.]*16
    maps = None
    if extra is not None:
        maps = ([0]*128,[0]*128,[0]*128,[0]*128,[0]*128,[0]*128)
    if need_attacks:
        pressure = [0,0]
        attackers = [0,0]
        zone_white = ZONE_SETS[black_king]
        zone_black = ZONE_SETS[white_king]
        for p,s,a,side,color in officers:
            if a==2:
                targets = KNIGHT_TARGETS[s]
            else:
                targets = []
                for d in SLIDE_DIRECTIONS[a]:
                    t = s+d
                    while not t&0x88:
                        targets.append(t)
                        if board[t]:
                            break
                        t += d
            if color:
                enemy_pawns = pawn_white
                zone_set = zone_black
            else:
                enemy_pawns = pawn_black
                zone_set = zone_white
            mobility = zone = 0
            if maps is not None:
                attack_map = maps[color]
                class_map = maps[2+color] if a<=3 else maps[4+color] if a==4 else None
            for t in targets:
                if maps is not None:
                    attack_map[t] = 1
                    if class_map is not None:
                        class_map[t] = 1
                q = board[t]
                if q and (q>0)==(side>0):
                    continue
                if not enemy_pawns[t]:
                    mobility += 1
                if t in zone_set:
                    zone += 1
            f[a-2] += side*mobility
            if zone:
                attackers[color] += 1
                pressure[color] += zone*ZONE_WEIGHTS[a]
            if enemy_pawns[s]:
                f[7] -= side*values[a]/100
        if attackers[0]>=2:
            f[4] += min(100,pressure[0]**2/8)*(1 if queen_white else .4)
        if attackers[1]>=2:
            f[4] += -1*min(100,pressure[1]**2/8)*(1 if queen_black else .4)
    advantage = material_white-material_black
    if (advantage>=400 or advantage<=-400) and min(material_white,material_black)<=335:
        if advantage>0:
            loser,winner,sign = black_king,white_king,1
        else:
            loser,winner,sign = white_king,black_king,-1
        distance = abs((winner&7)-(loser&7))+abs((winner>>4)-(loser>>4))
        edge = abs((loser&7)-3.5)+abs((loser>>4)-3.5)
        f[5] = sign*(14-distance+2*edge)
    if need_passed:
        for s in white_pawns:
            rank = 7-(s>>4)
            if rank<4:
                continue
            file = s&7
            row = s>>4
            if any(-1<=(t&7)-file<=1 and (t>>4)<row for t in black_pawns):
                continue
            distance = max(abs((black_king&7)-file),abs(black_king>>4))
            f[6] += max(0,distance-(7-rank))*(rank-3)
        for s in black_pawns:
            rank = s>>4
            if rank<4:
                continue
            file = s&7
            row = s>>4
            if any(-1<=(t&7)-file<=1 and (t>>4)>row for t in white_pawns):
                continue
            distance = max(abs((white_king&7)-file),abs((white_king>>4)-7))
            f[6] += -1*max(0,distance-(7-rank))*(rank-3)
    if extra is not None:
        extra_features(extra,board,officers,white_pawns,black_pawns,white_king,black_king,pawn_white,pawn_black,maps)
    return f


def passed(s,file,row,enemy,white):
    if white:
        return not any(-1<=(t&7)-file<=1 and (t>>4)<row for t in enemy)
    return not any(-1<=(t&7)-file<=1 and (t>>4)>row for t in enemy)


def extra_features(x,board,officers,white_pawns,black_pawns,white_king,black_king,pawn_white,pawn_black,maps):
    officer_white,officer_black,minor_white,minor_black,rook_white,rook_black = maps
    white_kings = KING_TARGETS[white_king]
    black_kings = KING_TARGETS[black_king]
    def attacked_by_white(t):
        return officer_white[t] or pawn_white[t] or t in white_kings
    def attacked_by_black(t):
        return officer_black[t] or pawn_black[t] or t in black_kings
    for p,s,a,side,color in officers:
        if color:
            if a==4 and minor_white[s]:
                x[0] += 1
            elif a==5:
                if minor_white[s]:
                    x[0] += 2
                if rook_white[s]:
                    x[1] += 1
            if attacked_by_white(s) and not attacked_by_black(s):
                x[2] += 1
        else:
            if a==4 and minor_black[s]:
                x[0] -= 1
            elif a==5:
                if minor_black[s]:
                    x[0] -= 2
                if rook_black[s]:
                    x[1] -= 1
            if attacked_by_black(s) and not attacked_by_white(s):
                x[2] -= 1
    white_files = [0]*8
    black_files = [0]*8
    for s in white_pawns:
        white_files[s&7] += 1
    for s in black_pawns:
        black_files[s&7] += 1
    for king,files,enemy,sign,white in ((white_king,white_files,black_pawns,1,True),(black_king,black_files,white_pawns,-1,False)):
        kf = king&7
        for f in range(max(0,kf-1),min(7,kf+1)+1):
            if not files[f]:
                x[3] += sign
        for t in enemy:
            if -1<=(t&7)-kf<=1:
                if white and (t>>4)>=4:
                    x[4] -= (t>>4)-3
                elif not white and (t>>4)<=3:
                    x[4] += 4-(t>>4)
    x[5] += sum(1 for t in ZONE_SETS[black_king] if attacked_by_white(t))-sum(1 for t in ZONE_SETS[white_king] if attacked_by_black(t))
    for pawns,enemy,own_attacks,sign,white,own_king,enemy_king in ((white_pawns,black_pawns,pawn_white,1,True,white_king,black_king),(black_pawns,white_pawns,pawn_black,-1,False,black_king,white_king)):
        for s in pawns:
            file,row = s&7,s>>4
            if not passed(s,file,row,enemy,white):
                continue
            rank = 7-row if white else row
            step = -16 if white else 16
            t = s+step
            free = True
            while not t&0x88:
                if board[t]:
                    free = False
                    break
                t += step
            if free:
                x[6] += sign*(rank/6)**2
            if own_attacks[s]:
                x[7] += sign
            t = s-step
            while not t&0x88:
                if board[t]:
                    if board[t]==4*sign:
                        x[8] += sign
                    break
                t -= step
            promotion = file+(0 if white else 112)
            mine = max(abs((own_king&7)-file),abs((own_king>>4)-(promotion>>4)))
            theirs = max(abs((enemy_king&7)-file),abs((enemy_king>>4)-(promotion>>4)))
            x[11] += sign*max(-4,min(4,theirs-mine))
    for p,s,a,side,color in officers:
        if a!=2 and a!=3:
            continue
        file,row = s&7,s>>4
        white = color==0
        rank = 7-row if white else row
        if rank<3 or rank>5:
            continue
        if not (pawn_white if white else pawn_black)[s]:
            continue
        enemy = black_pawns if white else white_pawns
        if any(((t&7)==file-1 or (t&7)==file+1) and ((t>>4)<row if white else (t>>4)>row) for t in enemy):
            continue
        x[9 if a==2 else 10] += side


@lru_cache(maxsize=64)
def compile_weights(weights):
    tables = {}
    for side in (1,-1):
        for piece in range(1,7):
            for square in range(128):
                if square & 0x88:
                    continue
                file = square & 7
                rank = 7-(square>>4) if side==1 else square>>4
                center = 3.5-(abs(file-3.5)+abs((square>>4)-3.5))/2
                values = []
                for endgame in (False,True):
                    f = [0.]*24
                    if piece<6:
                        f[piece-1]=side
                    if piece==1:
                        f[5]=side*(rank-1)*.65
                        f[6]=side*center*.3
                        if file in (3,4) and rank in (3,4):
                            f[23]=side
                    if piece in (2,3):
                        f[6]=side*center
                        f[8 if piece==2 else 9]=side*center
                        if rank==0:
                            f[20]=-side
                    if piece==4:
                        f[10]=side*rank/7
                        if rank==6:
                            f[21]=side
                    if piece==5:
                        f[11]=side*center
                    if piece==6:
                        f[7]=side*(center if endgame else -rank*.7+(2 if file in (2,6) and rank==0 else 0))
                        if endgame:
                            f[22]=side*center
                    base=sum(x*w for x,w in zip(f,weights[:24]))
                    phase=sum(x*w for x,w in zip(f,weights[24:48]))
                    pst=side*weights[48+(piece-1)*16+(rank//2)*4+min(file,7-file)]
                    values.extend((base+pst,phase))
                tables[(piece*side,square)]=tuple(values)
    scale=weights[NNUE_SLOT]/100 if NETWORK and len(weights)>NNUE_SLOT else 0.
    return tables,weights,{},tuple((j-144,weights[j]) for j in range(144,152) if weights[j]),tuple((j-160,weights[j]) for j in range(160,172) if len(weights)>j and weights[j]),tuple((j-176,weights[j]) for j in range(176,188) if len(weights)>j and weights[j]),scale


def evaluate_position(pos,plan):
    score,pieces,phase = base_score(pos,plan)
    return round(score+dynamic_score(pos,plan,pieces,phase))


def evaluate_lazy(pos,plan,low,high,margin):
    score,pieces,phase = base_score(pos,plan)
    if (plan[3] or plan[4] or plan[5] or plan[6]) and (score-margin>=high or score+margin<=low):
        return round(score),False
    return round(score+dynamic_score(pos,plan,pieces,phase)),True


def dynamic_score(pos,plan,pieces,phase):
    weights,dynamic,extra_open,extra_end,scale = plan[1],plan[3],plan[4],plan[5],plan[6]
    total = scale*network_score(pieces) if scale else 0
    if not dynamic and not extra_open and not extra_end:
        return total
    extra = [0.]*12 if extra_open or extra_end else None
    f = dynamic_features(pos,weights[144:],pieces,extra)
    total += sum(f[j]*w for j,w in dynamic) if dynamic else 0
    if extra is not None:
        total += sum(extra[j]*w for j,w in extra_open)+phase*sum(extra[j]*w for j,w in extra_end)
    return total


NNUE_SLOT = 172
NETWORK_ROWS = None
if NETWORK:
    NETWORK_ROWS = [tuple(row) for row in NETWORK['w1']]
    NETWORK_BIAS = tuple(NETWORK['b1'])
    NETWORK_OUT = tuple(NETWORK['w2'])
    NETWORK_OUT_BIAS = NETWORK['b2']
PIECE_CODES = {p:(p-1 if p>0 else 5-p)*64 for p in (1,2,3,4,5,6,-1,-2,-3,-4,-5,-6)}


def network_score(pieces):
    rows = NETWORK_ROWS
    codes = PIECE_CODES
    acc = list(NETWORK_BIAS)
    for p,s in pieces:
        row = rows[codes[p]+(s>>4)*8+(s&7)]
        acc = [a+r for a,r in zip(acc,row)]
    total = NETWORK_OUT_BIAS
    for w,a in zip(NETWORK_OUT,acc):
        if a>0.:
            total += w*(a if a<1. else 1.)
    return total


def base_score(pos,plan):
    tables,weights,cache = plan[:3]
    board = pos.board
    pieces = [(board[s],s) for s in SQUARE_LIST if board[s]]
    material = 0
    for p,s in pieces:
        material += MATERIAL_UNITS[p]
    phase = 1-min(1.,material/78)
    offset = 2 if material<12 else 0
    score = 0.
    white_pawns = []
    black_pawns = []
    pawns = [white_pawns,black_pawns]
    bishops = [0,0]
    specials = []
    for p,s in pieces:
        row=tables[(p,s)]
        score += row[offset]+phase*row[offset+1]
        if p==1:
            white_pawns.append(s)
        elif p==-1:
            black_pawns.append(s)
        elif p==3:
            bishops[0]+=1
        elif p==-3:
            bishops[1]+=1
        elif p==4 or p==6 or p==-4 or p==-6:
            specials.append((p,s))
    key=(tuple(pawns[0]),tuple(pawns[1]))
    entry=cache.get(key)
    if entry is None:
        files=[[0]*8,[0]*8]
        for color in (0,1):
            for s in pawns[color]:
                files[color][s&7]+=1
        f=[0.]*24
        fixed=0.
        for color,side in ((0,1),(1,-1)):
            for file,count in enumerate(files[color]):
                if count>1:
                    fixed-=side*14*(count-1)
                    f[17]-=side*(count-1)
                if count and not (files[color][file-1] if file else 0) and not (files[color][file+1] if file<7 else 0):
                    fixed-=side*10
                    f[16]-=side*count
            for s in pawns[color]:
                file=s&7
                rank=7-(s>>4) if side==1 else s>>4
                if (weights[15] or weights[39]) and not any(abs((t&7)-file)<=1 and ((t>>4)-(s>>4))*side<0 for t in pawns[1-color]):
                    f[15]+=side*(rank/6)**2
                if (weights[18] or weights[42]) and any(abs((t&7)-file)==1 and abs((t>>4)-(s>>4))<=1 for t in pawns[color]):
                    f[18]+=side
        base=fixed+sum(f[j]*weights[j] for j in (15,16,17,18))
        ending=sum(f[j]*weights[j+24] for j in (15,16,17,18))
        entry=(files,base,ending,{})
        if len(cache)>2048:
            cache.clear()
        cache[key]=entry
    files,base,ending,shields=entry
    score+=base+phase*ending
    for color,side in ((0,1),(1,-1)):
        if bishops[color]>=2:
            score+=side*(25+weights[12]+phase*weights[36])
    for p,s in specials:
        side=1 if p>0 else -1
        color=0 if p>0 else 1
        file=s&7
        if abs(p)==4 and not files[color][file]:
            j=13 if not files[1-color][file] else 14
            score+=side*(weights[j]+phase*weights[j+24])
        elif abs(p)==6 and material>=12 and (weights[19] or weights[43]):
            shield_key=(color,s)
            count=shields.get(shield_key)
            if count is None:
                count=sum(abs((t&7)-file)<=1 and (t>>4)==(s>>4)-side for t in pawns[color])
                shields[shield_key]=count
            score+=side*(weights[19]+phase*weights[43])*count
    return score,pieces,phase
