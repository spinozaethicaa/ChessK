from engine import Position


def pgn(result,title='ChessK verification'):
    games=[]
    for number,game in enumerate(result['results'],1):
        if game['reason'] in ('censored','cancelled'):
            outcome='*'
        elif game['score']==.5:
            outcome='1/2-1/2'
        else:
            white_won=(game['score']==1.) == (game['candidate_side']==1)
            outcome='1-0' if white_won else '0-1'
        tags=dict(Event=title,Round=str(number),White='Candidate' if game['candidate_side']==1 else 'Incumbent',Black='Incumbent' if game['candidate_side']==1 else 'Candidate',Result=outcome,SetUp='1',FEN=game['fen'],Termination='unterminated' if outcome=='*' else 'normal',ChessKReason=game['reason'],ChessKCPUMilliseconds=str(result['budget_ms']))
        lines=[f'[{key} "{value}"]' for key,value in tags.items()]
        pos=Position(game['fen'])
        moves=[]
        for index,uci in enumerate(game['moves']):
            move=next(m for m in pos.moves() if m.uci()==uci)
            if pos.turn==1:
                moves.append(f'{pos.full}.')
            elif index==0:
                moves.append(f'{pos.full}...')
            moves.append(pos.san(move))
            pos.make(move)
        moves.append(outcome)
        games.append('\n'.join(lines)+'\n\n'+' '.join(moves))
    return '\n\n'.join(games)+'\n'
