import chess
import chess.engine

from imitation.metric.winprob import centipawn_losses, move_losses, score_to_cp


def open_engine(path: str = "stockfish") -> chess.engine.SimpleEngine:
    engine = chess.engine.SimpleEngine.popen_uci(path)
    engine.configure({"Threads": 1, "Hash": 64})
    return engine


def evaluate_position(engine: chess.engine.SimpleEngine, moves_uci: str, nodes: int) -> list[dict]:
    board = chess.Board()
    for move in moves_uci.split():
        board.push_uci(move)
    mover = board.turn
    game_key = object()
    cp = {}
    for move in list(board.legal_moves):
        board.push(move)
        info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=game_key)
        cp[move.uci()] = score_to_cp(info["score"].pov(mover))
        board.pop()
    loss = move_losses(cp)
    cpl = centipawn_losses(cp)
    return [{"move_uci": m, "cp": cp[m], "loss": loss[m], "cpl": cpl[m]} for m in cp]
