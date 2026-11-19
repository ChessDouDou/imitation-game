import chess
import chess.engine

from imitation.metric.winprob import centipawn_losses, move_losses, score_to_cp


def open_engine(path: str = "stockfish") -> chess.engine.SimpleEngine:
    engine = chess.engine.SimpleEngine.popen_uci(path)
    engine.configure({"Threads": 1, "Hash": 64})
    return engine


def _per_move_cp(engine: chess.engine.SimpleEngine, board: chess.Board, nodes: int) -> dict[str, int]:
    mover = board.turn
    game_key = object()
    cp = {}
    for move in list(board.legal_moves):
        board.push(move)
        info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=game_key)
        cp[move.uci()] = score_to_cp(info["score"].pov(mover))
        board.pop()
    return cp


def _multipv_cp(engine: chess.engine.SimpleEngine, board: chess.Board, nodes: int) -> dict[str, int]:
    n_legal = board.legal_moves.count()
    infos = engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=n_legal, game=object())
    cp = {info["pv"][0].uci(): score_to_cp(info["score"].pov(board.turn)) for info in infos}
    if len(cp) != n_legal:
        raise RuntimeError(f"MultiPV scored {len(cp)} of {n_legal} legal moves in {board.fen()}")
    return cp


def evaluate_position(
    engine: chess.engine.SimpleEngine, moves_uci: str, nodes: int, multipv: bool = False
) -> list[dict]:
    board = chess.Board()
    for move in moves_uci.split():
        board.push_uci(move)
    cp = _multipv_cp(engine, board, nodes) if multipv else _per_move_cp(engine, board, nodes)
    loss = move_losses(cp)
    cpl = centipawn_losses(cp)
    return [{"move_uci": m, "cp": cp[m], "loss": loss[m], "cpl": cpl[m]} for m in cp]
