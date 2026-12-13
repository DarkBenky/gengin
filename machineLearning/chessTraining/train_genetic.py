from main import sendBoardToEvalServer, mutateModelOnServer, copyModelOnServer, postToMonitor
import chess
import os
import random

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

def prepareBoard(board, moves=3):
    board = chess.Board()
    for i in range(moves):
        legalMoves = board.legal_moves
        move = random.choice(list(legalMoves))
        board.push(move)
    return board

def choseMove(board, model):
    best = None
    bestMove = None
    for move in list(board.legal_moves):
        board.push(move)
        e = sendBoardToEvalServer(board, modelName=model)
        board.pop()
        if not board.turn:
            e = -e
        if best is None or e > best:
            best = e
            bestMove = move
    return bestMove

def negamax(board, model, depth):
    if depth == 0 or board.is_game_over():
        e = sendBoardToEvalServer(board, modelName=model)
        return e if board.turn else -e
    best = None
    for move in list(board.legal_moves):
        board.push(move)
        e = -negamax(board, model, depth - 1)
        board.pop()
        if best is None or e > best:
            best = e
    return best

def choseBestMove(board, model, depth=2):
    best = None
    bestMove = None
    for move in list(board.legal_moves):
        board.push(move)
        e = -negamax(board, model, depth - 1)
        board.pop()
        if best is None or e > best:
            best = e
            bestMove = move
    return bestMove, best

def playGame(modelA, modelB, initialMoves=3, depth=2, maxPlies=200, verbose=True, onMove=None):
    board = prepareBoard(chess.Board(), initialMoves)
    if onMove:
        onMove(board, None, None)
    while not board.is_game_over() and board.ply() < maxPlies:
        move, e = choseBestMove(board, modelA, depth)
        board.push(move)
        if onMove:
            onMove(board, modelA, e)
        if verbose:
            print(board, "eval:", e)
        if board.is_game_over():
            break
        move, e = choseBestMove(board, modelB, depth)
        board.push(move)
        if onMove:
            onMove(board, modelB, e)
        if verbose:
            print(board, "eval:", e)

    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        winner = "draw"
    else:
        winner = "A" if outcome.winner == chess.WHITE else "B"
    if verbose:
        print("Result:", winner, "|", board.result(), "|", outcome.termination if outcome else "ply cap")
        print("Game Took:", board.fullmove_number, "Moves")
    return {
        "isDrawn" : winner == "draw",
        "winnerModel" : winner,
        "moves" : board.fullmove_number,
        "materialDiff" : materialDiff(board),
    }

def materialDiff(board):
    return sum(len(board.pieces(p, chess.WHITE)) * v for p, v in PIECE_VALUES.items()) \
         - sum(len(board.pieces(p, chess.BLACK)) * v for p, v in PIECE_VALUES.items())

def scoreMatch(modelA, modelB, games, depth=1, maxPlies=120, generation=0):
    score = 0.0
    for i in range(games):
        aIsWhite = i % 2 == 0
        white, black = (modelA, modelB) if aIsWhite else (modelB, modelA)
        game = playGame(white, black, depth=depth, maxPlies=maxPlies, verbose=False,
                        onMove=lambda b, m, e: postToMonitor('/position', {
                            'fen': b.fen(), 'white': white, 'black': black,
                            'generation': generation, 'ply': b.ply(),
                            'turn': 'w' if b.turn else 'b',
                            'eval': None if e is None else float(e),
                        }))
        r = game["winnerModel"]
        if r == "draw":
            result = "draw"
            diff = game["materialDiff"] if aIsWhite else -game["materialDiff"]
            score += 0.5 + max(-0.45, min(0.45, diff * 0.05))
        elif (r == "A") == aIsWhite:
            result = "win"
            score += 1.0
        else:
            result = "loss"
        postToMonitor('/game', {
            'generation': generation, 'white': white, 'black': black,
            'result': result, 'moves': game["moves"],
        })
    return score / games

MODEL_A = "model-1.pt"
MODEL_B = "model-2.pt"
BASE_MODEL = "model.pt"
GAMES_PER_ROUND = 32
DEPTH = 1
MAX_PLIES = 120
MUTATION = 0.002

if __name__ == '__main__':
    if not os.path.exists(MODEL_B):
        copyModelOnServer(BASE_MODEL, MODEL_B)
    gen = 0
    vsBase = None
    while True:
        gen += 1
        copyModelOnServer(MODEL_B, MODEL_A)
        mutateModelOnServer(MODEL_A, MUTATION)
        vsB = scoreMatch(MODEL_A, MODEL_B, GAMES_PER_ROUND, DEPTH, MAX_PLIES, gen)
        vsBase = scoreMatch(MODEL_A, BASE_MODEL, GAMES_PER_ROUND, DEPTH, MAX_PLIES, gen)
        promoted = False
        if vsB > 0.5 and vsBase > 0.5:
            copyModelOnServer(MODEL_A, MODEL_B)
            promoted = True
        MUTATION = MUTATION * 0.9 if promoted else min(MUTATION * 1.1, 0.02)
        line = f"vsB {vsB:.2f} base {vsBase:.2f} {'PROMOTED' if promoted else 'rejected'} mutation {MUTATION:.5f}"
        print(f"gen {gen}: {line}", flush=True)
        postToMonitor('/generation', {
            'generation': gen, 'vsB': vsB, 'vsBase': vsBase, 'mutation': MUTATION,
            'promoted': promoted, 'text': line,
        })
            