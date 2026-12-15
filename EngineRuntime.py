# EngineRuntime.py (v2.0 - shared FEN and atomic JSON helpers)

import glob
import inspect
import json
import os
import random
import re
import time
import traceback
from collections import namedtuple

from GameLogic import (
    ROWS, COLS, Board, Pawn, Knight, Bishop, Rook, Queen, King,
    format_move_san, get_all_legal_moves, has_legal_moves, is_insufficient_material,
    is_in_check,
)

OPTIONAL_BOT_KWARGS = (
    "time_left",
    "increment",
    "use_opening_book",
    "use_tablebase",
    "show_tt_fullness",
)

ASPIRATION_SAMPLE_MAX_PLY = 50
ASPIRATION_SAMPLE_MIN_PIECES = 12


# ---------------------------------------------------------------------------
# Zobrist hashing
# ---------------------------------------------------------------------------
ZOBRIST_ARRAY = None
ZOBRIST_TURN = None


def initialize_zobrist_table():
    global ZOBRIST_ARRAY, ZOBRIST_TURN
    if ZOBRIST_ARRAY is not None:
        return
    rng = random.Random(42)
    ZOBRIST_ARRAY = [[[[rng.getrandbits(64) for _ in range(8)] for _ in range(8)]
                      for _ in range(6)] for _ in range(2)]
    ZOBRIST_TURN = rng.getrandbits(64)


initialize_zobrist_table()


def board_hash(board, turn):
    h = 0
    arr = ZOBRIST_ARRAY

    for piece in board.white_pieces:
        r, c = piece.pos
        h ^= arr[0][piece.z_idx][r][c]
    for piece in board.black_pieces:
        r, c = piece.pos
        h ^= arr[1][piece.z_idx][r][c]

    if turn == "black":
        h ^= ZOBRIST_TURN
    return h


def incremental_hash(parent_hash, record_tuple):
    h = parent_hash ^ ZOBRIST_TURN
    arr = ZOBRIST_ARRAY

    start, end, mp, removed_pieces, added_pieces = record_tuple

    c_idx = 0 if mp.color == "white" else 1
    p_idx = mp.z_idx
    sr, sc = start
    er, ec = end

    h ^= arr[c_idx][p_idx][sr][sc]

    mp_survived = True
    for piece, r, c in removed_pieces:
        if piece is mp:
            mp_survived = False
        else:
            pc_idx = 0 if piece.color == "white" else 1
            h ^= arr[pc_idx][piece.z_idx][r][c]

    if mp_survived:
        h ^= arr[c_idx][p_idx][er][ec]

    for piece, r, c in added_pieces:
        pc_idx = 0 if piece.color == "white" else 1
        h ^= arr[pc_idx][piece.z_idx][r][c]

    return h


# ---------------------------------------------------------------------------
# Opening book / FEN helpers
# ---------------------------------------------------------------------------
_CLS_TO_CHAR = {Pawn: "P", Knight: "N", Bishop: "B", Rook: "R", Queen: "Q", King: "K"}
OPENING_BOOK = {}
OPENING_BOOK_FILENAME = None


def board_to_fen(board, turn):
    fen = ""
    for r in range(ROWS):
        empty = 0
        for c in range(COLS):
            piece = board.grid[r][c]
            if piece is None:
                empty += 1
            else:
                if empty:
                    fen += str(empty)
                    empty = 0
                ch = _CLS_TO_CHAR[type(piece)]
                fen += ch if piece.color == "white" else ch.lower()
        if empty:
            fen += str(empty)
        if r < ROWS - 1:
            fen += "/"
    return fen + (" w" if turn == "white" else " b")


_FEN_CHAR_TO_CLASS = {char.lower(): cls for cls, char in _CLS_TO_CHAR.items()}


def fen_to_board(fen):
    """Build a board from this project's placement-and-turn FEN format."""
    parts = fen.strip().split()
    if not parts or (len(parts) > 1 and parts[1].lower() not in ("w", "b")):
        raise ValueError(f"Invalid FEN-like string: {fen!r}")

    board = Board(setup=False)
    row = col = 0
    for char in parts[0]:
        if char == "/":
            row += 1
            col = 0
            if row >= ROWS:
                raise ValueError(f"Too many rows in FEN-like string: {fen!r}")
        elif char.isdigit():
            col += int(char)
            if col > COLS:
                raise ValueError(f"Too many columns in FEN-like string: {fen!r}")
        else:
            piece_cls = _FEN_CHAR_TO_CLASS.get(char.lower())
            if piece_cls is None or not (0 <= row < ROWS and 0 <= col < COLS):
                raise ValueError(f"Invalid piece placement in FEN-like string: {fen!r}")
            color = "white" if char.isupper() else "black"
            board.add_piece(piece_cls(color), row, col)
            col += 1
    turn = parts[1].lower() if len(parts) > 1 else "w"
    return board, "white" if turn == "w" else "black"


class DummyQueue:
    def put(self, _item):
        pass

    def empty(self):
        return True

    def get_nowait(self):
        return None


class DummyEvent:
    def is_set(self):
        return False

    def clear(self):
        pass


PONDER_SEARCH_DEPTH = 99


def to_tt_score(score, ply, mate_bound):
    """Normalize a mate score before storing it in the transposition table."""
    if score > mate_bound:
        return score + ply
    if score < -mate_bound:
        return score - ply
    return score


def from_tt_score(score, ply, mate_bound):
    """Restore a transposition-table mate score for the current search ply."""
    if score > mate_bound:
        return score - ply
    if score < -mate_bound:
        return score + ply
    return score


def make_ai_series_benchmark_position(board, turn, game_number, ply_index):
    """Record an eligible legal AI-vs-OP position from the first 50 plies."""
    if ply_index > ASPIRATION_SAMPLE_MAX_PLY:
        return None
    if board.white_king_pos is None or board.black_king_pos is None:
        return None
    passive = "black" if turn == "white" else "white"
    if is_in_check(board, passive) or not get_all_legal_moves(board, turn):
        return None

    fen = board_to_fen(board, turn)
    piece_count = len(board.white_pieces) + len(board.black_pieces)
    if piece_count < ASPIRATION_SAMPLE_MIN_PIECES:
        return None
    stage = "opening" if piece_count >= 24 else "middlegame"
    return {
        "key": f"G{int(game_number):03d}_P{int(ply_index):03d}",
        "stage": stage,
        "name": f"Series game {int(game_number)}, ply {int(ply_index)}",
        "fen": fen,
        "note": "Sampled at a fixed ply interval from an AI-vs-OP game.",
        "source_game": int(game_number),
        "ply": int(ply_index),
        "piece_count": piece_count,
    }


def append_aspiration_position_candidate(out_path, position_record):
    """Append each sampled game position immediately as one JSONL record."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as handle:
        json.dump(position_record, handle)
        handle.write("\n")
        handle.flush()


def select_representative_aspiration_positions(position_records, count=50, seed=20261027):
    """Keep the first `count` unique valid positions in collection order."""
    del seed  # Retained for call compatibility; selection is intentionally not randomized.
    unique_by_fen = {}
    for record in position_records:
        unique_by_fen.setdefault(record["fen"], record)
    normalized = []
    for index, record in enumerate(list(unique_by_fen.values())[:count], 1):
        normalized.append({
            **record,
            "key": f"SER{index:03d}",
            "name": f"{record['stage'].title()} · game {record['source_game']}, ply {record['ply']}",
        })
    return normalized


def write_aspiration_position_suite(out_path, position_records, game_count, target_count=50,
                                     seed=20261027, series_complete=False, series_context=None):
    """Write a sampled series suite atomically; return its actual saved path and rows."""
    selected = select_representative_aspiration_positions(
        position_records, count=target_count, seed=seed
    )
    payload = {
        "metadata": {
            "source": "AI-vs-OP series",
            "games_completed": int(game_count),
            "candidate_positions": len({record["fen"] for record in position_records}),
            "sampled_positions": len(selected),
            "target_positions": target_count,
            "sample_seed": None,
            "series_complete": bool(series_complete),
            "collection_complete": len(selected) >= target_count,
            "sampling": (
                f"Every fifth ply through ply {ASPIRATION_SAMPLE_MAX_PLY}; positions require "
                f"at least {ASPIRATION_SAMPLE_MIN_PIECES} pieces; "
                "first 50 unique legal positions, in collection order."
            ),
            "series_context": series_context or {},
        },
        "positions": selected,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    return atomic_write_json(out_path, payload), selected


def atomic_write_json(path, data):
    """Write JSON then atomically replace the destination, tolerating file locks."""
    temp_path = f"{path}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(6):
            try:
                os.replace(temp_path, path)
                return path
            except PermissionError:
                if attempt < 5:
                    time.sleep(0.1 * (attempt + 1))
        return temp_path
    except Exception:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise


def _find_opening_book_files():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    patterns = (
        os.path.join(base_dir, "opening books", "opening_book*.json"),
        os.path.join(base_dir, "opening_book*.json"),
    )
    seen = set()
    matches = []
    for pattern in patterns:
        for path in glob.glob(pattern):
            if "partial" in os.path.basename(path).lower():
                continue  # in-progress checkpoint from book_generator
            norm = os.path.normcase(os.path.abspath(path))
            if norm in seen:
                continue
            seen.add(norm)
            matches.append(path)
    return sorted(
        matches,
        key=lambda path: (os.path.getmtime(path), os.path.basename(path)),
        reverse=True,
    )


for _book_filename in _find_opening_book_files():
    try:
        with open(_book_filename, "r", encoding="utf-8") as f:
            OPENING_BOOK = json.load(f)
        OPENING_BOOK_FILENAME = _book_filename
        break
    except Exception as e:
        print(f"Opening book not found or invalid at {_book_filename}: {e}")


# ---------------------------------------------------------------------------
# Common bot lifecycle helpers
# ---------------------------------------------------------------------------
class SearchCancelledException(Exception):
    pass


def calc_time_check_mask(allocated):
    if allocated <= 0.15:
        return 15
    if allocated <= 0.30:
        return 31
    if allocated <= 0.60:
        return 63
    if allocated <= 1.20:
        return 127
    if allocated <= 2.50:
        return 255
    return 511


# NOTE: time-budgeting formula intentionally does NOT live here. Unlike
# hashing/FEN/dispatch, it's a *tunable strategy* (per §2.6 of ENGINE_NOTES.md),
# so AI.py and OPAI.py each keep an independent, duplicated copy of the
# constants + method. Do not re-add a shared version of this here even if
# the two copies look identical today — that would silently couple them.


def configure_tablebase(bot, use_tablebase):
    if not hasattr(bot, "tb_manager"):
        return
    if not hasattr(bot, "_real_tb_probe"):
        bot._real_tb_probe = bot.tb_manager.probe
    bot.use_tablebase = use_tablebase
    bot.tb_manager.probe = bot._real_tb_probe if use_tablebase else (lambda b, t: None)


def update_bot_runtime_state(bot, board, color, position_counts, comm_queue,
                             cancellation_event, bot_name, ply_count, game_mode,
                             **kwargs):
    bot.board = board
    bot.color = color
    bot.opponent_color = "black" if color == "white" else "white"
    bot.position_counts = position_counts
    bot.comm_queue = comm_queue
    bot.cancellation_event = cancellation_event
    bot.bot_name = bot_name
    bot.ply_count = ply_count
    bot.game_mode = game_mode

    # A previous timed make_move() can leave an expired deadline behind.  An
    # analysis/ponder request has no deadline, so it must start clean.
    bot.stop_time = None
    bot.time_left = kwargs.get("time_left")
    bot.increment = kwargs.get("increment")
    bot.use_opening_book = kwargs.get("use_opening_book", True)
    bot.show_tt_fullness = kwargs.get("show_tt_fullness", False)
    configure_tablebase(bot, kwargs.get("use_tablebase", True))

    if bot.time_left:
        allocated = (bot.time_left / 30.0) + ((bot.increment or 0) * 0.8)
        bot.time_check_mask = calc_time_check_mask(allocated)
    else:
        bot.time_check_mask = 511

    bot.current_age += 1


def accepted_bot_kwargs(bot_class, values):
    accepted_params = set(inspect.signature(bot_class.__init__).parameters)
    return {k: values[k] for k in OPTIONAL_BOT_KWARGS
            if k in values and k in accepted_params}


def run_bot_turn(bot):
    if bot.search_depth == PONDER_SEARCH_DEPTH:
        bot.ponder_indefinitely()
    else:
        bot.make_move()


def run_ai_process(board, color, position_counts, comm_queue, cancellation_event,
                   bot_class, bot_name, search_depth, ply_count, game_mode,
                   time_left=None, increment=None, use_opening_book=True,
                   use_tablebase=True, show_tt_fullness=False):
    values = {
        "time_left": time_left,
        "increment": increment,
        "use_opening_book": use_opening_book,
        "use_tablebase": use_tablebase,
        "show_tt_fullness": show_tt_fullness,
    }
    bot = bot_class(board, color, position_counts, comm_queue, cancellation_event,
                    bot_name, ply_count, game_mode,
                    **accepted_bot_kwargs(bot_class, values))
    bot.search_depth = search_depth
    run_bot_turn(bot)


# ---------------------------------------------------------------------------
# Persistent worker - one bot instance per worker process
# ---------------------------------------------------------------------------
class TaskQueueWrapper:
    """Intercept worker messages and tag them with the active task_id."""

    def __init__(self, real_queue, task_id):
        self.real_queue = real_queue
        self.task_id = task_id

    def put(self, item):
        if isinstance(item, tuple) and item and item[0] in {"move", "log", "eval", "pv"}:
            self.real_queue.put(item + (self.task_id,))
        else:
            self.real_queue.put(item)


class EngineWorker:
    def __init__(self, bot_class):
        self.bot_class = bot_class
        self.bot = None
        self._clear_pending = False

    def handle_task(self, task, comm_queue, cancel_event, latest_task_id=None):
        cancel_event.clear()
        # The UI bumps latest_task_id BEFORE setting the cancel event, so a task
        # cancelled while still queued is seen as stale here instead of having
        # its cancellation wiped by the clear() above.
        if latest_task_id is not None and task.get("task_id", -1) != latest_task_id.value:
            if task.get("clear_hash", False):
                self._clear_pending = True
            return
        wrapped_comm = TaskQueueWrapper(comm_queue, task.get("task_id", -1))

        values = {
            "time_left": task.get("time_left"),
            "increment": task.get("increment"),
            "use_opening_book": task.get("use_opening_book", True),
            "use_tablebase": task.get("use_tablebase", True),
            "show_tt_fullness": task.get("show_tt_fullness", False),
        }
        filtered_kwargs = accepted_bot_kwargs(self.bot_class, values)

        if self.bot is None or task.get("clear_hash", False) or self._clear_pending:
            self._clear_pending = False
            self.bot = self.bot_class(
                task["board"], task["color"], task["position_counts"],
                wrapped_comm, cancel_event, task["bot_name"],
                task["ply_count"], task["game_mode"], **filtered_kwargs
            )
        else:
            self.bot.update_state(
                task["board"], task["color"], task["position_counts"],
                wrapped_comm, cancel_event, task["bot_name"],
                task["ply_count"], task["game_mode"], **filtered_kwargs
            )

        self.bot.search_depth = task["search_depth"]
        run_bot_turn(self.bot)


def persistent_worker(work_queue, comm_queue, cancel_event, bot_class, latest_task_id=None):
    worker = EngineWorker(bot_class)

    while True:
        task = work_queue.get()
        if task is None:
            break

        try:
            worker.handle_task(task, comm_queue, cancel_event, latest_task_id)
        except Exception:
            traceback.print_exc()
            TaskQueueWrapper(comm_queue, task.get("task_id", -1)).put(("move", None))


# ---------------------------------------------------------------------------
# PGN, Opening Sequence & Statistics Handlers
# ---------------------------------------------------------------------------
_CASUALTIES_RE = re.compile(r'\s*\(.*?\)')

def strip_casualties(san_str):
    """Strips casualty brackets from SAN strings for short notation display."""
    return _CASUALTIES_RE.sub('', san_str) if san_str else ""

def generate_pgn(full_history, game_result=None):
    """Generates a complete PGN string from game history tuples."""
    if not full_history: return ""
    moves = []
    start_turn = full_history[0][1]
    for i in range(1, len(full_history)):
        m = full_history[i][2]
        if m:
            moves.append(format_move_san(full_history[i-1][0], full_history[i][0], m))
    pgn, move_num = "", 1
    if start_turn == 'black' and moves:
        pgn += f"{move_num}... {moves[0]} "
        moves = moves[1:]
        move_num += 1
    for i in range(0, len(moves), 2):
        w, b = moves[i], moves[i+1] if i+1 < len(moves) else None
        pgn += f"{move_num}. {w} {b} " if b else f"{move_num}. {w} "
        move_num += 1
    if game_result:
        r = game_result[1]
        pgn += "1-0" if r == 'white' else "0-1" if r == 'black' else "1/2-1/2"
    else:
        pgn += "*"
    return pgn.strip()

def generate_series_opening_sequence(board, num_plies=2):
    """Generates a random legal opening move sequence for AI series matches."""
    opening_sequence = []
    temp_board = board.clone()
    temp_turn = "white"
    for _ in range(num_plies):
        moves = get_all_legal_moves(temp_board, temp_turn)
        if not moves:
            break
        move = random.choice(moves)
        opening_sequence.append(move)
        temp_board.make_move(move[0], move[1])
        temp_turn = "black" if temp_turn == "white" else "white"
    return opening_sequence

def write_series_stats_file(out_path, move_stats, series_stats, main_name, op_name, use_clock, time_control_sec, increment, fixed_depth, total_series_games):
    """Calculate trimmed means/aggregates and write AI_Series_Results.txt."""
    if not move_stats: return
    
    def _summarise(stats):
        if not stats: return None
        n = len(stats)
        num_d = sorted(int(x['depth']) for x in stats if x['depth'].isdigit())
        def trimmed_mean(lst):
            if not lst: return None
            cut = max(1, int(len(lst) * 0.16))
            trimmed = lst[cut:-cut] if len(lst) > cut * 2 else lst
            return sum(trimmed) / len(trimmed)
        return {
            'n': n,
            't_avg': sum(x['time'] for x in stats) / n,
            't_max': max(x['time'] for x in stats),
            'n_avg': sum(x['nodes'] for x in stats) / n,
            'kn': sum(x['knps'] for x in stats) / n,
            'd_med': trimmed_mean(num_d),
            'd_max': max(num_d) if num_d else None,
        }
        
    try:
        with open(out_path, "w") as f:
            mode_str = f"Clock ({int(time_control_sec)}s + {increment:.1f}s inc)" if use_clock else f"Fixed depth {fixed_depth}"
            s = series_stats
            ma = _summarise(move_stats.get(main_name, []))
            oa = _summarise(move_stats.get(op_name, []))

            f.write(f"AI Series Results  |  {mode_str}  |  {s['game_count']} / {total_series_games} games\n")
            f.write(f"{main_name} {s['my_ai_wins']}  {op_name} {s['op_ai_wins']}  Draws {s['draws']}\n\n")

            if not ma or not oa:
                f.write("(insufficient data)\n")
                return

            def row(label, a_str, b_str, d_str):
                f.write(f"{label}\t{a_str}\t{b_str}\t{d_str}\n")

            def diff_str(a, b, fmt):
                d = a - b
                return ("+" if d > 0 else "") + format(d, fmt)

            f.write(f"\t{main_name}\t{op_name}\tDiff\n")
            row("Moves", f"{ma['n']:,}", f"{oa['n']:,}", "")
            if use_clock and ma['d_med'] is not None and oa['d_med'] is not None:
                row("Avg depth (68%)", f"{ma['d_med']:.1f}", f"{oa['d_med']:.1f}", diff_str(ma['d_med'], oa['d_med'], ".1f"))
                row("Max depth", f"{ma['d_max']}", f"{oa['d_max']}", diff_str(ma['d_max'], oa['d_max'], "d"))
            row("Avg nodes", f"{ma['n_avg']:,.0f}", f"{oa['n_avg']:,.0f}", diff_str(ma['n_avg'], oa['n_avg'], ",.0f"))
            row("Avg time (s)", f"{ma['t_avg']:.3f}", f"{oa['t_avg']:.3f}", diff_str(ma['t_avg'], oa['t_avg'], ".3f"))
            row("Max time (s)", f"{ma['t_max']:.3f}", f"{oa['t_max']:.3f}", diff_str(ma['t_max'], oa['t_max'], ".3f"))
            row("Avg KNPS", f"{ma['kn']:.1f}", f"{oa['kn']:.1f}", diff_str(ma['kn'], oa['kn'], ".1f"))
    except Exception as e:
        print(f"Failed to save stats: {e}")


# ---------------------------------------------------------------------------
# Shared search infrastructure — pure plumbing, no tunable constants.
# Every bot subclass (AI.py, OPAI.py, or future ones) uses these verbatim;
# behavior-affecting logic (time budgets, pruning, eval weights) does NOT
# belong here.
# ---------------------------------------------------------------------------
TTEntry = namedtuple('TTEntry', ['score', 'depth', 'flag', 'best_move', 'age'])
TT_FLAG_EXACT, TT_FLAG_LOWERBOUND, TT_FLAG_UPPERBOUND = 0, 1, 2


def format_bot_move(bot, board_before, move):
    if not move: return "None"
    child = board_before.clone()
    child.make_move(move[0], move[1])
    return format_move_san(board_before, child, move)


def get_pv_data(bot, max_depth, root_move):
    if not root_move: return [], []

    pv_san  = []
    pv_raw  = []
    current_board = bot.board.clone()
    current_turn  = bot.color
    current_ply   = bot.ply_count
    seen_hashes = set()
    move = root_move

    for i in range(max_depth):
        if not move: break

        # --- SAFETY GUARD AGAINST TT COLLISIONS / STALE PV MOVES ---
        p = current_board.grid[move[0][0]][move[0][1]]
        if not p or p.color != current_turn: break

        san      = format_bot_move(bot, current_board, move)
        move_num = (current_ply // 2) + 1
        if current_turn == 'white':
            pv_san.append(f"{move_num}. {san}")
        else:
            pv_san.append(f"{move_num}... {san}" if i == 0 else san)

        pv_raw.append(move)
        current_board.make_move(move[0], move[1])
        current_turn = 'black' if current_turn == 'white' else 'white'
        current_ply += 1

        h = board_hash(current_board, current_turn)
        if h in seen_hashes: break
        seen_hashes.add(h)

        tt_entry = bot.tt.get(h)
        if not tt_entry or not tt_entry.best_move: break
        if tt_entry.flag != TT_FLAG_EXACT: break
        move = tt_entry.best_move

    return pv_san, pv_raw


def get_root_tb_eval_relative(bot):
    root_abs = bot.tb_manager.probe(bot.board, bot.color)
    if root_abs is None: return None
    bot.tb_hits += 1
    return root_abs if bot.color == 'white' else -root_abs


def get_best_tablebase_move_with_eval(bot):
    root_abs = bot.tb_manager.probe(bot.board, bot.color)
    if root_abs is None and not is_insufficient_material(bot.board): return None, None

    best_move  = None
    best_score = -float('inf')
    tied_draw_count = 0

    for move in get_all_legal_moves(bot.board, bot.color):
        sim = bot.board.clone()
        sim.make_move(move[0], move[1])

        if not sim.find_king_pos(bot.opponent_color): return move, bot.MATE_SCORE - 1
        if not has_legal_moves(sim, bot.opponent_color): return move, bot.MATE_SCORE - 1

        if len(sim.white_pieces) + len(sim.black_pieces) <= 2:
            score = 0
        else:
            score_abs = bot.tb_manager.probe(sim, bot.opponent_color)
            if score_abs is None: return None, None
            bot.tb_hits += 1
            score = score_abs if bot.color == 'white' else -score_abs
            if score > bot.MATE_BOUND: score -= 1
            elif score < -bot.MATE_BOUND: score += 1

        if score > best_score:
            best_score = score
            best_move  = move
            tied_draw_count = 1 if score == 0 else 0
        elif score == best_score == 0:
            tied_draw_count += 1
            if random.random() < 1.0 / tied_draw_count:
                best_move = move

    return best_move, best_score


def report_root_tb_solution(bot, tb_move, tb_eval, perfect_play=False, emit_move=False):
    if not tb_move: return False
    root_tb_eval  = get_root_tb_eval_relative(bot)
    display_eval  = root_tb_eval if root_tb_eval is not None else tb_eval
    if tb_eval > bot.MATE_BOUND: display_eval = tb_eval

    eval_for_ui = display_eval if bot.color == 'white' else -display_eval
    suffix      = " (Perfect Play)" if perfect_play else ""
    
    if abs(eval_for_ui) > bot.MATE_BOUND:
        mate_in = (bot.MATE_SCORE - abs(eval_for_ui) + 1) // 2
        sign = "+" if eval_for_ui > 0 else "-"
        eval_str = f"{sign}M{mate_in}"
    else:
        eval_str = f"{eval_for_ui / 100:+.2f}"

    bot._report_log(f"  > {bot.bot_name} (TB): {format_bot_move(bot, bot.board, tb_move)}, Eval={eval_str}, TBhits={bot.tb_hits}{suffix}")
    bot._report_eval(display_eval, "TB")

    move_num = (bot.ply_count // 2) + 1
    prefix   = f"{move_num}. " if bot.color == 'white' else f"{move_num}... "
    pv_str   = prefix + format_bot_move(bot, bot.board, tb_move)
    bot.comm_queue.put(('pv', eval_for_ui, "TB", [pv_str], [tb_move]))

    if emit_move: bot._report_move(tb_move)
    return True


def build_flat_pst_tables(mg_values, eg_values, piece_square_tables):
    """Pre-flattens 8x8 piece-square tables + material values into 1D 64-element lookup arrays for Black and White."""
    flat_mg_w = [None] * 6
    flat_mg_b = [None] * 6
    flat_eg_w = [None] * 6
    flat_eg_b = [None] * 6

    for pt in [Pawn, Knight, Bishop, Rook, Queen, King]:
        z = pt.z_idx
        flat_mg_w[z] = [0] * 64
        flat_mg_b[z] = [0] * 64
        flat_eg_w[z] = [0] * 64
        flat_eg_b[z] = [0] * 64

        mg_val = mg_values[pt]
        eg_val = eg_values[pt]

        if pt == Pawn:
            mg_table = piece_square_tables[Pawn]
            eg_table = piece_square_tables['pawn_endgame']
        elif pt == King:
            mg_table = piece_square_tables['king_midgame']
            eg_table = piece_square_tables['king_endgame']
        else:
            mg_table = piece_square_tables[pt]
            eg_table = piece_square_tables[pt]

        for r in range(8):
            for c in range(8):
                sq_w = r * 8 + c
                sq_b = (7 - r) * 8 + c
                flat_mg_w[z][sq_w] = mg_val + mg_table[r][c]
                flat_mg_b[z][sq_b] = mg_val + mg_table[r][c]
                flat_eg_w[z][sq_w] = eg_val + eg_table[r][c]
                flat_eg_b[z][sq_b] = eg_val + eg_table[r][c]

    return flat_mg_w, flat_mg_b, flat_eg_w, flat_eg_b
