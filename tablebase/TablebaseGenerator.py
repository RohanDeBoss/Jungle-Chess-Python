# TablebaseGenerator.py (v24.7 - standardized Python Stage 1+2)

import os
import sys
import time
import signal
import errno
import uuid
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from itertools import combinations_with_replacement
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from GameLogic import *
from array import array
from tablebase.TablebaseFormat import infer_table_dtype

TB_DIR = os.path.join(PROJECT_ROOT, "TBs")
os.makedirs(TB_DIR, exist_ok=True)
TEMP_DIR = os.path.join(TB_DIR, "temp")
os.makedirs(TEMP_DIR, exist_ok=True)

TB_SUFFIX = "_tb8.bin"
TB_DTYPE = np.int16        # in-RAM working dtype (array('h') buffers, BFS table)
TB_DISK_DTYPE = np.int8    # preferred on-disk dtype; use int16 when DTM exceeds int8
TB_WDL_MARKER_SUFFIX = ".wdl"
MAX_DTM = 30000            # BFS working ceiling; the in-memory table is int16
INT8_DTM_LIMIT = 127
LONGEST_MATES_NOTE_FILE = os.path.join(TB_DIR, "longest_mates_tb8.tsv")
LONGEST_MATE_KEY_PREFIX = "regen_"
TB_THREADS_SUBTRACT = 2
_IN_TABLE_SENTINEL = "IN_TABLE"
PIECE_CLASS_BY_NAME = {
    "Queen": Queen, "Rook": Rook, "Knight": Knight, "Bishop": Bishop, "Pawn": Pawn,
}
_PIECE_CANONICAL_ORDER = {Bishop: 0, Knight: 1, Pawn: 2, Queen: 3, Rook: 4}
_CONSOLE_INTERRUPT_SIGNALS = [signal.SIGINT]
if hasattr(signal, "SIGBREAK"):
    _CONSOLE_INTERRUPT_SIGNALS.append(signal.SIGBREAK)

# ==============================================================================
# FAST SYMMETRY MAPPINGS
# ==============================================================================
SYMMETRY_MAP = [[0]*8 for _ in range(64)]
for r in range(8):
    for c in range(8):
        sq = r * 8 + c
        SYMMETRY_MAP[sq][0] = r * 8 + c
        SYMMETRY_MAP[sq][1] = r * 8 + (7 - c)
        SYMMETRY_MAP[sq][2] = (7 - r) * 8 + c
        SYMMETRY_MAP[sq][3] = (7 - r) * 8 + (7 - c)
        SYMMETRY_MAP[sq][4] = c * 8 + r
        SYMMETRY_MAP[sq][5] = c * 8 + (7 - r)
        SYMMETRY_MAP[sq][6] = (7 - c) * 8 + r
        SYMMETRY_MAP[sq][7] = (7 - c) * 8 + (7 - r)

PAWN_VALID_T = [0 if (sq % 8) <= 3 else 1 for sq in range(64)]
PAWN_WK_SQUARES = [r*8+c for r in range(8) for c in range(4)]
PAWN_WK_IDX = {sq: i for i, sq in enumerate(PAWN_WK_SQUARES)}

NON_PAWN_WK_SQUARES = []
for c in range(4):
    for r in range(c + 1):
        NON_PAWN_WK_SQUARES.append(r * 8 + c)
NON_PAWN_WK_IDX = {sq: i for i, sq in enumerate(NON_PAWN_WK_SQUARES)}

NON_PAWN_VALID_TS = [[] for _ in range(64)]
for sq in range(64):
    for t in range(8):
        if SYMMETRY_MAP[sq][t] in NON_PAWN_WK_IDX:
            NON_PAWN_VALID_TS[sq].append(t)

# ==============================================================================
# CANONICAL FLATS
# ==============================================================================

def _canonical_flat_3(wk, p1, bk, turn, has_pawn):
    if has_pawn:
        t = PAWN_VALID_T[wk]
        m_wk = PAWN_WK_IDX[SYMMETRY_MAP[wk][t]]
        m_p1, m_bk = SYMMETRY_MAP[p1][t], SYMMETRY_MAP[bk][t]
        return ((m_wk * 64 + m_p1) * 64 + m_bk) * 2 + turn
    else:
        best = None
        for t in NON_PAWN_VALID_TS[wk]:
            m = (NON_PAWN_WK_IDX[SYMMETRY_MAP[wk][t]], SYMMETRY_MAP[p1][t], SYMMETRY_MAP[bk][t])
            if best is None or m < best: best = m
        return ((best[0] * 64 + best[1]) * 64 + best[2]) * 2 + turn

def _canonical_flat_4(wk, p1, p2, bk, turn, has_pawn, same_piece):
    if has_pawn:
        t = PAWN_VALID_T[wk]
        m_wk = PAWN_WK_IDX[SYMMETRY_MAP[wk][t]]
        m_p1, m_p2, m_bk = SYMMETRY_MAP[p1][t], SYMMETRY_MAP[p2][t], SYMMETRY_MAP[bk][t]
        if same_piece and m_p1 > m_p2: m_p1, m_p2 = m_p2, m_p1
        return (((m_wk * 64 + m_p1) * 64 + m_p2) * 64 + m_bk) * 2 + turn
    else:
        best = None
        for t in NON_PAWN_VALID_TS[wk]:
            m_p1, m_p2 = SYMMETRY_MAP[p1][t], SYMMETRY_MAP[p2][t]
            if same_piece and m_p1 > m_p2: m_p1, m_p2 = m_p2, m_p1
            m = (NON_PAWN_WK_IDX[SYMMETRY_MAP[wk][t]], m_p1, m_p2, SYMMETRY_MAP[bk][t])
            if best is None or m < best: best = m
        return (((best[0] * 64 + best[1]) * 64 + best[2]) * 64 + best[3]) * 2 + turn

def _canonical_flat_4vs(wk, wp, bk, bp, turn, has_pawn):
    if has_pawn:
        t = PAWN_VALID_T[wk]
        m_wk = PAWN_WK_IDX[SYMMETRY_MAP[wk][t]]
        m_wp, m_bk, m_bp = SYMMETRY_MAP[wp][t], SYMMETRY_MAP[bk][t], SYMMETRY_MAP[bp][t]
        return (((m_wk * 64 + m_wp) * 64 + m_bk) * 64 + m_bp) * 2 + turn
    else:
        best = None
        for t in NON_PAWN_VALID_TS[wk]:
            m = (NON_PAWN_WK_IDX[SYMMETRY_MAP[wk][t]], SYMMETRY_MAP[wp][t], SYMMETRY_MAP[bk][t], SYMMETRY_MAP[bp][t])
            if best is None or m < best: best = m
        return (((best[0] * 64 + best[1]) * 64 + best[2]) * 64 + best[3]) * 2 + turn

def _canonical_flat_5(wk, p1, p2, p3, bk, turn, has_pawn, p1n, p2n, p3n):
    if has_pawn:
        t = PAWN_VALID_T[wk]
        m_wk = PAWN_WK_IDX[SYMMETRY_MAP[wk][t]]
        m_bk = SYMMETRY_MAP[bk][t]
        m1, m2, m3 = SYMMETRY_MAP[p1][t], SYMMETRY_MAP[p2][t], SYMMETRY_MAP[p3][t]
        if p1n == p2n and m1 > m2: m1, m2 = m2, m1
        if p2n == p3n and m2 > m3: m2, m3 = m3, m2
        if p1n == p2n and m1 > m2: m1, m2 = m2, m1
        return ((((m_wk * 64 + m1) * 64 + m2) * 64 + m3) * 64 + m_bk) * 2 + turn
    else:
        best = None
        for t in NON_PAWN_VALID_TS[wk]:
            m_bk = SYMMETRY_MAP[bk][t]
            m1, m2, m3 = SYMMETRY_MAP[p1][t], SYMMETRY_MAP[p2][t], SYMMETRY_MAP[p3][t]
            if p1n == p2n and m1 > m2: m1, m2 = m2, m1
            if p2n == p3n and m2 > m3: m2, m3 = m3, m2
            if p1n == p2n and m1 > m2: m1, m2 = m2, m1
            m = (NON_PAWN_WK_IDX[SYMMETRY_MAP[wk][t]], m1, m2, m3, m_bk)
            if best is None or m < best: best = m
        return ((((best[0] * 64 + best[1]) * 64 + best[2]) * 64 + best[3]) * 64 + best[4]) * 2 + turn

def _canonical_flat_5vs(wk, wp1, wp2, bk, bp, turn, has_pawn, wp1n, wp2n):
    if has_pawn:
        t = PAWN_VALID_T[wk]
        m_wk = PAWN_WK_IDX[SYMMETRY_MAP[wk][t]]
        m1, m2 = SYMMETRY_MAP[wp1][t], SYMMETRY_MAP[wp2][t]
        if wp1n == wp2n and m1 > m2: m1, m2 = m2, m1
        m_bk, m_bp = SYMMETRY_MAP[bk][t], SYMMETRY_MAP[bp][t]
        return ((((m_wk * 64 + m1) * 64 + m2) * 64 + m_bk) * 64 + m_bp) * 2 + turn
    else:
        best = None
        for t in NON_PAWN_VALID_TS[wk]:
            m1, m2 = SYMMETRY_MAP[wp1][t], SYMMETRY_MAP[wp2][t]
            if wp1n == wp2n and m1 > m2: m1, m2 = m2, m1
            m_bk, m_bp = SYMMETRY_MAP[bk][t], SYMMETRY_MAP[bp][t]
            m = (NON_PAWN_WK_IDX[SYMMETRY_MAP[wk][t]], m1, m2, m_bk, m_bp)
            if best is None or m < best: best = m
        return ((((best[0] * 64 + best[1]) * 64 + best[2]) * 64 + best[3]) * 64 + best[4]) * 2 + turn

# ==============================================================================
# SHARED HELPERS & LOADERS
# ==============================================================================

def _fmt_elapsed(seconds):
    if seconds >= 60:
        m = int(seconds // 60); s = seconds - m * 60
        return f"{m}m {s:.1f}s"
    return f"{seconds:.1f}s"

def _main_interrupt_handler(signum, frame):
    print("\n[Interrupt ignored] Use Ctrl+C again if stuck.", flush=True)

def _install_main_interrupt_ignores():
    for sig in _CONSOLE_INTERRUPT_SIGNALS:
        try: signal.signal(sig, _main_interrupt_handler)
        except Exception: pass

def _install_worker_interrupt_ignores():
    for sig in _CONSOLE_INTERRUPT_SIGNALS:
        try: signal.signal(sig, signal.SIG_IGN)
        except Exception: pass

_WINDOWS_CONSOLE_CLOSE_HANDLER = None

def _pid_is_running(pid):
    """Return True unless the OS can confirm that this PID no longer exists."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL

        process = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            # ERROR_INVALID_PARAMETER / ERROR_NOT_FOUND mean the PID is gone.
            return ctypes.get_last_error() not in (87, 1168)
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(process, ctypes.byref(exit_code)):
                return True
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(process)

    try:
        os.kill(pid, 0)
        return True
    except OSError as exc:
        if exc.errno == errno.ESRCH or getattr(exc, "winerror", None) in (87, 1168):
            return False
        # Permission errors mean the process exists; unknown errors are treated
        # conservatively so a live generator's lock is never casually removed.
        return True

def _remove_stale_generator_lock(lock_path):
    """Remove a lock only when its recorded owner PID is confirmed dead."""
    try:
        with open(lock_path, "r", encoding="ascii") as lock_file:
            original = lock_file.read().strip()
    except FileNotFoundError:
        return True
    except OSError:
        return False

    fields = original.split()
    if not fields or not fields[0].isdigit() or _pid_is_running(int(fields[0])):
        return False

    # A second read avoids deleting a lock that another generator replaced
    # while the stale owner's process status was being checked.
    try:
        with open(lock_path, "r", encoding="ascii") as lock_file:
            if lock_file.read().strip() != original:
                return False
        os.remove(lock_path)
        print(f"[Lock] Removed stale generator lock from PID {fields[0]}.", flush=True)
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False

def _install_windows_console_close_handler(cleanup):
    """Run lock cleanup when Windows closes the console hosting this process."""
    global _WINDOWS_CONSOLE_CLOSE_HANDLER
    if os.name != "nt":
        return

    import ctypes
    from ctypes import wintypes
    handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

    @handler_type
    def console_handler(control_type):
        # CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
        if control_type in (2, 5, 6):
            try:
                cleanup()
            except Exception:
                pass
            return True
        return False

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetConsoleCtrlHandler.argtypes = (handler_type, wintypes.BOOL)
    kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL
    if not kernel32.SetConsoleCtrlHandler(console_handler, True):
        raise ctypes.WinError(ctypes.get_last_error())
    # Keep the callback alive for as long as Windows may call it.
    _WINDOWS_CONSOLE_CLOSE_HANDLER = (console_handler, kernel32)

def _infer_disk_dtype(filename, shape):
    """Delegate table dtype validation to the shared tablebase format helper."""
    return infer_table_dtype(filename, shape)

def _load_3man_table_file(filename):
    try:
        has_pawn = "Pawn" in os.path.basename(filename)
        shape = (32 if has_pawn else 10, 64, 64, 2)
        disk_dtype = _infer_disk_dtype(filename, shape)
        return np.memmap(filename, dtype=disk_dtype, mode='r', shape=shape)
    except Exception as e:
        print(f"\n[Loader Error] Failed to map 3-man table {filename}: {e}", flush=True)
        raise e

def _load_4man_table_file(filename):
    try:
        has_pawn = "Pawn" in os.path.basename(filename)
        shape = (32 if has_pawn else 10, 64, 64, 64, 2)
        disk_dtype = _infer_disk_dtype(filename, shape)
        return np.memmap(filename, dtype=disk_dtype, mode='r', shape=shape)
    except Exception as e:
        print(f"\n[Loader Error] Failed to map 4-man table {filename}: {e}", flush=True)
        raise e

def _load_5man_table_file(filename):
    try:
        has_pawn = "Pawn" in os.path.basename(filename)
        shape = (32 if has_pawn else 10, 64, 64, 64, 64, 2)
        disk_dtype = _infer_disk_dtype(filename, shape)
        return np.memmap(filename, dtype=disk_dtype, mode='r', shape=shape)
    except Exception as e:
        print(f"\n[Loader Error] Failed to map 5-man table {filename}: {e}", flush=True)
        raise e

def _flip(pos):
    return (7 - pos[0], pos[1])

def _safe_record_longest_mate(table_key, max_dtm, decisive, remaining, elapsed_seconds, storage_format):
    try:
        records = {}
        if os.path.exists(LONGEST_MATES_NOTE_FILE):
            import re
            with open(LONGEST_MATES_NOTE_FILE, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip().lstrip("\ufeff")
                    if not line or any(line.startswith(x) for x in ("#", "Table", "---")): continue
                    parts = re.split(r'\s{2,}|\t', line)
                    if len(parts) >= 6:
                        if len(parts) >= 7 and parts[2] in {"tb8", "tb16"}:
                            records[parts[0]] = [parts[1], parts[2], parts[3].replace(',', ''),
                                                 parts[4].replace(',', ''), parts[5], parts[6]]
                        else:
                            records[parts[0]] = [parts[1], "tb8", parts[2].replace(',', ''),
                                                 parts[3].replace(',', ''), parts[4], parts[5]]
        records[f"{LONGEST_MATE_KEY_PREFIX}{table_key}"] = [
            str(int(max_dtm)), storage_format, str(int(decisive)), str(int(remaining)),
            f"{elapsed_seconds / 60.0:.1f}", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        ]
        w_table = 35; w_dtm = 6; w_storage = 8; w_wins = 14; w_draws = 14; w_time = 10; w_utc = 20
        with open(LONGEST_MATES_NOTE_FILE, "w", encoding="utf-8") as f:
            header = (f"{'Table':<{w_table}}  {'DTM':>{w_dtm}}  {'Storage':<{w_storage}}  "
                      f"{'Decisive':>{w_wins}}  "
                      f"{'Drawn':>{w_draws}}  {'Min':>{w_time}}  {'Updated (UTC)':<{w_utc}}")
            f.write(header + "\n"); f.write("-" * len(header) + "\n")
            for key in sorted(records.keys()):
                r = records[key]
                f.write(f"{key:<{w_table}}  {r[0]:>{w_dtm}}  {r[1]:<{w_storage}}  "
                        f"{int(r[2]):>{w_wins},}  {int(r[3]):>{w_draws},}  "
                        f"{r[4]:>{w_time}}  {r[5]:<{w_utc}}\n")
    except Exception as e:
        print(f"[LongestMate] Warning: failed to update note file ({e})")

def _write_dense_table(filename, total_positions, solved_flats_np, solved_values):
    # +DTM = STM wins, -DTM = STM loses, 0 = draw/unsolved. Keep the compact
    # int8 format when possible and use int16 only for tables with longer DTM.
    # Replace atomically so a crash cannot leave a final-looking partial table.
    out_dtype = TB_DISK_DTYPE
    if len(solved_values):
        lo, hi = int(solved_values.min()), int(solved_values.max())
        if lo < -32767 or hi > 32767:
            raise OverflowError(f"DTM range [{lo}, {hi}] does not fit int16 tablebase format")
        if lo < -INT8_DTM_LIMIT or hi > INT8_DTM_LIMIT:
            out_dtype = np.int16
            print(
                f"[Write] DTM range [{lo}, {hi}] exceeds int8; writing int16 table",
                flush=True,
            )
    storage_format = "tb16" if out_dtype == np.int16 else "tb8"
    tmp_filename = f"{filename}.{os.getpid()}.tmp"
    try:
        dense_table = np.memmap(tmp_filename, dtype=out_dtype, mode='w+', shape=(total_positions,))
        try:
            dense_table[:] = 0
            dense_table[solved_flats_np] = np.asarray(solved_values).astype(out_dtype)
            dense_table.flush()
        finally:
            dense_table._mmap.close()
            del dense_table

        for attempt in range(6):
            try:
                os.replace(tmp_filename, filename)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.2 * (attempt + 1))
        return storage_format
    except BaseException:
        try:
            os.remove(tmp_filename)
        except OSError:
            pass
        raise

def _write_wdl_marker(filename):
    with open(filename + TB_WDL_MARKER_SUFFIX, "w", encoding="utf-8") as f:
        f.write("side-to-move signed WDL/DTM\n")

def _make_temp_graph_paths(output_filename):
    base_name = os.path.basename(output_filename).replace(TB_SUFFIX, "")
    run_prefix = f"{base_name}_{os.getpid()}_{time.time_ns()}"
    tmp_b2w = os.path.join(TEMP_DIR, f"{run_prefix}_tmp_b2w.bin")
    tmp_w2b = os.path.join(TEMP_DIR, f"{run_prefix}_tmp_w2b.bin")
    return run_prefix, tmp_b2w, tmp_w2b

class _IdentityMap:
    def __getitem__(self, idx):
        return idx

def _sort_unsolved_flats(unsolved_flats):
    unsolved_flats_np = np.frombuffer(unsolved_flats, dtype=np.uint32)
    # Fast path: Because of Patch A (imap), chunks arrive in order, so states are already sorted!
    if len(unsolved_flats_np) < 2 or bool(np.all(unsolved_flats_np[1:] > unsolved_flats_np[:-1])):
        return unsolved_flats_np, slice(None), _IdentityMap()

    # Fallback only if an out-of-order chunk ever slips through
    sort_idx = np.argsort(unsolved_flats_np).astype(np.uint32)
    old_to_new = np.empty_like(sort_idx)
    old_to_new[sort_idx] = np.arange(len(sort_idx), dtype=np.uint32)
    return unsolved_flats_np[sort_idx], sort_idx, old_to_new

# ==============================================================================
# DISK-BACKED ZERO-RAM CSR BUILDER & FLAT BFS
# ==============================================================================

def _build_csr_from_disk(unsolved_flats_np, edges_file, prefix, old_to_new):
    """
    Reads a temporary binary file containing (cflat, parent_idx) uint32 pairs.
    Splits into bins, sorts in-memory sequentially, and writes to memmap.
    Keeps RAM footprint < 2GB even for 16GB edge files.
    """
    num_states = len(unsolved_flats_np)
    num_bins = 64
    bin_files = [open(os.path.join(TEMP_DIR, f"{prefix}_bin_{b}.bin"), "wb") for b in range(num_bins)]
    
    chunk_size = 10_000_000 
    with open(edges_file, "rb") as f:
        while True:
            buf = f.read(chunk_size * 8)
            if not buf: break
            data = np.frombuffer(buf, dtype=np.uint32).reshape(-1, 2)
            cflats = data[:, 0]
            parents = data[:, 1]
            
            # Sort the chunk by child flat first: searchsorted then walks the big array
            # nearly sequentially, and v_idx comes out non-decreasing so the 64 bins are
            # contiguous slices (one pass instead of 64 full-chunk mask scans).
            order = np.argsort(cflats)
            cflats = cflats[order]
            parents = parents[order]
            idxs = np.searchsorted(unsolved_flats_np, cflats)
            valid = (idxs < num_states) & (unsolved_flats_np[np.minimum(idxs, num_states-1)] == cflats)
            
            v_idx = idxs[valid]
            v_par = old_to_new[parents[valid]]
            
            if len(v_idx) == 0: continue
            
            bin_assignments = ((v_idx.astype(np.uint64) * num_bins) // num_states).astype(np.int64)
            bounds = np.searchsorted(bin_assignments, np.arange(num_bins + 1), side="left")
            
            for b in range(num_bins):
                lo, hi = int(bounds[b]), int(bounds[b + 1])
                if hi > lo:
                    arr = np.empty((hi - lo, 2), dtype=np.uint32)
                    arr[:, 0] = v_idx[lo:hi]
                    arr[:, 1] = v_par[lo:hi]
                    bin_files[b].write(arr.tobytes())
                    
    for f in bin_files: f.close()
    
    head_file = os.path.join(TEMP_DIR, f"{prefix}_head_u64.bin")
    # Keep 64-bit offsets disk-backed: the largest pawn tables cannot fit two
    # full CSR head arrays in available RAM.
    head = np.memmap(head_file, dtype=np.uint64, mode="w+", shape=(num_states + 1,))
    head[:] = 0
    edges_out_file = os.path.join(TEMP_DIR, f"{prefix}_edges.bin")
    
    with open(edges_out_file, "wb") as f_out:
        for b in range(num_bins):
            bin_path = os.path.join(TEMP_DIR, f"{prefix}_bin_{b}.bin")
            if os.path.exists(bin_path):
                with open(bin_path, "rb") as f_bin:
                    data = np.fromfile(f_bin, dtype=np.uint32).reshape(-1, 2)
                if len(data) > 0:
                    v_idx = data[:, 0]
                    v_par = data[:, 1]
                    
                    sort_i = np.argsort(v_idx)
                    v_idx = v_idx[sort_i]
                    v_par = v_par[sort_i]
                    
                    unique_idx, counts = np.unique(v_idx, return_counts=True)
                    head[unique_idx + 1] = counts
                    
                    f_out.write(v_par.tobytes())
                del data
                try:
                    os.remove(bin_path)
                except Exception:
                    time.sleep(0.02)
                    try:
                        os.remove(bin_path)
                    except Exception:
                        pass
            
    edge_bytes = os.path.getsize(edges_out_file)
    edge_itemsize = np.dtype(np.uint32).itemsize
    if edge_bytes % edge_itemsize:
        raise ValueError(f"CSR edge file has a partial uint32 entry: {edge_bytes:,} bytes")
    expected_edges = edge_bytes // edge_itemsize

    # Prefix-sum in bounded chunks to avoid an in-RAM copy of this large array.
    carry = 0
    prefix_chunk_size = 1_000_000
    for start in range(0, num_states + 1, prefix_chunk_size):
        end = min(start + prefix_chunk_size, num_states + 1)
        block = np.asarray(head[start:end]).copy()
        np.cumsum(block, dtype=np.uint64, out=block)
        if carry:
            block += carry
        head[start:end] = block
        carry = int(block[-1])
    head.flush()
    if int(head[-1]) != expected_edges:
        raise OverflowError(
            f"CSR offset mismatch: head says {int(head[-1]):,}, "
            f"edge file holds {expected_edges:,}"
        )
    if expected_edges == 0:
        edges_out = np.empty(0, dtype=np.uint32)
    else:
        edges_out = np.memmap(edges_out_file, dtype=np.uint32, mode='r')
    
    return head, edges_out, edges_out_file, head_file

def _run_flat_bfs_py(unsolved_flats_np, init_table_np, init_out_degree_np,
                  wtm_promo_wins_idx, wtm_promo_wins_val,
                  btm_promo_losses_idx, btm_promo_losses_val,
                  b2w_head, b2w_edges, w2b_head, w2b_edges,
                  start_time):
                  
    num_states = len(unsolved_flats_np)
    local_table = init_table_np.astype(TB_DTYPE)
    out_degree = init_out_degree_np.copy()
    max_child_dtm = np.zeros(num_states, dtype=np.uint16)
    
    queues = [array('I') for _ in range(MAX_DTM + 2)]
    solved_count = 0
    pending_count = 0

    def _queue_forced_win(state_idx, dtm_value):
        nonlocal solved_count, pending_count
        dtm_int = int(dtm_value)
        curr = int(local_table[state_idx])
        if curr != 0:
            if curr > 0 and dtm_int < curr:
                pass
            else:
                return False
        if dtm_int > MAX_DTM:
            raise OverflowError(f"working int16 DTM overflow: {dtm_int}")
        local_table[state_idx] = dtm_int
        queues[dtm_int].append(int(state_idx))
        if curr == 0:
            solved_count += 1
        pending_count += 1
        return True

    def _queue_forced_loss(state_idx, dtm_value):
        nonlocal solved_count, pending_count
        if local_table[state_idx] != 0:
            return False
        dtm_int = int(dtm_value)
        if dtm_int > MAX_DTM:
            raise OverflowError(f"working int16 DTM overflow: {dtm_int}")
        local_table[state_idx] = -dtm_int
        queues[dtm_int].append(int(state_idx))
        solved_count += 1
        pending_count += 1
        return True
    
    solved_idxs = np.where(local_table != 0)[0]
    for idx in solved_idxs:
        dtm = abs(int(local_table[idx]))
        queues[dtm].append(idx)
        solved_count += 1
        pending_count += 1
        
    for i in range(len(wtm_promo_wins_idx)):
        idx = wtm_promo_wins_idx[i]
        val = wtm_promo_wins_val[i]
        if local_table[idx] == 0:
            _queue_forced_win(idx, val)
            
    for i in range(len(btm_promo_losses_idx)):
        idx = btm_promo_losses_idx[i]
        val = btm_promo_losses_val[i]
        if local_table[idx] == 0 and out_degree[idx] != 65535:
            if val > max_child_dtm[idx]:
                max_child_dtm[idx] = val
            out_degree[idx] -= 1
            if out_degree[idx] == 0:
                dtm = int(max_child_dtm[idx]) + 1
                _queue_forced_loss(idx, dtm)
            
    max_dtm_solved = 1 if solved_count > 0 else 0
    
    print(f"[Stage 3] BFS start (working int16; disk auto-selects int8/int16) | Terminal (DTM 1): {solved_count:,} | "
          f"Elapsed so far: {_fmt_elapsed(time.time() - start_time)}", flush=True)

    for dtm in range(1, MAX_DTM + 1):
        q = queues[dtm]
        if not q: continue
        max_dtm_solved = dtm
        
        q_arr = np.frombuffer(q, dtype=np.uint32)
        pending_count -= len(q)
        changed = 0
        
        for idx in q_arr:
            t_idx = unsolved_flats_np[idx] & 1
            
            if local_table[idx] == 0:
                local_table[idx] = dtm if t_idx == 0 else -dtm
                solved_count += 1
                changed += 1
            elif abs(local_table[idx]) != dtm:
                continue 
                
            if t_idx == 1: 
                start_e, end_e = b2w_head[idx], b2w_head[idx+1]
                for p_idx in b2w_edges[start_e:end_e]:
                    if _queue_forced_win(p_idx, dtm + 1):
                        changed += 1
                        
            else: 
                start_e, end_e = w2b_head[idx], w2b_head[idx+1]
                for p_idx in w2b_edges[start_e:end_e]:
                    if local_table[p_idx] != 0:
                        continue
                    if out_degree[p_idx] == 65535: continue
                    if max_child_dtm[p_idx] < dtm:
                        max_child_dtm[p_idx] = dtm
                    out_degree[p_idx] -= 1
                    if out_degree[p_idx] == 0:
                        p_dtm = int(max_child_dtm[p_idx]) + 1
                        if _queue_forced_loss(p_idx, p_dtm):
                            changed += 1
                            
        queues[dtm] = None  # Free RAM dynamically
        
        if dtm == MAX_DTM and pending_count > 0:
            raise OverflowError(f"working int16 DTM overflowed MAX_DTM={MAX_DTM}.")

        print(f"  [DTM {dtm:^3}] Solved: {solved_count:,}/{num_states:,} "
              f"| Next Q: {len(queues[dtm+1]):<6,} | Held: {pending_count:<6,} ", flush=True)

    return local_table, max_dtm_solved, solved_count


def _append_full_wdl_state(flat, trans, unsolved_flats, init_table,
                           init_out_degree, init_max_child_dtm, f_b2w, f_w2b):
    i = len(unsolved_flats)
    unsolved_flats.append(flat)

    terminal_value = int(trans[1])
    known_values = trans[2]
    child_flats = trans[3]

    if terminal_value:
        init_table.append(terminal_value)
        init_out_degree.append(0)
        init_max_child_dtm.append(0)
    else:
        forced_win_dtm = None
        max_known_child_win = 0
        has_draw_escape = False

        for raw_val in known_values:
            val = int(raw_val)
            if val < 0:
                dtm = abs(val) + 1
                forced_win_dtm = dtm if forced_win_dtm is None else min(forced_win_dtm, dtm)
            elif val > 0:
                if val > max_known_child_win:
                    max_known_child_win = val
            else:
                has_draw_escape = True

        if forced_win_dtm is not None:
            init_table.append(forced_win_dtm)
            init_out_degree.append(0)
            init_max_child_dtm.append(0)
        elif has_draw_escape:
            init_table.append(0)
            init_out_degree.append(65535)
            init_max_child_dtm.append(max_known_child_win)
        elif not child_flats:
            init_table.append(-(max_known_child_win + 1))
            init_out_degree.append(0)
            init_max_child_dtm.append(0)
        else:
            init_table.append(0)
            init_out_degree.append(len(child_flats))
            init_max_child_dtm.append(max_known_child_win)

    if child_flats:
        arr = np.empty((len(child_flats), 2), dtype=np.uint32)
        arr[:, 0] = child_flats
        arr[:, 1] = i
        if (flat & 1) == 0:
            f_b2w.write(arr.tobytes())
        else:
            f_w2b.write(arr.tobytes())


def _run_flat_bfs_full_wdl_py(unsolved_flats_np, init_table_np,
                           init_out_degree_np, init_max_child_dtm_np,
                           b2w_head, b2w_edges, w2b_head, w2b_edges,
                           start_time):
    num_states = len(unsolved_flats_np)
    local_table = init_table_np.astype(TB_DTYPE)
    out_degree = init_out_degree_np.copy()
    max_child_dtm = init_max_child_dtm_np.copy()

    queues = [array('I') for _ in range(MAX_DTM + 2)]
    solved_count = 0
    pending_count = 0

    def _queue_value(state_idx, signed_value):
        nonlocal solved_count, pending_count
        val = int(signed_value)
        if val == 0:
            return False
        curr = int(local_table[state_idx])
        if curr != 0:
            if val > 0 and curr > 0 and val < curr:
                pass
            else:
                return False
        dtm = abs(val)
        if dtm > MAX_DTM:
            raise OverflowError(f"working int16 DTM overflow: {dtm}")
        local_table[state_idx] = val
        queues[dtm].append(int(state_idx))
        if curr == 0:
            solved_count += 1
        pending_count += 1
        return True

    for idx, val in enumerate(local_table):
        if val != 0:
            dtm = abs(int(val))
            if dtm > MAX_DTM:
                raise OverflowError(f"working int16 DTM overflow: {dtm}")
            queues[dtm].append(idx)
            solved_count += 1
            pending_count += 1

    max_dtm_solved = 1 if solved_count > 0 else 0

    print(f"[Stage 3] Full WDL BFS start (working int16; disk auto-selects int8/int16) | Seeded: {solved_count:,} | "
          f"Elapsed so far: {_fmt_elapsed(time.time() - start_time)}", flush=True)

    for dtm in range(1, MAX_DTM + 1):
        q = queues[dtm]
        if not q:
            continue

        max_dtm_solved = dtm
        q_arr = np.frombuffer(q, dtype=np.uint32)
        pending_count -= len(q)
        changed = 0

        for idx in q_arr:
            child_val = int(local_table[idx])
            if child_val == 0 or abs(child_val) != dtm:
                continue

            t_idx = unsolved_flats_np[idx] & 1
            if t_idx == 1:
                start_e, end_e = b2w_head[idx], b2w_head[idx + 1]
                parent_edges = b2w_edges[start_e:end_e]
            else:
                start_e, end_e = w2b_head[idx], w2b_head[idx + 1]
                parent_edges = w2b_edges[start_e:end_e]

            for p_idx in parent_edges:
                if child_val < 0:
                    if _queue_value(p_idx, dtm + 1):
                        changed += 1
                    continue

                if local_table[p_idx] != 0:
                    continue

                if out_degree[p_idx] == 65535:
                    continue
                if max_child_dtm[p_idx] < dtm:
                    max_child_dtm[p_idx] = dtm
                out_degree[p_idx] -= 1
                if out_degree[p_idx] == 0:
                    p_dtm = int(max_child_dtm[p_idx]) + 1
                    if _queue_value(p_idx, -p_dtm):
                        changed += 1

        queues[dtm] = None  # Free RAM dynamically

        if dtm == MAX_DTM and pending_count > 0:
            raise OverflowError(f"working int16 DTM overflowed MAX_DTM={MAX_DTM}.")

        print(f"  [DTM {dtm:^3}] Solved: {solved_count:,}/{num_states:,} "
              f"| Next Q: {len(queues[dtm+1]):<6,} | Held: {pending_count:<6,} "
              f"| New: {changed:<6,}", flush=True)

    return local_table, max_dtm_solved, solved_count


def _numba_bfs(unsolved_flats_np, init_table_np, init_out_degree_np, init_max_child_dtm_np,
               wtm_idx, wtm_val, btm_idx, btm_val,
               b2w_head, b2w_edges, w2b_head, w2b_edges, start_time):
    try:
        from TBTransition import bfs_kernel
    except ImportError:
        from tablebase.TBTransition import bfs_kernel

    n = len(unsolved_flats_np)
    local_table = init_table_np.astype(TB_DTYPE)
    out_degree = np.array(init_out_degree_np, dtype=np.uint16, order="C", copy=True)
    if init_max_child_dtm_np is None:
        max_child = np.zeros(n, dtype=np.uint16)
    else:
        max_child = np.array(init_max_child_dtm_np, dtype=np.uint16, order="C", copy=True)
    wi = np.ascontiguousarray(wtm_idx, dtype=np.int64)
    wv = np.ascontiguousarray(wtm_val, dtype=np.int64)
    bi = np.ascontiguousarray(btm_idx, dtype=np.int64)
    bv = np.ascontiguousarray(btm_val, dtype=np.int64)
    init_cap = int(np.count_nonzero(local_table)) + len(wi) + len(bi) + (1 << 16)
    print(f"[Stage 3] Numba BFS start | States: {n:,} | "
          f"Elapsed so far: {_fmt_elapsed(time.time() - start_time)} "
          "(first run compiles the kernel)", flush=True)
    max_dtm_solved, solved = bfs_kernel(
        np.asarray(unsolved_flats_np), local_table, out_degree, max_child,
        np.asarray(b2w_head), np.asarray(b2w_edges),
        np.asarray(w2b_head), np.asarray(w2b_edges),
        wi, wv, bi, bv, MAX_DTM, init_cap, True)
    return local_table, int(max_dtm_solved), int(solved)


def _run_flat_bfs(unsolved_flats_np, init_table_np, init_out_degree_np,
                  wtm_promo_wins_idx, wtm_promo_wins_val,
                  btm_promo_losses_idx, btm_promo_losses_val,
                  b2w_head, b2w_edges, w2b_head, w2b_edges,
                  start_time):
    if os.environ.get("TB_PURE_PYTHON_BFS") == "1":
        return _run_flat_bfs_py(unsolved_flats_np, init_table_np, init_out_degree_np,
                                wtm_promo_wins_idx, wtm_promo_wins_val,
                                btm_promo_losses_idx, btm_promo_losses_val,
                                b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)
    return _numba_bfs(unsolved_flats_np, init_table_np, init_out_degree_np, None,
                      wtm_promo_wins_idx, wtm_promo_wins_val,
                      btm_promo_losses_idx, btm_promo_losses_val,
                      b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)


def _run_flat_bfs_full_wdl(unsolved_flats_np, init_table_np,
                           init_out_degree_np, init_max_child_dtm_np,
                           b2w_head, b2w_edges, w2b_head, w2b_edges,
                           start_time):
    if os.environ.get("TB_PURE_PYTHON_BFS") == "1":
        return _run_flat_bfs_full_wdl_py(unsolved_flats_np, init_table_np,
                                         init_out_degree_np, init_max_child_dtm_np,
                                         b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)
    empty = np.empty(0, dtype=np.int64)
    return _numba_bfs(unsolved_flats_np, init_table_np, init_out_degree_np,
                      init_max_child_dtm_np, empty, empty, empty, empty,
                      b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)


# ==============================================================================
# PACKED WORKER RESULTS (workers return numpy arrays; main process bulk-appends)
# ==============================================================================
import itertools

def _edge_array(items):
    """items: [(local_parent_idx, children_tuple)] -> (E,2) uint32 [child, local_parent]"""
    if not items:
        return np.empty((0, 2), np.uint32)
    counts = np.fromiter((len(c) for _, c in items), np.int64, len(items))
    total = int(counts.sum())
    out = np.empty((total, 2), np.uint32)
    out[:, 0] = np.fromiter(itertools.chain.from_iterable(c for _, c in items), np.uint32, total)
    out[:, 1] = np.repeat(np.fromiter((j for j, _ in items), np.uint32, len(items)), counts)
    return out

def _pack_same_side(results):
    n = len(results)
    flats = np.empty(n, np.uint32)
    table = np.zeros(n, np.int16)
    deg = np.zeros(n, np.uint16)
    wpi, wpv, bpi, bpv = [], [], [], []
    e_b2w, e_w2b = [], []
    for j, (flat, trans) in enumerate(results):
        flats[j] = flat
        if (flat & 1) == 0:
            if trans[1]:
                table[j] = 1
            else:
                deg[j] = len(trans[3])
                if trans[2]:
                    wpi.append(j); wpv.append(min(trans[2]))
            if trans[3]:
                e_b2w.append((j, trans[3]))
        else:
            if trans[1] == 0:
                table[j] = -1
            elif trans[2]:
                deg[j] = 65535
            else:
                promo_losses, children = trans[3], trans[4]
                deg[j] = len(children) + len(promo_losses)
                for v in promo_losses:
                    bpi.append(j); bpv.append(v)
                if children:
                    e_w2b.append((j, children))
    return (flats, table, deg,
            np.array(wpi, np.uint32), np.array(wpv, np.uint16),
            np.array(bpi, np.uint32), np.array(bpv, np.uint16),
            _edge_array(e_b2w), _edge_array(e_w2b))

class _SameSideAccum:
    """Bulk equivalent of the old per-state append loop (same array objects, same byte output)."""
    def __init__(self, flats, table, deg, wpi, wpv, bpi, bpv, f_b2w, f_w2b):
        self.flats, self.table, self.deg = flats, table, deg
        self.wpi, self.wpv, self.bpi, self.bpv = wpi, wpv, bpi, bpv
        self.f_b2w, self.f_w2b = f_b2w, f_w2b

    def add(self, p):
        flats, table, deg, wpi, wpv, bpi, bpv, e_b2w, e_w2b = p
        base = np.uint32(len(self.flats))
        self.flats.frombytes(flats.tobytes())
        self.table.frombytes(table.tobytes())
        self.deg.frombytes(deg.tobytes())
        if len(wpi):
            self.wpi.frombytes((wpi + base).astype(np.uint32).tobytes()); self.wpv.frombytes(wpv.tobytes())
        if len(bpi):
            self.bpi.frombytes((bpi + base).astype(np.uint32).tobytes()); self.bpv.frombytes(bpv.tobytes())
        if len(e_b2w):
            e_b2w[:, 1] += base; self.f_b2w.write(e_b2w.tobytes())
        if len(e_w2b):
            e_w2b[:, 1] += base; self.f_w2b.write(e_w2b.tobytes())

def _pack_full_wdl(results):
    """Same logic as _append_full_wdl_state, vectorised per chunk."""
    n = len(results)
    flats = np.empty(n, np.uint32)
    table = np.zeros(n, np.int16)
    deg = np.zeros(n, np.uint16)
    mcd = np.zeros(n, np.uint16)
    e_b2w, e_w2b = [], []
    for j, (flat, trans) in enumerate(results):
        flats[j] = flat
        terminal_value = int(trans[1]); known_values = trans[2]; child_flats = trans[3]
        if terminal_value:
            table[j] = terminal_value
        else:
            forced_win_dtm = None; max_known_child_win = 0; has_draw_escape = False
            for raw_val in known_values:
                val = int(raw_val)
                if val < 0:
                    dtm = abs(val) + 1
                    forced_win_dtm = dtm if forced_win_dtm is None else min(forced_win_dtm, dtm)
                elif val > 0:
                    if val > max_known_child_win:
                        max_known_child_win = val
                else:
                    has_draw_escape = True
            if forced_win_dtm is not None:
                table[j] = forced_win_dtm
            elif has_draw_escape:
                deg[j] = 65535; mcd[j] = max_known_child_win
            elif not child_flats:
                table[j] = -(max_known_child_win + 1)
            else:
                deg[j] = len(child_flats); mcd[j] = max_known_child_win
        if child_flats:
            (e_b2w if (flat & 1) == 0 else e_w2b).append((j, child_flats))
    return flats, table, deg, mcd, _edge_array(e_b2w), _edge_array(e_w2b)

class _FullWdlAccum:
    def __init__(self, flats, table, deg, mcd, f_b2w, f_w2b):
        self.flats, self.table, self.deg, self.mcd = flats, table, deg, mcd
        self.f_b2w, self.f_w2b = f_b2w, f_w2b

    def add(self, p):
        flats, table, deg, mcd, e_b2w, e_w2b = p
        base = np.uint32(len(self.flats))
        self.flats.frombytes(flats.tobytes())
        self.table.frombytes(table.tobytes())
        self.deg.frombytes(deg.tobytes())
        self.mcd.frombytes(mcd.tobytes())
        if len(e_b2w):
            e_b2w[:, 1] += base; self.f_b2w.write(e_b2w.tobytes())
        if len(e_w2b):
            e_w2b[:, 1] += base; self.f_w2b.write(e_w2b.tobytes())

# ==============================================================================
# 3-MAN GENERATOR
# ==============================================================================
_W_PIECE_NAME = None; _W_HAS_PAWN = False; _W_QUEEN_TABLE = None
_W3_BOARD = None; _W3_WK_OBJ = None; _W3_WP_OBJ = None; _W3_BK_OBJ = None

def _sync_board_z_lists(board):
    pbz = board.pieces_by_z
    pbz['white'] = [[] for _ in range(6)]
    pbz['black'] = [[] for _ in range(6)]
    for p in board.white_pieces:
        z_lst = pbz['white'][p.z_idx]
        p._z_list_pos = len(z_lst)
        z_lst.append(p)
    for p in board.black_pieces:
        z_lst = pbz['black'][p.z_idx]
        p._z_list_pos = len(z_lst)
        z_lst.append(p)

def _init_transition_worker(piece_name, queen_tb_file):
    _install_worker_interrupt_ignores()
    global _W_PIECE_NAME, _W_HAS_PAWN, _W_QUEEN_TABLE, _W3_BOARD, _W3_WK_OBJ, _W3_WP_OBJ, _W3_BK_OBJ
    _W_PIECE_NAME = piece_name; _W_HAS_PAWN = (piece_name == "Pawn")
    _W_QUEEN_TABLE = _load_3man_table_file(queen_tb_file) if (_W_HAS_PAWN and queen_tb_file) else None
    _W3_BOARD = Board(setup=False)
    _W3_WK_OBJ, _W3_WP_OBJ, _W3_BK_OBJ = King('white'), PIECE_CLASS_BY_NAME[piece_name]('white'), King('black')
    _W3_BOARD.white_pieces[:] = [_W3_WK_OBJ, _W3_WP_OBJ]; _W3_BOARD.black_pieces[:] = [_W3_BK_OBJ]
    pcz = _W3_BOARD.piece_counts_z; pcz['white'][King.z_idx] = pcz['black'][King.z_idx] = 1; pcz['white'][_W3_WP_OBJ.z_idx] += 1
    _sync_board_z_lists(_W3_BOARD)

def _worker_3_chunk(flats):
    return len(flats), _pack_same_side([r for f in flats if (r := _build_transition_worker(f)) is not None])

def _build_transition_worker(flat):
    rest = flat // 2; bk_sq = rest % 64; rest //= 64; p1_sq = rest % 64; wk_idx = rest // 64
    wk_sq = PAWN_WK_SQUARES[wk_idx] if _W_HAS_PAWN else NON_PAWN_WK_SQUARES[wk_idx]
    turn_is_white = (flat % 2 == 0); opp_turn_idx = 1 - (flat % 2)
    wk, p1, bk = (wk_sq//8, wk_sq%8), (p1_sq//8, p1_sq%8), (bk_sq//8, bk_sq%8)
    board = _W3_BOARD; g = board.grid
    for p in (_W3_WK_OBJ, _W3_WP_OBJ, _W3_BK_OBJ):
        if p.pos: g[p.pos[0]][p.pos[1]] = None
    _W3_WK_OBJ.pos, _W3_WP_OBJ.pos, _W3_BK_OBJ.pos = wk, p1, bk
    _W3_WK_OBJ._list_pos, _W3_WP_OBJ._list_pos, _W3_BK_OBJ._list_pos = 0, 1, 0
    g[wk[0]][wk[1]], g[p1[0]][p1[1]], g[bk[0]][bk[1]] = _W3_WK_OBJ, _W3_WP_OBJ, _W3_BK_OBJ
    board.white_king_pos, board.black_king_pos = wk, bk
    board.white_pieces[:] = [_W3_WK_OBJ, _W3_WP_OBJ]; board.black_pieces[:] = [_W3_BK_OBJ]
    if is_in_check(board, 'black' if turn_is_white else 'white'): return None
    moves = get_all_pseudo_legal_moves(board, 'white' if turn_is_white else 'black')
    if turn_is_white:
        immediate_win, promo_win_vals, child_flats = False, [], []
        for m in moves:
            record = board.make_move_track(m[0], m[1])
            if is_in_check(board, 'white'): board.unmake_move(record); continue
            wkp, bkp = board.white_king_pos, board.black_king_pos
            if not bkp or not has_legal_moves(board, 'black'):
                immediate_win = True; board.unmake_move(record); break
            if _W_HAS_PAWN:
                nk = next((x for x in board.white_pieces if not isinstance(x, King)), None)
                if nk is not None and isinstance(nk, Queen):
                    q_idx = _canonical_flat_3(wkp[0]*8+wkp[1], nk.pos[0]*8+nk.pos[1], bkp[0]*8+bkp[1], 1, False)
                    q_val = int(_W_QUEEN_TABLE.flat[q_idx])
                    if q_val < 0: promo_win_vals.append(abs(q_val) + 1)
                    board.unmake_move(record); continue
            p = next((x for x in board.white_pieces if not isinstance(x, King)), None)
            if p is not None:
                child_flats.append(_canonical_flat_3(wkp[0]*8+wkp[1], p.pos[0]*8+p.pos[1], bkp[0]*8+bkp[1], opp_turn_idx, _W_HAS_PAWN))
            board.unmake_move(record)
        return (flat, ('w', immediate_win, tuple(promo_win_vals), tuple(child_flats)))
    else:
        legal_moves, escape, child_flats = 0, False, []
        for m in moves:
            record = board.make_move_track(m[0], m[1])
            if is_in_check(board, 'black'): board.unmake_move(record); continue
            legal_moves += 1
            if not board.white_king_pos or len(board.white_pieces) < 2 or not has_legal_moves(board, 'white'):
                escape = True; board.unmake_move(record); continue
            if _W_HAS_PAWN:
                nk = next((x for x in board.white_pieces if not isinstance(x, King)), None)
                if nk is None or isinstance(nk, Queen): escape = True; board.unmake_move(record); continue
            p = next((x for x in board.white_pieces if not isinstance(x, King)), None)
            if p is None: escape = True; board.unmake_move(record); continue
            wkp, bkp = board.white_king_pos, board.black_king_pos
            child_flats.append(_canonical_flat_3(wkp[0]*8+wkp[1], p.pos[0]*8+p.pos[1], bkp[0]*8+bkp[1], opp_turn_idx, _W_HAS_PAWN))
            board.unmake_move(record)
        return (flat, ('b', legal_moves, escape, (), tuple(child_flats)))

class Generator:
    def __init__(self, piece_class):
        self.piece_name = piece_class.__name__; self.has_pawn = (self.piece_name == "Pawn")
        base_name = f"K_{self.piece_name}_K"
        self.filename = os.path.join(TB_DIR, f"{base_name}{TB_SUFFIX}")
        self.queen_tb_file = os.path.join(TB_DIR, f"K_Queen_K{TB_SUFFIX}")
        self.wk_size = 32 if self.has_pawn else 10
        self.total_positions = self.wk_size * 64 * 64 * 2
        self.table = None
        self.transition_workers = max(1, (os.cpu_count() or 2) - TB_THREADS_SUBTRACT)

    def generate(self):
        if os.path.exists(self.filename): return
        start_time = time.time()
        print(f"\n{'='*60}\n GENERATING: K+{self.piece_name} vs K (working int16; disk auto-selects int8/int16)\n{'='*60}")
        s1 = time.time(); print(f"[Stage 1] Enumerating candidates...", flush=True)
        raw_candidates = []
        for flat in range(self.total_positions):
            rest = flat // 2; bk_sq = rest % 64; rest //= 64; p1_sq = rest % 64; wk_idx = rest // 64
            wk_sq = PAWN_WK_SQUARES[wk_idx] if self.has_pawn else NON_PAWN_WK_SQUARES[wk_idx]
            if wk_sq == p1_sq or wk_sq == bk_sq or p1_sq == bk_sq: continue
            if self.has_pawn and (p1_sq // 8 == 0 or p1_sq // 8 == 7): continue
            raw_candidates.append(flat)
        total = len(raw_candidates)
        print(f"[Stage 1] Done: {total:,} candidates | {_fmt_elapsed(time.time()-s1)}", flush=True)
        
        s2 = time.time(); print(f"[Stage 2] Building flat disk cache ({total:,} states)...", flush=True)
        unsolved_flats = array('I')
        init_table = array('h'); init_out_degree = array('H')
        wtm_promo_idx = array('I'); wtm_promo_val = array('H')
        btm_promo_idx = array('I'); btm_promo_val = array('H')
        
        run_prefix, tmp_b2w, tmp_w2b = _make_temp_graph_paths(self.filename)
        f_b2w = open(tmp_b2w, "wb")
        f_w2b = open(tmp_w2b, "wb")
        
        chunks = [raw_candidates[i:i + 10_000] for i in range(0, total, 10_000)]
        done = 0
        with multiprocessing.Pool(processes=self.transition_workers, initializer=_init_transition_worker,
                                  initargs=(self.piece_name, self.queen_tb_file)) as pool:
            acc = _SameSideAccum(unsolved_flats, init_table, init_out_degree, wtm_promo_idx, wtm_promo_val, btm_promo_idx, btm_promo_val, f_b2w, f_w2b)
            for processed_count, packed in pool.imap(_worker_3_chunk, chunks):
                acc.add(packed)
                done += processed_count
                elapsed = time.time() - start_time; speed = done / max(0.001, time.time() - s2)
                pct = (done / total * 100) if total else 100.0
                print(f"  > {pct:.1f}% ({done:,}/{total:,}) | {speed:,.0f} st/s | Elapsed: {_fmt_elapsed(elapsed)}", end='\r', flush=True)
        
        f_b2w.close(); f_w2b.close()
        print(); s2e = time.time() - s2
        print(f"[Stage 2] Cache built: {len(unsolved_flats):,} valid states | {_fmt_elapsed(s2e)} ({total/max(0.001,s2e):,.0f} st/s avg)", flush=True)
        
        s3 = time.time(); print(f"[Stage 2b] Sorting states and flattening reverse graph via Disk CSR...", flush=True)
        unsolved_flats_np, sort_idx, old_to_new = _sort_unsolved_flats(unsolved_flats)
        init_table_np = np.frombuffer(init_table, dtype=TB_DTYPE)[sort_idx]
        init_out_degree_np = np.frombuffer(init_out_degree, dtype=np.uint16)[sort_idx]
        wtm_promo_idx_np = old_to_new[np.frombuffer(wtm_promo_idx, dtype=np.uint32)]
        wtm_promo_val_np = np.frombuffer(wtm_promo_val, dtype=np.uint16)
        btm_promo_idx_np = old_to_new[np.frombuffer(btm_promo_idx, dtype=np.uint32)]
        btm_promo_val_np = np.frombuffer(btm_promo_val, dtype=np.uint16)
        del unsolved_flats, init_table, init_out_degree, wtm_promo_idx, wtm_promo_val, btm_promo_idx, btm_promo_val, sort_idx
        b2w_head, b2w_edges, b2w_file, b2w_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_b2w, f"{run_prefix}_b2w", old_to_new)
        w2b_head, w2b_edges, w2b_file, w2b_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_w2b, f"{run_prefix}_w2b", old_to_new)
        print(f"[Stage 2b] Done | {_fmt_elapsed(time.time()-s3)}", flush=True)
        
        try:
            table_flat, max_dtm, decisive = _run_flat_bfs(
                unsolved_flats_np, init_table_np, init_out_degree_np,
                wtm_promo_idx_np, wtm_promo_val_np,
                btm_promo_idx_np, btm_promo_val_np,
                b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)

            storage_format = _write_dense_table(self.filename, self.total_positions, unsolved_flats_np, table_flat)
                
            elapsed = time.time() - start_time
            tb_key = os.path.basename(self.filename).replace(TB_SUFFIX, '')
            _safe_record_longest_mate(tb_key, max_dtm, decisive, len(unsolved_flats_np) - decisive, elapsed, storage_format)
            print(f"SUCCESS: {self.filename} | Total time: {_fmt_elapsed(elapsed)}", flush=True)

        finally:
            if hasattr(b2w_head, '_mmap'): b2w_head._mmap.close()
            if hasattr(w2b_head, '_mmap'): w2b_head._mmap.close()
            if hasattr(b2w_edges, '_mmap'): b2w_edges._mmap.close()
            if hasattr(w2b_edges, '_mmap'): w2b_edges._mmap.close()
            del b2w_head; del w2b_head; del b2w_edges; del w2b_edges
            try:
                os.remove(tmp_b2w); os.remove(tmp_w2b)
                os.remove(b2w_file); os.remove(w2b_file)
                os.remove(b2w_head_file); os.remove(w2b_head_file)
            except Exception as e:
                print(f"  [Warning] Temporary file cleanup failed: {e}")

# ==============================================================================
# 4-MAN GENERATOR
# ==============================================================================
_W4_HAS_PAWN = False; _W4_SAME_PIECE = False; _W4_P1_NAME = None; _W4_P2_NAME = None
_W4_3MAN_TABLES = {}; _W4_PROMO_TABLE = None
_W4_BOARD = None; _W4_WK_OBJ = None; _W4_P1_OBJ = None; _W4_P2_OBJ = None; _W4_BK_OBJ = None

def _init_transition_worker_4(p1_name, p2_name, promo_tb_file):
    _install_worker_interrupt_ignores()
    global _W4_P1_NAME, _W4_P2_NAME, _W4_HAS_PAWN, _W4_SAME_PIECE, _W4_3MAN_TABLES, _W4_PROMO_TABLE
    global _W4_BOARD, _W4_WK_OBJ, _W4_P1_OBJ, _W4_P2_OBJ, _W4_BK_OBJ
    _W4_P1_NAME, _W4_P2_NAME = p1_name, p2_name
    _W4_HAS_PAWN = (p1_name == "Pawn" or p2_name == "Pawn"); _W4_SAME_PIECE = (p1_name == p2_name)
    _W4_3MAN_TABLES, _W4_PROMO_TABLE = {}, None
    for name in PIECE_CLASS_BY_NAME:
        path = os.path.join(TB_DIR, f"K_{name}_K{TB_SUFFIX}")
        if os.path.exists(path): _W4_3MAN_TABLES[name] = _load_3man_table_file(path)
    if promo_tb_file and os.path.exists(promo_tb_file): _W4_PROMO_TABLE = _load_4man_table_file(promo_tb_file)
    _W4_BOARD = Board(setup=False)
    _W4_WK_OBJ, _W4_P1_OBJ, _W4_P2_OBJ, _W4_BK_OBJ = King('white'), PIECE_CLASS_BY_NAME[p1_name]('white'), PIECE_CLASS_BY_NAME[p2_name]('white'), King('black')
    _W4_BOARD.white_pieces[:] = [_W4_WK_OBJ, _W4_P1_OBJ, _W4_P2_OBJ]; _W4_BOARD.black_pieces[:] = [_W4_BK_OBJ]
    pcz = _W4_BOARD.piece_counts_z; pcz['white'][King.z_idx] = pcz['black'][King.z_idx] = 1
    pcz['white'][_W4_P1_OBJ.z_idx] += 1; pcz['white'][_W4_P2_OBJ.z_idx] += 1
    _sync_board_z_lists(_W4_BOARD)

def _worker_4_chunk(flats):
    return len(flats), _pack_same_side([r for f in flats if (r := _build_transition_worker_4(f)) is not None])

def _build_transition_worker_4(flat):
    rest = flat // 2; bk_sq = rest % 64; rest //= 64; p2_sq = rest % 64; rest //= 64; p1_sq = rest % 64; wk_idx = rest // 64
    wk_sq = PAWN_WK_SQUARES[wk_idx] if _W4_HAS_PAWN else NON_PAWN_WK_SQUARES[wk_idx]
    turn_is_white = (flat % 2 == 0); opp_turn_idx = 1 - (flat % 2)
    wk, p1, p2, bk = (wk_sq//8,wk_sq%8),(p1_sq//8,p1_sq%8),(p2_sq//8,p2_sq%8),(bk_sq//8,bk_sq%8)
    board = _W4_BOARD; g = board.grid
    for p in (_W4_WK_OBJ, _W4_P1_OBJ, _W4_P2_OBJ, _W4_BK_OBJ):
        if p.pos: g[p.pos[0]][p.pos[1]] = None
    _W4_WK_OBJ.pos, _W4_P1_OBJ.pos, _W4_P2_OBJ.pos, _W4_BK_OBJ.pos = wk, p1, p2, bk
    _W4_WK_OBJ._list_pos, _W4_P1_OBJ._list_pos, _W4_P2_OBJ._list_pos, _W4_BK_OBJ._list_pos = 0,1,2,0
    g[wk[0]][wk[1]],g[p1[0]][p1[1]],g[p2[0]][p2[1]],g[bk[0]][bk[1]] = _W4_WK_OBJ,_W4_P1_OBJ,_W4_P2_OBJ,_W4_BK_OBJ
    board.white_king_pos, board.black_king_pos = wk, bk
    board.white_pieces[:] = [_W4_WK_OBJ, _W4_P1_OBJ, _W4_P2_OBJ]; board.black_pieces[:] = [_W4_BK_OBJ]
    if is_in_check(board, 'black' if turn_is_white else 'white'): return None
    moves = get_all_pseudo_legal_moves(board, 'white' if turn_is_white else 'black')
    if turn_is_white:
        immediate_win, known_wins, child_flats = False, [], []
        for start, end in moves:
            record = board.make_move_track(start, end)
            if is_in_check(board, 'white'): board.unmake_move(record); continue
            wkp, bkp = board.white_king_pos, board.black_king_pos
            if not bkp or not has_legal_moves(board, 'black'):
                immediate_win = True; board.unmake_move(record); break
            w_pieces = [p for p in board.white_pieces if not isinstance(p, King)]
            if len(w_pieces) < 2:
                if len(w_pieces) == 1:
                    rem_name = type(w_pieces[0]).__name__
                    if rem_name in _W4_3MAN_TABLES:
                        q_idx = _canonical_flat_3(wkp[0]*8+wkp[1], w_pieces[0].pos[0]*8+w_pieces[0].pos[1], bkp[0]*8+bkp[1], 1, rem_name=="Pawn")
                        val = int(_W4_3MAN_TABLES[rem_name].flat[q_idx])
                        if val < 0: known_wins.append(abs(val) + 1)
                board.unmake_move(record); continue
            if _PIECE_CANONICAL_ORDER.get(type(w_pieces[0]),99) > _PIECE_CANONICAL_ORDER.get(type(w_pieces[1]),99):
                w_pieces[0], w_pieces[1] = w_pieces[1], w_pieces[0]
            n1, n2 = type(w_pieces[0]).__name__, type(w_pieces[1]).__name__
            if n1 != _W4_P1_NAME or n2 != _W4_P2_NAME:
                if _W4_PROMO_TABLE is not None:
                    sq1, sq2 = w_pieces[0].pos[0]*8+w_pieces[0].pos[1], w_pieces[1].pos[0]*8+w_pieces[1].pos[1]
                    q_idx = _canonical_flat_4(wkp[0]*8+wkp[1], sq1, sq2, bkp[0]*8+bkp[1], 1, "Pawn" in {n1,n2}, n1==n2)
                    val = int(_W4_PROMO_TABLE.flat[q_idx])
                    if val < 0: known_wins.append(abs(val) + 1)
                board.unmake_move(record); continue
            cflat = _canonical_flat_4(wkp[0]*8+wkp[1], w_pieces[0].pos[0]*8+w_pieces[0].pos[1], w_pieces[1].pos[0]*8+w_pieces[1].pos[1], bkp[0]*8+bkp[1], opp_turn_idx, _W4_HAS_PAWN, _W4_SAME_PIECE)
            child_flats.append(cflat); board.unmake_move(record)
        return (flat, ('w', immediate_win, tuple(known_wins), tuple(child_flats)))
    else:
        legal_moves, escape, known_3man, child_flats = 0, False, [], []
        for start, end in moves:
            record = board.make_move_track(start, end)
            if is_in_check(board, 'black'): board.unmake_move(record); continue
            legal_moves += 1
            if not board.white_king_pos or len(board.white_pieces) < 2 or not has_legal_moves(board, 'white'):
                escape = True; board.unmake_move(record); continue
            w_pieces = [p for p in board.white_pieces if not isinstance(p, King)]
            if len(w_pieces) < 2:
                if len(w_pieces) == 1:
                    rem_name = type(w_pieces[0]).__name__
                    if rem_name in _W4_3MAN_TABLES:
                        wkp, bkp = board.white_king_pos, board.black_king_pos
                        q_idx = _canonical_flat_3(wkp[0]*8+wkp[1], w_pieces[0].pos[0]*8+w_pieces[0].pos[1], bkp[0]*8+bkp[1], 0, rem_name=="Pawn")
                        val = int(_W4_3MAN_TABLES[rem_name].flat[q_idx])
                        if val <= 0: escape = True
                        else: known_3man.append(val)
                else: escape = True
                board.unmake_move(record); continue
            if _PIECE_CANONICAL_ORDER.get(type(w_pieces[0]),99) > _PIECE_CANONICAL_ORDER.get(type(w_pieces[1]),99):
                w_pieces[0], w_pieces[1] = w_pieces[1], w_pieces[0]
            wkp, bkp = board.white_king_pos, board.black_king_pos
            cflat = _canonical_flat_4(wkp[0]*8+wkp[1], w_pieces[0].pos[0]*8+w_pieces[0].pos[1], w_pieces[1].pos[0]*8+w_pieces[1].pos[1], bkp[0]*8+bkp[1], opp_turn_idx, _W4_HAS_PAWN, _W4_SAME_PIECE)
            child_flats.append(cflat); board.unmake_move(record)
        return (flat, ('b', legal_moves, escape, tuple(known_3man), tuple(child_flats)))

def _gen_valid_4man_indices_numpy(total_positions, p1_name, p2_name, same_piece, has_pawn, chunk_size=8_000_000):
    for start in range(0, total_positions, chunk_size):
        end_c = min(start + chunk_size, total_positions)
        flat = np.arange(start, end_c, dtype=np.int64); rest = flat // 2
        bk_arr = rest % 64; rest //= 64; p2_arr = rest % 64; rest //= 64
        p1_arr = rest % 64; wk_idx_arr = rest // 64
        wk_arr = np.array(PAWN_WK_SQUARES if has_pawn else NON_PAWN_WK_SQUARES)[wk_idx_arr]
        mask = ((wk_arr != p1_arr) & (wk_arr != p2_arr) & (wk_arr != bk_arr) &
                (p1_arr != p2_arr) & (p1_arr != bk_arr) & (p2_arr != bk_arr))
        if p1_name == "Pawn": mask &= (p1_arr >= 8) & (p1_arr < 56)
        if p2_name == "Pawn": mask &= (p2_arr >= 8) & (p2_arr < 56)
        if same_piece: mask &= (p1_arr <= p2_arr)
        if p1_name == "Bishop" and p2_name == "Bishop":
            mask &= ((p1_arr // 8 + p1_arr % 8) % 2) != ((p2_arr // 8 + p2_arr % 8) % 2)
        if not mask.any(): continue
        yield flat[mask].tolist()

class Generator4:
    def __init__(self, p1_class, p2_class):
        names = sorted([p1_class.__name__, p2_class.__name__])
        self.p1_name, self.p2_name = names[0], names[1]
        self.same_piece = (self.p1_name == self.p2_name)
        self.has_pawn   = (self.p1_name == "Pawn" or self.p2_name == "Pawn")
        base_name = f"K_{self.p1_name}_{self.p2_name}_K"
        self.filename = os.path.join(TB_DIR, f"{base_name}{TB_SUFFIX}")
        self.wk_size = 32 if self.has_pawn else 10
        self.total_positions = self.wk_size * 64 * 64 * 64 * 2
        self.table = None
        self.promo_tb_file = None
        if self.has_pawn:
            other = self.p2_name if self.p1_name == "Pawn" else self.p1_name
            p_names = sorted(["Pawn", "Queen"]) if self.same_piece else sorted(["Queen", other])
            self.promo_tb_file = os.path.join(TB_DIR, f"K_{p_names[0]}_{p_names[1]}_K{TB_SUFFIX}")
        self.transition_workers = max(1, (os.cpu_count() or 2) - TB_THREADS_SUBTRACT)

    def generate(self):
        if os.path.exists(self.filename): return
        start_time = time.time()
        print(f"\n{'='*60}\n GENERATING: K+{self.p1_name}+{self.p2_name} vs K (working int16; disk auto-selects int8/int16)\n{'='*60}", flush=True)
        s1 = time.time(); print(f"[Stage 1] Enumerating candidates...", flush=True)
        all_flats = array('I')
        for chunk in _gen_valid_4man_indices_numpy(self.total_positions, self.p1_name, self.p2_name, self.same_piece, self.has_pawn):
            all_flats.extend(chunk)
        total = len(all_flats)
        print(f"[Stage 1] Done: {total:,} candidates | {_fmt_elapsed(time.time()-s1)}", flush=True)
        
        s2 = time.time(); print(f"[Stage 2] Building flat disk cache ({total:,} states)...", flush=True)
        unsolved_flats = array('I')
        init_table = array('h'); init_out_degree = array('H')
        wtm_promo_idx = array('I'); wtm_promo_val = array('H')
        btm_promo_idx = array('I'); btm_promo_val = array('H')
        
        run_prefix, tmp_b2w, tmp_w2b = _make_temp_graph_paths(self.filename)
        f_b2w = open(tmp_b2w, "wb")
        f_w2b = open(tmp_w2b, "wb")
        
        chunk_size = 20_000  # Hardcapped to prevent unpickling MemoryErrors
        
        def _get_chunks():
            for i in range(0, total, chunk_size):
                yield all_flats[i:i + chunk_size]
                
        done = 0
        with multiprocessing.Pool(processes=self.transition_workers, initializer=_init_transition_worker_4,
                                  initargs=(self.p1_name, self.p2_name, self.promo_tb_file)) as pool:
            acc = _SameSideAccum(unsolved_flats, init_table, init_out_degree, wtm_promo_idx, wtm_promo_val, btm_promo_idx, btm_promo_val, f_b2w, f_w2b)
            for processed_count, packed in pool.imap(_worker_4_chunk, _get_chunks()):
                acc.add(packed)
                done += processed_count
                elapsed = time.time() - start_time; speed = done / max(0.001, time.time() - s2)
                pct = (done / total * 100) if total else 100.0
                print(f"  > {pct:.1f}% ({done:,}/{total:,}) | {speed:,.0f} st/s | Elapsed: {_fmt_elapsed(elapsed)}", end='\r', flush=True)
        
        f_b2w.close(); f_w2b.close()
        print(); s2e = time.time() - s2
        print(f"[Stage 2] Cache built: {len(unsolved_flats):,} valid states | {_fmt_elapsed(s2e)} ({total/max(0.001,s2e):,.0f} st/s avg)", flush=True)
        
        s3 = time.time(); print(f"[Stage 2b] Sorting states and flattening reverse graph via Disk CSR...", flush=True)
        unsolved_flats_np, sort_idx, old_to_new = _sort_unsolved_flats(unsolved_flats)
        init_table_np = np.frombuffer(init_table, dtype=TB_DTYPE)[sort_idx]
        init_out_degree_np = np.frombuffer(init_out_degree, dtype=np.uint16)[sort_idx]
        wtm_promo_idx_np = old_to_new[np.frombuffer(wtm_promo_idx, dtype=np.uint32)]
        wtm_promo_val_np = np.frombuffer(wtm_promo_val, dtype=np.uint16)
        btm_promo_idx_np = old_to_new[np.frombuffer(btm_promo_idx, dtype=np.uint32)]
        btm_promo_val_np = np.frombuffer(btm_promo_val, dtype=np.uint16)
        del unsolved_flats, init_table, init_out_degree, wtm_promo_idx, wtm_promo_val, btm_promo_idx, btm_promo_val, sort_idx
        b2w_head, b2w_edges, b2w_file, b2w_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_b2w, f"{run_prefix}_b2w", old_to_new)
        w2b_head, w2b_edges, w2b_file, w2b_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_w2b, f"{run_prefix}_w2b", old_to_new)
        print(f"[Stage 2b] Done | {_fmt_elapsed(time.time()-s3)}", flush=True)
        
        try:
            table_flat, max_dtm, decisive = _run_flat_bfs(
                unsolved_flats_np, init_table_np, init_out_degree_np,
                wtm_promo_idx_np, wtm_promo_val_np,
                btm_promo_idx_np, btm_promo_val_np,
                b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)

            storage_format = _write_dense_table(self.filename, self.total_positions, unsolved_flats_np, table_flat)
                
            elapsed = time.time() - start_time
            tb_key = os.path.basename(self.filename).replace(TB_SUFFIX, '')
            _safe_record_longest_mate(tb_key, max_dtm, decisive, len(unsolved_flats_np) - decisive, elapsed, storage_format)
            print(f"SUCCESS: {self.filename} | Total time: {_fmt_elapsed(elapsed)}", flush=True)

        finally:
            if hasattr(b2w_head, '_mmap'): b2w_head._mmap.close()
            if hasattr(w2b_head, '_mmap'): w2b_head._mmap.close()
            if hasattr(b2w_edges, '_mmap'): b2w_edges._mmap.close()
            if hasattr(w2b_edges, '_mmap'): w2b_edges._mmap.close()
            del b2w_head; del w2b_head; del b2w_edges; del w2b_edges
            try:
                os.remove(tmp_b2w); os.remove(tmp_w2b)
                os.remove(b2w_file); os.remove(w2b_file)
                os.remove(b2w_head_file); os.remove(w2b_head_file)
            except Exception as e:
                print(f"  [Warning] Temporary file cleanup failed: {e}")

# ==============================================================================
# 4-MAN CROSS GENERATOR
# ==============================================================================
_W4V_HAS_PAWN = False; _W4V_W_NAME = None; _W4V_B_NAME = None
_W4V_3MAN_TABLES = {}; _W4V_PROMO_TABLES = {}
_W4V_BOARD = None; _W4V_WK_OBJ = None; _W4V_WP_OBJ = None; _W4V_BK_OBJ = None; _W4V_BP_OBJ = None

def _init_transition_worker_4vs(w_name, b_name):
    _install_worker_interrupt_ignores()
    global _W4V_W_NAME, _W4V_B_NAME, _W4V_HAS_PAWN, _W4V_3MAN_TABLES, _W4V_PROMO_TABLES
    global _W4V_BOARD, _W4V_WK_OBJ, _W4V_WP_OBJ, _W4V_BK_OBJ, _W4V_BP_OBJ
    names = sorted([w_name, b_name]); _W4V_W_NAME, _W4V_B_NAME = names[0], names[1]
    _W4V_HAS_PAWN = ("Pawn" in {w_name, b_name}); _W4V_3MAN_TABLES.clear(); _W4V_PROMO_TABLES.clear()
    names_needed = {w_name, b_name}
    if _W4V_HAS_PAWN: names_needed.add("Queen")
    for name in names_needed:
        path = os.path.join(TB_DIR, f"K_{name}_K{TB_SUFFIX}")
        if os.path.exists(path): _W4V_3MAN_TABLES[name] = _load_3man_table_file(path)
    promo_targets = set()
    if w_name == "Pawn": promo_targets.add(("Queen", b_name))
    if b_name == "Pawn": promo_targets.add((w_name, "Queen"))
    for key in promo_targets:
        sk = tuple(sorted(key)); path = os.path.join(TB_DIR, f"K_{sk[0]}_vs_{sk[1]}_K{TB_SUFFIX}")
        if os.path.exists(path) and os.path.exists(path + TB_WDL_MARKER_SUFFIX):
            _W4V_PROMO_TABLES[sk] = _load_4man_table_file(path)
    _W4V_BOARD = Board(setup=False)
    _W4V_WK_OBJ, _W4V_WP_OBJ = King('white'), PIECE_CLASS_BY_NAME[_W4V_W_NAME]('white')
    _W4V_BK_OBJ, _W4V_BP_OBJ = King('black'), PIECE_CLASS_BY_NAME[_W4V_B_NAME]('black')
    _W4V_BOARD.white_pieces[:] = [_W4V_WK_OBJ, _W4V_WP_OBJ]; _W4V_BOARD.black_pieces[:] = [_W4V_BK_OBJ, _W4V_BP_OBJ]
    pcz = _W4V_BOARD.piece_counts_z; pcz['white'][King.z_idx] = pcz['black'][King.z_idx] = 1
    pcz['white'][_W4V_WP_OBJ.z_idx] += 1; pcz['black'][_W4V_BP_OBJ.z_idx] += 1
    _sync_board_z_lists(_W4V_BOARD)

def _w4v_stm_value_3man(piece_name, wk, p, bk, turn_idx, is_white_piece):
    tb = _W4V_3MAN_TABLES.get(piece_name)
    if tb is None: return 0
    if is_white_piece:
        q_idx = _canonical_flat_3(wk[0]*8+wk[1], p[0]*8+p[1], bk[0]*8+bk[1], turn_idx, piece_name=="Pawn")
        return int(tb.flat[q_idx])

    t2 = 1 - turn_idx
    atk_k, atk_p, def_k = _flip(bk), _flip(p), _flip(wk)
    q_idx = _canonical_flat_3(atk_k[0]*8+atk_k[1], atk_p[0]*8+atk_p[1], def_k[0]*8+def_k[1], t2, piece_name=="Pawn")
    return int(tb.flat[q_idx])

def _w4v_stm_value_promo_vs(w_name, b_name, wk, wp, bk, bp, turn_idx):
    key = tuple(sorted((w_name, b_name))); tb = _W4V_PROMO_TABLES.get(key)
    if tb is None: return 0
    hp = ("Pawn" in {w_name, b_name})
    if w_name > b_name:
        t2 = 1 - turn_idx
        bk_f, bp_f, wk_f, wp_f = _flip(bk), _flip(bp), _flip(wk), _flip(wp)
        q_idx = _canonical_flat_4vs(bk_f[0]*8+bk_f[1], bp_f[0]*8+bp_f[1], wk_f[0]*8+wk_f[1], wp_f[0]*8+wp_f[1], t2, hp)
    else:
        q_idx = _canonical_flat_4vs(wk[0]*8+wk[1], wp[0]*8+wp[1], bk[0]*8+bk[1], bp[0]*8+bp[1], turn_idx, hp)
    return int(tb.flat[q_idx])

def _w4v_ext_stm_value_4vs(child, turn_idx):
    w_nk = [p for p in child.white_pieces if not isinstance(p, King)]
    b_nk = [p for p in child.black_pieces if not isinstance(p, King)]
    wkp, bkp = child.white_king_pos, child.black_king_pos
    if len(w_nk) == 1 and len(b_nk) == 1:
        wn, bn = type(w_nk[0]).__name__, type(b_nk[0]).__name__
        if wn == _W4V_W_NAME and bn == _W4V_B_NAME:
            return _IN_TABLE_SENTINEL
        return _w4v_stm_value_promo_vs(wn, bn, wkp, w_nk[0].pos, bkp, b_nk[0].pos, turn_idx)
    if len(w_nk) == 1 and len(b_nk) == 0:
        return _w4v_stm_value_3man(type(w_nk[0]).__name__, wkp, w_nk[0].pos, bkp, turn_idx, True)
    if len(w_nk) == 0 and len(b_nk) == 1:
        return _w4v_stm_value_3man(type(b_nk[0]).__name__, wkp, b_nk[0].pos, bkp, turn_idx, False)
    if len(w_nk) == 0 and len(b_nk) == 0:
        return 0
    return 0

def _worker_4vs_chunk(flats):
    return len(flats), _pack_full_wdl([r for f in flats if (r := _build_transition_worker_4vs(f)) is not None])

def _build_transition_worker_4vs(flat):
    rest = flat // 2; bp_sq = rest % 64; rest //= 64; bk_sq = rest % 64; rest //= 64
    wp_sq = rest % 64; wk_idx = rest // 64
    wk_sq = PAWN_WK_SQUARES[wk_idx] if _W4V_HAS_PAWN else NON_PAWN_WK_SQUARES[wk_idx]
    turn_is_white = (flat % 2 == 0); opp_turn_idx = 1 - (flat % 2)
    wk = (wk_sq//8,wk_sq%8); wp = (wp_sq//8,wp_sq%8); bk = (bk_sq//8,bk_sq%8); bp = (bp_sq//8,bp_sq%8)
    board = _W4V_BOARD; g = board.grid
    for p in (_W4V_WK_OBJ,_W4V_WP_OBJ,_W4V_BK_OBJ,_W4V_BP_OBJ):
        if p.pos: g[p.pos[0]][p.pos[1]] = None
    _W4V_WK_OBJ.pos,_W4V_WP_OBJ.pos = wk,wp; _W4V_BK_OBJ.pos,_W4V_BP_OBJ.pos = bk,bp
    _W4V_WK_OBJ._list_pos,_W4V_WP_OBJ._list_pos = 0,1; _W4V_BK_OBJ._list_pos,_W4V_BP_OBJ._list_pos = 0,1
    g[wk[0]][wk[1]],g[wp[0]][wp[1]] = _W4V_WK_OBJ,_W4V_WP_OBJ; g[bk[0]][bk[1]],g[bp[0]][bp[1]] = _W4V_BK_OBJ,_W4V_BP_OBJ
    board.white_king_pos,board.black_king_pos = wk,bk
    board.white_pieces[:] = [_W4V_WK_OBJ,_W4V_WP_OBJ]; board.black_pieces[:] = [_W4V_BK_OBJ,_W4V_BP_OBJ]
    if is_in_check(board, 'black' if turn_is_white else 'white'): return None
    turn = 'white' if turn_is_white else 'black'
    opponent = 'black' if turn_is_white else 'white'
    moves = get_all_pseudo_legal_moves(board, turn)

    legal_moves, immediate_win, known_values, child_flats = 0, False, [], []
    for start, end in moves:
        record = board.make_move_track(start, end)
        own_king_pos = board.white_king_pos if turn_is_white else board.black_king_pos
        if not own_king_pos or is_in_check(board, turn):
            board.unmake_move(record); continue
        legal_moves += 1

        opp_king_pos = board.black_king_pos if turn_is_white else board.white_king_pos
        if not opp_king_pos or not has_legal_moves(board, opponent):
            immediate_win = True; board.unmake_move(record); break

        ext = _w4v_ext_stm_value_4vs(board, opp_turn_idx)
        if ext == _IN_TABLE_SENTINEL:
            w_p = next((p for p in board.white_pieces if not isinstance(p, King)), None)
            b_p = next((p for p in board.black_pieces if not isinstance(p, King)), None)
            if w_p and b_p:
                child_flats.append(_canonical_flat_4vs(
                    board.white_king_pos[0]*8+board.white_king_pos[1],
                    w_p.pos[0]*8+w_p.pos[1],
                    board.black_king_pos[0]*8+board.black_king_pos[1],
                    b_p.pos[0]*8+b_p.pos[1],
                    opp_turn_idx, _W4V_HAS_PAWN))
            else:
                known_values.append(0)
        else:
            known_values.append(int(ext))
        board.unmake_move(record)

    if legal_moves == 0:
        return (flat, ('g', -1, (), ()))
    if immediate_win:
        return (flat, ('g', 1, (), ()))
    return (flat, ('g', 0, tuple(known_values), tuple(child_flats)))

def _gen_valid_4man_vs_indices_numpy(total_positions, w_name, b_name, has_pawn, chunk_size=8_000_000):
    for start in range(0, total_positions, chunk_size):
        end_c = min(start + chunk_size, total_positions)
        flat = np.arange(start, end_c, dtype=np.int64); rest = flat // 2
        bp_arr = rest % 64; rest //= 64; bk_arr = rest % 64; rest //= 64
        wp_arr = rest % 64; wk_idx_arr = rest // 64
        wk_arr = np.array(PAWN_WK_SQUARES if has_pawn else NON_PAWN_WK_SQUARES)[wk_idx_arr]
        mask = ((wk_arr != wp_arr) & (wk_arr != bk_arr) & (wk_arr != bp_arr) &
                (wp_arr != bk_arr) & (wp_arr != bp_arr) & (bk_arr != bp_arr))
        if w_name == "Pawn": mask &= (wp_arr >= 8) & (wp_arr < 56)
        if b_name == "Pawn": mask &= (bp_arr >= 8) & (bp_arr < 56)
        if not mask.any(): continue
        yield flat[mask].tolist()

class Generator4Vs:
    def __init__(self, w_piece_class, b_piece_class):
        names = sorted([w_piece_class.__name__, b_piece_class.__name__])
        self.w_name, self.b_name = names[0], names[1]
        self.has_pawn = ("Pawn" in {self.w_name, self.b_name})
        base_name = f"K_{self.w_name}_vs_{self.b_name}_K"
        self.filename = os.path.join(TB_DIR, f"{base_name}{TB_SUFFIX}")
        self.wk_size   = 32 if self.has_pawn else 10
        self.total_positions = self.wk_size * 64 * 64 * 64 * 2
        self.table     = None
        self.transition_workers = max(1, (os.cpu_count() or 2) - TB_THREADS_SUBTRACT)

    def generate(self):
        if os.path.exists(self.filename) and os.path.exists(self.filename + TB_WDL_MARKER_SUFFIX): return
        start_time = time.time()
        print(f"\n{'='*60}\n GENERATING: K+{self.w_name} vs K+{self.b_name} (working int16; disk auto-selects int8/int16)\n{'='*60}", flush=True)
        s1 = time.time(); print(f"[Stage 1] Enumerating candidates...", flush=True)
        all_flats = array('I')
        for chunk in _gen_valid_4man_vs_indices_numpy(self.total_positions, self.w_name, self.b_name, self.has_pawn):
            all_flats.extend(chunk)
        total = len(all_flats)
        print(f"[Stage 1] Done: {total:,} candidates | {_fmt_elapsed(time.time()-s1)}", flush=True)
        
        s2 = time.time(); print(f"[Stage 2] Building flat disk cache ({total:,} states)...", flush=True)
        unsolved_flats = array('I')
        init_table = array('h'); init_out_degree = array('H')
        init_max_child_dtm = array('H')
        
        run_prefix, tmp_b2w, tmp_w2b = _make_temp_graph_paths(self.filename)
        f_b2w = open(tmp_b2w, "wb")
        f_w2b = open(tmp_w2b, "wb")
        
        chunk_size = 20_000  # Hardcapped to prevent unpickling MemoryErrors
        
        def _get_chunks():
            for i in range(0, total, chunk_size):
                yield all_flats[i:i + chunk_size]
                
        done = 0
        with multiprocessing.Pool(processes=self.transition_workers, initializer=_init_transition_worker_4vs,
                                  initargs=(self.w_name, self.b_name)) as pool:
            acc = _FullWdlAccum(unsolved_flats, init_table, init_out_degree, init_max_child_dtm, f_b2w, f_w2b)
            for processed_count, packed in pool.imap(_worker_4vs_chunk, _get_chunks()):
                acc.add(packed)
                done += processed_count
                elapsed = time.time() - start_time; speed = done / max(0.001, time.time() - s2)
                pct = (done / total * 100) if total else 100.0
                print(f"  > {pct:.1f}% ({done:,}/{total:,}) | {speed:,.0f} st/s | Elapsed: {_fmt_elapsed(elapsed)}", end='\r', flush=True)
        
        f_b2w.close(); f_w2b.close()
        print(); s2e = time.time() - s2
        print(f"[Stage 2] Cache built: {len(unsolved_flats):,} valid states | {_fmt_elapsed(s2e)} ({total/max(0.001,s2e):,.0f} st/s avg)", flush=True)
        
        s3 = time.time(); print(f"[Stage 2b] Sorting states and flattening reverse graph via Disk CSR...", flush=True)
        unsolved_flats_np, sort_idx, old_to_new = _sort_unsolved_flats(unsolved_flats)
        init_table_np = np.frombuffer(init_table, dtype=TB_DTYPE)[sort_idx]
        init_out_degree_np = np.frombuffer(init_out_degree, dtype=np.uint16)[sort_idx]
        init_max_child_dtm_np = np.frombuffer(init_max_child_dtm, dtype=np.uint16)[sort_idx]
        del unsolved_flats, init_table, init_out_degree, init_max_child_dtm, sort_idx
        b2w_head, b2w_edges, b2w_file, b2w_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_b2w, f"{run_prefix}_b2w", old_to_new)
        w2b_head, w2b_edges, w2b_file, w2b_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_w2b, f"{run_prefix}_w2b", old_to_new)
        print(f"[Stage 2b] Done | {_fmt_elapsed(time.time()-s3)}", flush=True)
        
        try:
            table_flat, max_dtm, decisive = _run_flat_bfs_full_wdl(
                unsolved_flats_np,
                init_table_np,
                init_out_degree_np,
                init_max_child_dtm_np,
                b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)

            storage_format = _write_dense_table(self.filename, self.total_positions, unsolved_flats_np, table_flat)
            _write_wdl_marker(self.filename)
                
            elapsed = time.time() - start_time
            tb_key = os.path.basename(self.filename).replace(TB_SUFFIX, '')
            _safe_record_longest_mate(tb_key, max_dtm, decisive, len(unsolved_flats_np) - decisive, elapsed, storage_format)
            print(f"SUCCESS: {self.filename} | Total time: {_fmt_elapsed(elapsed)}", flush=True)

        finally:
            if hasattr(b2w_head, '_mmap'): b2w_head._mmap.close()
            if hasattr(w2b_head, '_mmap'): w2b_head._mmap.close()
            if hasattr(b2w_edges, '_mmap'): b2w_edges._mmap.close()
            if hasattr(w2b_edges, '_mmap'): w2b_edges._mmap.close()
            del b2w_head; del w2b_head; del b2w_edges; del w2b_edges
            try:
                os.remove(tmp_b2w); os.remove(tmp_w2b)
                os.remove(b2w_file); os.remove(w2b_file)
                os.remove(b2w_head_file); os.remove(w2b_head_file)
            except Exception as e:
                print(f"  [Warning] Temporary file cleanup failed: {e}")

# ==============================================================================
# 5-MAN SAME-SIDE GENERATOR
# ==============================================================================
_W5_HAS_PAWN = False; _W5_P1_NAME = None; _W5_P2_NAME = None; _W5_P3_NAME = None
_W5_3MAN_TABLES = {}; _W5_4MAN_TABLES = {}; _W5_PROMO_TABLES = {}
_W5_BOARD = None; _W5_WK_OBJ = None; _W5_P1_OBJ = None; _W5_P2_OBJ = None; _W5_P3_OBJ = None; _W5_BK_OBJ = None

def _init_transition_worker_5(p1_name, p2_name, p3_name):
    try:
        _install_worker_interrupt_ignores()
        global _W5_HAS_PAWN, _W5_P1_NAME, _W5_P2_NAME, _W5_P3_NAME
        global _W5_3MAN_TABLES, _W5_4MAN_TABLES, _W5_PROMO_TABLES
        global _W5_BOARD, _W5_WK_OBJ, _W5_P1_OBJ, _W5_P2_OBJ, _W5_P3_OBJ, _W5_BK_OBJ
        _W5_P1_NAME, _W5_P2_NAME, _W5_P3_NAME = p1_name, p2_name, p3_name
        _W5_HAS_PAWN = ("Pawn" in {p1_name, p2_name, p3_name})
        _W5_3MAN_TABLES.clear(); _W5_4MAN_TABLES.clear(); _W5_PROMO_TABLES.clear()
        for name in PIECE_CLASS_BY_NAME:
            path = os.path.join(TB_DIR, f"K_{name}_K{TB_SUFFIX}")
            if os.path.exists(path): _W5_3MAN_TABLES[name] = _load_3man_table_file(path)
        needed_4man = {
            tuple(sorted([p1_name, p2_name])),
            tuple(sorted([p1_name, p3_name])),
            tuple(sorted([p2_name, p3_name]))
        }
        if _W5_HAS_PAWN:
            needed_4man.add(tuple(sorted(["Queen", p1_name])))
            needed_4man.add(tuple(sorted(["Queen", p2_name])))
            needed_4man.add(tuple(sorted(["Queen", p3_name])))
        for key in needed_4man:
            path = os.path.join(TB_DIR, f"K_{key[0]}_{key[1]}_K{TB_SUFFIX}")
            if os.path.exists(path): _W5_4MAN_TABLES[f"{key[0]}_{key[1]}"] = _load_4man_table_file(path)
        if _W5_HAS_PAWN:
            names = [p1_name, p2_name, p3_name]
            if "Pawn" in names:
                idx = names.index("Pawn"); promo_names = names.copy(); promo_names[idx] = "Queen"
                promo_names.sort(key=lambda n: (_PIECE_CANONICAL_ORDER.get(PIECE_CLASS_BY_NAME[n], 99), n))
                tb_name = f"K_{promo_names[0]}_{promo_names[1]}_{promo_names[2]}_K{TB_SUFFIX}"
                path = os.path.join(TB_DIR, tb_name)
                if os.path.exists(path): _W5_PROMO_TABLES[tuple(promo_names)] = _load_5man_table_file(path)
        _W5_BOARD = Board(setup=False)
        _W5_WK_OBJ = King('white'); _W5_P1_OBJ = PIECE_CLASS_BY_NAME[p1_name]('white')
        _W5_P2_OBJ = PIECE_CLASS_BY_NAME[p2_name]('white'); _W5_P3_OBJ = PIECE_CLASS_BY_NAME[p3_name]('white')
        _W5_BK_OBJ = King('black')
        _W5_BOARD.white_pieces[:] = [_W5_WK_OBJ, _W5_P1_OBJ, _W5_P2_OBJ, _W5_P3_OBJ]; _W5_BOARD.black_pieces[:] = [_W5_BK_OBJ]
        pcz = _W5_BOARD.piece_counts_z; pcz['white'][King.z_idx] = pcz['black'][King.z_idx] = 1
        pcz['white'][_W5_P1_OBJ.z_idx] += 1; pcz['white'][_W5_P2_OBJ.z_idx] += 1; pcz['white'][_W5_P3_OBJ.z_idx] += 1
        _sync_board_z_lists(_W5_BOARD)
    except Exception as e:
        import traceback
        print(f"\n[Worker Init Error] 5-man worker failed to start: {e}", flush=True)
        traceback.print_exc()
        raise e

def _w5_ext_dtm(board, turn_idx):
    w_nk = [p for p in board.white_pieces if not isinstance(p, King)]
    wkp, bkp = board.white_king_pos, board.black_king_pos; nw = len(w_nk)
    if nw == 2:
        names = sorted([type(p).__name__ for p in w_nk]); key = f"{names[0]}_{names[1]}"
        tb = _W5_4MAN_TABLES.get(key)
        if tb is None: return None
        ws = sorted(w_nk, key=lambda p: (_PIECE_CANONICAL_ORDER.get(type(p),99), p.pos[0]*8+p.pos[1]))
        n1,n2 = type(ws[0]).__name__, type(ws[1]).__name__; hp = ("Pawn" in {n1, n2})
        q_idx = _canonical_flat_4(wkp[0]*8+wkp[1], ws[0].pos[0]*8+ws[0].pos[1], ws[1].pos[0]*8+ws[1].pos[1], bkp[0]*8+bkp[1], turn_idx, hp, n1==n2)
        val = int(tb.flat[q_idx]); return None if val == 0 else (abs(val) if ((turn_idx==0 and val>0) or (turn_idx==1 and val<0)) else None)
    if nw == 1:
        wn = type(w_nk[0]).__name__; tb = _W5_3MAN_TABLES.get(wn)
        if tb is None: return None
        q_idx = _canonical_flat_3(wkp[0]*8+wkp[1], w_nk[0].pos[0]*8+w_nk[0].pos[1], bkp[0]*8+bkp[1], turn_idx, wn=="Pawn")
        val = int(tb.flat[q_idx]); return None if val == 0 else (abs(val) if ((turn_idx==0 and val>0) or (turn_idx==1 and val<0)) else None)
    if nw == 0:
        if not bkp: return 1
        if turn_idx==1 and not has_legal_moves(board, 'black'): return 1
        return None
    return None

def _worker_5_chunk(flats):
    return len(flats), _pack_same_side([r for f in flats if (r := _build_transition_worker_5(f)) is not None])

def _build_transition_worker_5(flat):
    rest = flat // 2; bk_sq = rest % 64; rest //= 64; p3_sq = rest % 64; rest //= 64
    p2_sq = rest % 64; rest //= 64; p1_sq = rest % 64; wk_idx = rest // 64
    wk_sq = PAWN_WK_SQUARES[wk_idx] if _W5_HAS_PAWN else NON_PAWN_WK_SQUARES[wk_idx]
    turn_is_white = (flat % 2 == 0); opp_turn_idx = 1 - (flat % 2)
    wk=(wk_sq//8,wk_sq%8); p1=(p1_sq//8,p1_sq%8); p2=(p2_sq//8,p2_sq%8); p3=(p3_sq//8,p3_sq%8); bk=(bk_sq//8,bk_sq%8)
    board = _W5_BOARD; g = board.grid
    for p in (_W5_WK_OBJ,_W5_P1_OBJ,_W5_P2_OBJ,_W5_P3_OBJ,_W5_BK_OBJ):
        if p.pos: g[p.pos[0]][p.pos[1]] = None
    _W5_WK_OBJ.pos,_W5_P1_OBJ.pos,_W5_P2_OBJ.pos = wk,p1,p2; _W5_P3_OBJ.pos,_W5_BK_OBJ.pos = p3,bk
    _W5_WK_OBJ._list_pos,_W5_P1_OBJ._list_pos,_W5_P2_OBJ._list_pos = 0,1,2; _W5_P3_OBJ._list_pos,_W5_BK_OBJ._list_pos = 3,0
    g[wk[0]][wk[1]],g[p1[0]][p1[1]],g[p2[0]][p2[1]] = _W5_WK_OBJ,_W5_P1_OBJ,_W5_P2_OBJ
    g[p3[0]][p3[1]],g[bk[0]][bk[1]] = _W5_P3_OBJ,_W5_BK_OBJ
    board.white_king_pos,board.black_king_pos = wk,bk
    board.white_pieces[:] = [_W5_WK_OBJ,_W5_P1_OBJ,_W5_P2_OBJ,_W5_P3_OBJ]; board.black_pieces[:] = [_W5_BK_OBJ]
    if is_in_check(board, 'black' if turn_is_white else 'white'): return None
    moves = get_all_pseudo_legal_moves(board, 'white' if turn_is_white else 'black')
    if turn_is_white:
        immediate_win, known_wins, child_flats = False, [], []
        for start, end in moves:
            record = board.make_move_track(start, end)
            if not board.white_king_pos or is_in_check(board, 'white'): board.unmake_move(record); continue
            bkp = board.black_king_pos
            if not bkp or not has_legal_moves(board, 'black'):
                immediate_win = True; board.unmake_move(record); break
            wkp = board.white_king_pos
            w_nk = [p for p in board.white_pieces if not isinstance(p, King)]
            if len(w_nk) == 3:
                ws = sorted(w_nk, key=lambda p: (_PIECE_CANONICAL_ORDER.get(type(p),99), p.pos[0]*8+p.pos[1]))
                cn1,cn2,cn3 = type(ws[0]).__name__,type(ws[1]).__name__,type(ws[2]).__name__
                if cn1==_W5_P1_NAME and cn2==_W5_P2_NAME and cn3==_W5_P3_NAME:
                    child_flats.append(_canonical_flat_5(wkp[0]*8+wkp[1], ws[0].pos[0]*8+ws[0].pos[1], ws[1].pos[0]*8+ws[1].pos[1], ws[2].pos[0]*8+ws[2].pos[1], bkp[0]*8+bkp[1], opp_turn_idx, _W5_HAS_PAWN, cn1, cn2, cn3))
                else:
                    key = (cn1, cn2, cn3)
                    if key in _W5_PROMO_TABLES:
                        tb = _W5_PROMO_TABLES[key]; hp = ("Pawn" in key)
                        q_idx = _canonical_flat_5(wkp[0]*8+wkp[1], ws[0].pos[0]*8+ws[0].pos[1], ws[1].pos[0]*8+ws[1].pos[1], ws[2].pos[0]*8+ws[2].pos[1], bkp[0]*8+bkp[1], opp_turn_idx, hp, cn1, cn2, cn3)
                        val = int(tb.flat[q_idx])
                        if val < 0: known_wins.append(abs(val) + 1)
            else:
                ext = _w5_ext_dtm(board, opp_turn_idx)
                if ext is not None and ext > 0: known_wins.append(ext + 1)
            board.unmake_move(record)
        return (flat, ('w', immediate_win, tuple(known_wins), tuple(child_flats)))
    else:
        legal_moves, escape, known_wins, child_flats = 0, False, [], []
        for start, end in moves:
            record = board.make_move_track(start, end)
            if not board.black_king_pos or is_in_check(board, 'black'): board.unmake_move(record); continue
            legal_moves += 1
            wkp = board.white_king_pos
            if not wkp: escape = True; board.unmake_move(record); continue
            bkp = board.black_king_pos
            w_nk = [p for p in board.white_pieces if not isinstance(p, King)]
            if len(w_nk) == 3:
                ws = sorted(w_nk, key=lambda p: (_PIECE_CANONICAL_ORDER.get(type(p),99), p.pos[0]*8+p.pos[1]))
                cn1,cn2,cn3 = type(ws[0]).__name__,type(ws[1]).__name__,type(ws[2]).__name__
                if cn1==_W5_P1_NAME and cn2==_W5_P2_NAME and cn3==_W5_P3_NAME:
                    child_flats.append(_canonical_flat_5(wkp[0]*8+wkp[1], ws[0].pos[0]*8+ws[0].pos[1], ws[1].pos[0]*8+ws[1].pos[1], ws[2].pos[0]*8+ws[2].pos[1], bkp[0]*8+bkp[1], opp_turn_idx, _W5_HAS_PAWN, cn1, cn2, cn3))
                else: escape = True
            else:
                ext = _w5_ext_dtm(board, opp_turn_idx)
                if ext is not None and ext > 0: known_wins.append(ext)
                else: escape = True
            board.unmake_move(record)
        return (flat, ('b', legal_moves, escape, tuple(known_wins), tuple(child_flats)))

def _transpose_sq(a):
    return (a % 8) * 8 + (a // 8)

def _keep_if_canonical_diag(wk_arr, cols, same_pairs):
    """Non-pawn tables: with the white king on the a1-h8 diagonal the transpose is a second symmetry
    that maps the king to itself. Keep a row only if the transposed (type-sorted) tuple is not smaller,
    i.e. only if it is the canonical representative that _canonical_flat_* would return."""
    t = [_transpose_sq(a) for a in cols]
    for i, j in same_pairs:
        sw = t[i] > t[j]
        ti = np.where(sw, t[j], t[i]); tj = np.where(sw, t[i], t[j]); t[i], t[j] = ti, tj
    less = np.zeros(len(wk_arr), dtype=bool); decided = np.zeros(len(wk_arr), dtype=bool)
    for o, x in zip(cols, t):
        lt = o < x; gt = o > x
        less |= (~decided) & lt
        decided |= lt | gt
    return ((wk_arr // 8) != (wk_arr % 8)) | less | ~decided

def _iter_valid_5same(total, p1n, p2n, p3n, has_pawn, chunk_size=1_000_000):
    wk_list = np.array(PAWN_WK_SQUARES if has_pawn else NON_PAWN_WK_SQUARES)
    same_12 = (p1n == p2n); same_23 = (p2n == p3n)
    pairs = ([(0, 1)] if same_12 else []) + ([(1, 2)] if same_23 else []) + ([(0, 1)] if same_12 else [])
    for start in range(0, total, chunk_size):
        end_c = min(start + chunk_size, total); flat = np.arange(start, end_c, dtype=np.int64); rest = flat // 2
        bk_arr = rest % 64; rest //= 64; p3_arr = rest % 64; rest //= 64
        p2_arr = rest % 64; rest //= 64; p1_arr = rest % 64; wk_idx = rest // 64; wk_arr = wk_list[wk_idx]
        mask = ((wk_arr != p1_arr) & (wk_arr != p2_arr) & (wk_arr != p3_arr) & (wk_arr != bk_arr) &
                (p1_arr != p2_arr) & (p1_arr != p3_arr) & (p1_arr != bk_arr) &
                (p2_arr != p3_arr) & (p2_arr != bk_arr) & (p3_arr != bk_arr))
        if p1n == "Pawn": mask &= (p1_arr >= 8) & (p1_arr < 56)
        if p2n == "Pawn": mask &= (p2_arr >= 8) & (p2_arr < 56)
        if p3n == "Pawn": mask &= (p3_arr >= 8) & (p3_arr < 56)
        if same_12: mask &= (p1_arr <= p2_arr)
        if same_23: mask &= (p2_arr <= p3_arr)
        if p1n == "Bishop" and p2n == "Bishop":
            mask &= ((p1_arr // 8 + p1_arr % 8) % 2) != ((p2_arr // 8 + p2_arr % 8) % 2)
        if p2n == "Bishop" and p3n == "Bishop":
            mask &= ((p2_arr // 8 + p2_arr % 8) % 2) != ((p3_arr // 8 + p3_arr % 8) % 2)
        if not has_pawn and mask.any():
            idx = np.nonzero(mask)[0]
            keep = _keep_if_canonical_diag(wk_arr[idx], [p1_arr[idx], p2_arr[idx], p3_arr[idx], bk_arr[idx]], pairs)
            mask[idx[~keep]] = False
        yield flat, mask

def _gen_valid_5same_indices_numpy(total, p1n, p2n, p3n, has_pawn, chunk_size=1_000_000):
    for flat, mask in _iter_valid_5same(total, p1n, p2n, p3n, has_pawn, chunk_size):
        if mask.any():
            yield flat[mask].tolist()

def _count_valid_5same_indices_numpy(total, p1n, p2n, p3n, has_pawn, chunk_size=1_000_000):
    return sum(int(np.count_nonzero(mask)) for _, mask in _iter_valid_5same(total, p1n, p2n, p3n, has_pawn, chunk_size))

class Generator5:
    def __init__(self, p1_class, p2_class, p3_class):
        ps = sorted([p1_class, p2_class, p3_class], key=lambda c: (_PIECE_CANONICAL_ORDER.get(c, 99), c.__name__))
        self.p1_name = ps[0].__name__; self.p2_name = ps[1].__name__; self.p3_name = ps[2].__name__
        self.has_pawn = ("Pawn" in {self.p1_name, self.p2_name, self.p3_name})
        base_name = f"K_{self.p1_name}_{self.p2_name}_{self.p3_name}_K"
        self.filename = os.path.join(TB_DIR, f"{base_name}{TB_SUFFIX}")
        self.wk_size = 32 if self.has_pawn else 10
        self.total_positions = self.wk_size * 64 * 64 * 64 * 64 * 2
        self.table = None
        self.transition_workers = max(1, (os.cpu_count() or 2) - TB_THREADS_SUBTRACT)

    def generate(self):
        if os.path.exists(self.filename): return
        start_time = time.time()
        sz_mb = self.wk_size * 64**4 * 2 * 1 / 1024**2
        print(f"\n{'='*60}\n GENERATING: K+{self.p1_name}+{self.p2_name}+{self.p3_name} vs K (working int16; disk auto-selects int8/int16)", flush=True)
        print(f" Estimated file size at int8: {sz_mb:.0f} MB\n{'='*60}", flush=True)
        s1 = time.time(); print(f"[Stage 1] Enumerating candidates...", flush=True)
        total = _count_valid_5same_indices_numpy(
            self.total_positions, self.p1_name, self.p2_name, self.p3_name, self.has_pawn)
        print(f"[Stage 1] Done: {total:,} candidates | {_fmt_elapsed(time.time()-s1)}", flush=True)
        
        s2 = time.time(); print(f"[Stage 2] Building flat disk cache ({total:,} states)...", flush=True)
        unsolved_flats = array('I')
        init_table = array('h'); init_out_degree = array('H')
        wtm_promo_idx = array('I'); wtm_promo_val = array('H')
        btm_promo_idx = array('I'); btm_promo_val = array('H')
        
        run_prefix, tmp_b2w, tmp_w2b = _make_temp_graph_paths(self.filename)
        f_b2w = open(tmp_b2w, "wb")
        f_w2b = open(tmp_w2b, "wb")
        
        done = 0
        with multiprocessing.Pool(processes=self.transition_workers, initializer=_init_transition_worker_5,
                                  initargs=(self.p1_name, self.p2_name, self.p3_name), maxtasksperchild=500) as pool:
            chunk_size = 10_000  # 10k reduces IPC pipe messages, preventing Windows send_bytes collisions
            chunk_iter = _gen_valid_5same_indices_numpy(
                self.total_positions, self.p1_name, self.p2_name, self.p3_name, self.has_pawn, chunk_size=chunk_size)
            
            acc = _SameSideAccum(unsolved_flats, init_table, init_out_degree, wtm_promo_idx, wtm_promo_val, btm_promo_idx, btm_promo_val, f_b2w, f_w2b)
            for processed_count, packed in pool.imap(_worker_5_chunk, chunk_iter):
                acc.add(packed)
                done += processed_count
                elapsed = time.time() - start_time; speed = done / max(0.001, time.time() - s2)
                pct = (done / total * 100) if total else 100.0
                print(f"  > {pct:.1f}% ({done:,}/{total:,}) | {speed:,.0f} st/s | Elapsed: {_fmt_elapsed(elapsed)}", end='\r', flush=True)
        
        f_b2w.close(); f_w2b.close()
        print(); s2e = time.time() - s2
        print(f"[Stage 2] Cache built: {len(unsolved_flats):,} valid states | {_fmt_elapsed(s2e)} ({total/max(0.001,s2e):,.0f} st/s avg)", flush=True)
        
        s3 = time.time(); print(f"[Stage 2b] Sorting states and flattening reverse graph via Disk CSR...", flush=True)
        unsolved_flats_np, sort_idx, old_to_new = _sort_unsolved_flats(unsolved_flats)
        init_table_np = np.frombuffer(init_table, dtype=TB_DTYPE)[sort_idx]
        init_out_degree_np = np.frombuffer(init_out_degree, dtype=np.uint16)[sort_idx]
        wtm_promo_idx_np = old_to_new[np.frombuffer(wtm_promo_idx, dtype=np.uint32)]
        wtm_promo_val_np = np.frombuffer(wtm_promo_val, dtype=np.uint16)
        btm_promo_idx_np = old_to_new[np.frombuffer(btm_promo_idx, dtype=np.uint32)]
        btm_promo_val_np = np.frombuffer(btm_promo_val, dtype=np.uint16)
        del unsolved_flats, init_table, init_out_degree, wtm_promo_idx, wtm_promo_val, btm_promo_idx, btm_promo_val, sort_idx
        b2w_head, b2w_edges, b2w_file, b2w_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_b2w, f"{run_prefix}_b2w", old_to_new)
        w2b_head, w2b_edges, w2b_file, w2b_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_w2b, f"{run_prefix}_w2b", old_to_new)
        print(f"[Stage 2b] Done | {_fmt_elapsed(time.time()-s3)}", flush=True)
        
        try:
            table_flat, max_dtm, decisive = _run_flat_bfs(
                unsolved_flats_np, init_table_np, init_out_degree_np,
                wtm_promo_idx_np, wtm_promo_val_np,
                btm_promo_idx_np, btm_promo_val_np,
                b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)

            storage_format = _write_dense_table(self.filename, self.total_positions, unsolved_flats_np, table_flat)
                
            elapsed = time.time() - start_time
            tb_key = os.path.basename(self.filename).replace(TB_SUFFIX, '')
            _safe_record_longest_mate(tb_key, max_dtm, decisive, len(unsolved_flats_np) - decisive, elapsed, storage_format)
            print(f"SUCCESS: {self.filename} | Total time: {_fmt_elapsed(elapsed)}", flush=True)

        finally:
            if hasattr(b2w_head, '_mmap'): b2w_head._mmap.close()
            if hasattr(w2b_head, '_mmap'): w2b_head._mmap.close()
            if hasattr(b2w_edges, '_mmap'): b2w_edges._mmap.close()
            if hasattr(w2b_edges, '_mmap'): w2b_edges._mmap.close()
            del b2w_head; del w2b_head; del b2w_edges; del w2b_edges
            try:
                os.remove(tmp_b2w); os.remove(tmp_w2b)
                os.remove(b2w_file); os.remove(w2b_file)
                os.remove(b2w_head_file); os.remove(w2b_head_file)
            except Exception as e:
                print(f"  [Warning] Temporary file cleanup failed: {e}")

# ==============================================================================
# 5-MAN CROSS GENERATOR
# ==============================================================================
_W5V_HAS_PAWN = False; _W5V_W1_NAME = None; _W5V_W2_NAME = None; _W5V_B_NAME = None
_W5V_3MAN_TABLES = {}; _W5V_4MAN_TABLES = {}; _W5V_4VS_TABLES = {}; _W5V_PROMO_TABLES = {}
_W5V_BOARD = None; _W5V_WK_OBJ = None; _W5V_WP1_OBJ = None; _W5V_WP2_OBJ = None; _W5V_BK_OBJ = None; _W5V_BP_OBJ = None

def _init_transition_worker_5vs(w1_name, w2_name, b_name):
    try:
        _install_worker_interrupt_ignores()
        global _W5V_HAS_PAWN, _W5V_W1_NAME, _W5V_W2_NAME, _W5V_B_NAME
        global _W5V_3MAN_TABLES, _W5V_4MAN_TABLES, _W5V_4VS_TABLES, _W5V_PROMO_TABLES
        global _W5V_BOARD, _W5V_WK_OBJ, _W5V_WP1_OBJ, _W5V_WP2_OBJ, _W5V_BK_OBJ, _W5V_BP_OBJ
        _W5V_W1_NAME, _W5V_W2_NAME, _W5V_B_NAME = w1_name, w2_name, b_name
        _W5V_HAS_PAWN = ("Pawn" in {w1_name, w2_name, b_name})
        _W5V_3MAN_TABLES.clear(); _W5V_4MAN_TABLES.clear(); _W5V_4VS_TABLES.clear(); _W5V_PROMO_TABLES.clear()
        for name in PIECE_CLASS_BY_NAME:
            path = os.path.join(TB_DIR, f"K_{name}_K{TB_SUFFIX}")
            if os.path.exists(path): _W5V_3MAN_TABLES[name] = _load_3man_table_file(path)
        needed_4man = {tuple(sorted([w1_name, w2_name]))}
        if "Pawn" in [w1_name, w2_name]:
            needed_4man.add(tuple(sorted([w1_name, "Queen"])))
            needed_4man.add(tuple(sorted([w2_name, "Queen"])))
        for key in needed_4man:
            path = os.path.join(TB_DIR, f"K_{key[0]}_{key[1]}_K{TB_SUFFIX}")
            if os.path.exists(path): _W5V_4MAN_TABLES[f"{key[0]}_{key[1]}"] = _load_4man_table_file(path)

        needed_4vs = {
            tuple(sorted([w1_name, b_name])),
            tuple(sorted([w2_name, b_name]))
        }
        if "Pawn" in [w1_name, w2_name]:
            needed_4vs.add(tuple(sorted(["Queen", b_name])))
        if b_name == "Pawn":
            needed_4vs.add(tuple(sorted([w1_name, "Queen"])))
            needed_4vs.add(tuple(sorted([w2_name, "Queen"])))
            if "Pawn" in [w1_name, w2_name]:
                needed_4vs.add(tuple(sorted(["Queen", "Queen"])))
        for key in needed_4vs:
            path = os.path.join(TB_DIR, f"K_{key[0]}_vs_{key[1]}_K{TB_SUFFIX}")
            if os.path.exists(path) and os.path.exists(path + TB_WDL_MARKER_SUFFIX):
                _W5V_4VS_TABLES[f"{key[0]}_vs_{key[1]}"] = _load_4man_table_file(path)
        if _W5V_HAS_PAWN:
            if "Pawn" in [w1_name, w2_name]:
                w_names = [w1_name, w2_name]; w_names[w_names.index("Pawn")] = "Queen"
                w_names.sort(key=lambda n: (_PIECE_CANONICAL_ORDER.get(PIECE_CLASS_BY_NAME[n],99), n))
                tb_name = f"K_{w_names[0]}_{w_names[1]}_vs_{b_name}_K{TB_SUFFIX}"
                path = os.path.join(TB_DIR, tb_name)
                if os.path.exists(path) and os.path.exists(path + TB_WDL_MARKER_SUFFIX):
                    _W5V_PROMO_TABLES[("w", tuple(w_names), b_name)] = _load_5man_table_file(path)
            if b_name == "Pawn":
                tb_name = f"K_{w1_name}_{w2_name}_vs_Queen_K{TB_SUFFIX}"
                path = os.path.join(TB_DIR, tb_name)
                if os.path.exists(path) and os.path.exists(path + TB_WDL_MARKER_SUFFIX):
                    _W5V_PROMO_TABLES[("b", (w1_name, w2_name), "Queen")] = _load_5man_table_file(path)
        _W5V_BOARD = Board(setup=False)
        _W5V_WK_OBJ = King('white'); _W5V_WP1_OBJ = PIECE_CLASS_BY_NAME[w1_name]('white'); _W5V_WP2_OBJ = PIECE_CLASS_BY_NAME[w2_name]('white')
        _W5V_BK_OBJ = King('black'); _W5V_BP_OBJ = PIECE_CLASS_BY_NAME[b_name]('black')
        _W5V_BOARD.white_pieces[:] = [_W5V_WK_OBJ, _W5V_WP1_OBJ, _W5V_WP2_OBJ]; _W5V_BOARD.black_pieces[:] = [_W5V_BK_OBJ, _W5V_BP_OBJ]
        pcz = _W5V_BOARD.piece_counts_z; pcz['white'][King.z_idx] = pcz['black'][King.z_idx] = 1
        pcz['white'][_W5V_WP1_OBJ.z_idx] += 1; pcz['white'][_W5V_WP2_OBJ.z_idx] += 1; pcz['black'][_W5V_BP_OBJ.z_idx] += 1
        _sync_board_z_lists(_W5V_BOARD)
    except Exception as e:
        import traceback
        print(f"\n[Worker Init Error] 5-man cross worker failed to start: {e}", flush=True)
        traceback.print_exc()
        raise e

def _w5v_stm_value_3man(piece_name, wk, p, bk, turn_idx, is_white_piece):
    tb = _W5V_3MAN_TABLES.get(piece_name)
    if tb is None: return 0
    if is_white_piece:
        q_idx = _canonical_flat_3(wk[0]*8+wk[1], p[0]*8+p[1], bk[0]*8+bk[1], turn_idx, piece_name=="Pawn")
        return int(tb.flat[q_idx])

    t2 = 1 - turn_idx
    atk_k, atk_p, def_k = _flip(bk), _flip(p), _flip(wk)
    q_idx = _canonical_flat_3(atk_k[0]*8+atk_k[1], atk_p[0]*8+atk_p[1], def_k[0]*8+def_k[1], t2, piece_name=="Pawn")
    return int(tb.flat[q_idx])

def _w5v_ext_stm_value(board, turn_idx):
    w_nk = [p for p in board.white_pieces if not isinstance(p, King)]
    b_nk = [p for p in board.black_pieces if not isinstance(p, King)]
    wkp, bkp = board.white_king_pos, board.black_king_pos
    nw, nb = len(w_nk), len(b_nk)

    if nw == 2 and nb == 1:
        ws = sorted(w_nk, key=lambda p: (_PIECE_CANONICAL_ORDER.get(type(p),99), p.pos[0]*8+p.pos[1]))
        cw1, cw2 = type(ws[0]).__name__, type(ws[1]).__name__
        cb = type(b_nk[0]).__name__
        if cw1 == _W5V_W1_NAME and cw2 == _W5V_W2_NAME and cb == _W5V_B_NAME:
            return _IN_TABLE_SENTINEL
        key = ("w" if cb == _W5V_B_NAME else "b", (cw1, cw2), cb)
        tb = _W5V_PROMO_TABLES.get(key)
        if tb is None: return 0
        hp = ("Pawn" in {cw1, cw2, cb})
        q_idx = _canonical_flat_5vs(
            wkp[0]*8+wkp[1], ws[0].pos[0]*8+ws[0].pos[1],
            ws[1].pos[0]*8+ws[1].pos[1], bkp[0]*8+bkp[1],
            b_nk[0].pos[0]*8+b_nk[0].pos[1], turn_idx, hp, cw1, cw2)
        return int(tb.flat[q_idx])

    if nw == 2 and nb == 0:
        ws = sorted(w_nk, key=lambda p: (_PIECE_CANONICAL_ORDER.get(type(p),99), p.pos[0]*8+p.pos[1]))
        n1, n2 = type(ws[0]).__name__, type(ws[1]).__name__
        tb = _W5V_4MAN_TABLES.get(f"{n1}_{n2}")
        if tb is None: return 0
        hp = ("Pawn" in {n1, n2})
        q_idx = _canonical_flat_4(
            wkp[0]*8+wkp[1], ws[0].pos[0]*8+ws[0].pos[1],
            ws[1].pos[0]*8+ws[1].pos[1], bkp[0]*8+bkp[1],
            turn_idx, hp, n1 == n2)
        return int(tb.flat[q_idx])

    if nw == 1 and nb == 1:
        wn, bn = type(w_nk[0]).__name__, type(b_nk[0]).__name__
        sn1, sn2 = sorted([wn, bn])
        tb = _W5V_4VS_TABLES.get(f"{sn1}_vs_{sn2}")
        if tb is None: return 0
        hp = ("Pawn" in {wn, bn})
        if wn <= bn:
            q_idx = _canonical_flat_4vs(
                wkp[0]*8+wkp[1], w_nk[0].pos[0]*8+w_nk[0].pos[1],
                bkp[0]*8+bkp[1], b_nk[0].pos[0]*8+b_nk[0].pos[1],
                turn_idx, hp)
        else:
            t2 = 1 - turn_idx
            bk_f, bp_f = _flip(bkp), _flip(b_nk[0].pos)
            wk_f, wp_f = _flip(wkp), _flip(w_nk[0].pos)
            q_idx = _canonical_flat_4vs(
                bk_f[0]*8+bk_f[1], bp_f[0]*8+bp_f[1],
                wk_f[0]*8+wk_f[1], wp_f[0]*8+wp_f[1],
                t2, hp)
        return int(tb.flat[q_idx])

    if nw == 1 and nb == 0:
        return _w5v_stm_value_3man(type(w_nk[0]).__name__, wkp, w_nk[0].pos, bkp, turn_idx, True)
    if nw == 0 and nb == 1:
        return _w5v_stm_value_3man(type(b_nk[0]).__name__, wkp, b_nk[0].pos, bkp, turn_idx, False)
    if nw == 0 and nb == 0:
        return 0
    return 0

def _worker_5vs_chunk(flats):
    return len(flats), _pack_full_wdl([r for f in flats if (r := _build_transition_worker_5vs(f)) is not None])

def _build_transition_worker_5vs(flat):
    rest = flat // 2; bp_sq = rest % 64; rest //= 64; bk_sq = rest % 64; rest //= 64
    wp2_sq = rest % 64; rest //= 64; wp1_sq = rest % 64; wk_idx = rest // 64
    wk_sq = PAWN_WK_SQUARES[wk_idx] if _W5V_HAS_PAWN else NON_PAWN_WK_SQUARES[wk_idx]
    turn_is_white = (flat % 2 == 0); opp_turn_idx = 1 - (flat % 2)
    wk=(wk_sq//8,wk_sq%8); wp1=(wp1_sq//8,wp1_sq%8); wp2=(wp2_sq//8,wp2_sq%8); bk=(bk_sq//8,bk_sq%8); bp=(bp_sq//8,bp_sq%8)
    board = _W5V_BOARD; g = board.grid
    for p in (_W5V_WK_OBJ,_W5V_WP1_OBJ,_W5V_WP2_OBJ,_W5V_BK_OBJ,_W5V_BP_OBJ):
        if p.pos: g[p.pos[0]][p.pos[1]] = None
    _W5V_WK_OBJ.pos,_W5V_WP1_OBJ.pos,_W5V_WP2_OBJ.pos = wk,wp1,wp2; _W5V_BK_OBJ.pos,_W5V_BP_OBJ.pos = bk,bp
    _W5V_WK_OBJ._list_pos,_W5V_WP1_OBJ._list_pos,_W5V_WP2_OBJ._list_pos = 0,1,2; _W5V_BK_OBJ._list_pos,_W5V_BP_OBJ._list_pos = 0,1
    g[wk[0]][wk[1]],g[wp1[0]][wp1[1]],g[wp2[0]][wp2[1]] = _W5V_WK_OBJ,_W5V_WP1_OBJ,_W5V_WP2_OBJ
    g[bk[0]][bk[1]],g[bp[0]][bp[1]] = _W5V_BK_OBJ,_W5V_BP_OBJ
    board.white_king_pos,board.black_king_pos = wk,bk
    board.white_pieces[:] = [_W5V_WK_OBJ,_W5V_WP1_OBJ,_W5V_WP2_OBJ]; board.black_pieces[:] = [_W5V_BK_OBJ,_W5V_BP_OBJ]
    if is_in_check(board, 'black' if turn_is_white else 'white'): return None
    turn = 'white' if turn_is_white else 'black'
    opponent = 'black' if turn_is_white else 'white'
    moves = get_all_pseudo_legal_moves(board, turn)

    legal_moves, immediate_win, known_values, child_flats = 0, False, [], []
    for start, end in moves:
        record = board.make_move_track(start, end)
        own_king_pos = board.white_king_pos if turn_is_white else board.black_king_pos
        if not own_king_pos or is_in_check(board, turn):
            board.unmake_move(record); continue
        legal_moves += 1

        opp_king_pos = board.black_king_pos if turn_is_white else board.white_king_pos
        if not opp_king_pos or not has_legal_moves(board, opponent):
            immediate_win = True; board.unmake_move(record); break

        ext = _w5v_ext_stm_value(board, opp_turn_idx)
        if ext == _IN_TABLE_SENTINEL:
            w_nk = [p for p in board.white_pieces if not isinstance(p, King)]
            b_nk = [p for p in board.black_pieces if not isinstance(p, King)]
            ws = sorted(w_nk, key=lambda p: (_PIECE_CANONICAL_ORDER.get(type(p),99), p.pos[0]*8+p.pos[1]))
            if len(ws) == 2 and len(b_nk) == 1:
                child_flats.append(_canonical_flat_5vs(
                    board.white_king_pos[0]*8+board.white_king_pos[1],
                    ws[0].pos[0]*8+ws[0].pos[1],
                    ws[1].pos[0]*8+ws[1].pos[1],
                    board.black_king_pos[0]*8+board.black_king_pos[1],
                    b_nk[0].pos[0]*8+b_nk[0].pos[1],
                    opp_turn_idx, _W5V_HAS_PAWN,
                    type(ws[0]).__name__, type(ws[1]).__name__))
            else:
                known_values.append(0)
        else:
            known_values.append(int(ext))
        board.unmake_move(record)

    if legal_moves == 0:
        return (flat, ('g', -1, (), ()))
    if immediate_win:
        return (flat, ('g', 1, (), ()))
    return (flat, ('g', 0, tuple(known_values), tuple(child_flats)))

def _iter_valid_5vs(total, w1n, w2n, bn, has_pawn, same_wp, chunk_size=1_000_000):
    wk_list = np.array(PAWN_WK_SQUARES if has_pawn else NON_PAWN_WK_SQUARES)
    for start in range(0, total, chunk_size):
        end_c = min(start + chunk_size, total); flat = np.arange(start, end_c, dtype=np.int64); rest = flat // 2
        bp_arr = rest % 64; rest //= 64; bk_arr = rest % 64; rest //= 64
        wp2_arr = rest % 64; rest //= 64; wp1_arr = rest % 64; wk_idx = rest // 64; wk_arr = wk_list[wk_idx]
        mask = ((wk_arr != wp1_arr) & (wk_arr != wp2_arr) & (wk_arr != bk_arr) & (wk_arr != bp_arr) &
                (wp1_arr != wp2_arr) & (wp1_arr != bk_arr) & (wp1_arr != bp_arr) &
                (wp2_arr != bk_arr) & (wp2_arr != bp_arr) & (bk_arr != bp_arr))
        if w1n == "Pawn": mask &= (wp1_arr >= 8) & (wp1_arr < 56)
        if w2n == "Pawn": mask &= (wp2_arr >= 8) & (wp2_arr < 56)
        if bn  == "Pawn": mask &= (bp_arr  >= 8) & (bp_arr  < 56)
        if same_wp: mask &= (wp1_arr <= wp2_arr)
        if w1n == "Bishop" and w2n == "Bishop":
            mask &= ((wp1_arr // 8 + wp1_arr % 8) % 2) != ((wp2_arr // 8 + wp2_arr % 8) % 2)
        if not has_pawn and mask.any():
            idx = np.nonzero(mask)[0]
            keep = _keep_if_canonical_diag(wk_arr[idx], [wp1_arr[idx], wp2_arr[idx], bk_arr[idx], bp_arr[idx]],
                                           [(0, 1)] if same_wp else [])
            mask[idx[~keep]] = False
        yield flat, mask

def _gen_valid_5vs_indices_numpy(total, w1n, w2n, bn, has_pawn, same_wp, chunk_size=1_000_000):
    for flat, mask in _iter_valid_5vs(total, w1n, w2n, bn, has_pawn, same_wp, chunk_size):
        if mask.any():
            yield flat[mask].tolist()

def _count_valid_5vs_indices_numpy(total, w1n, w2n, bn, has_pawn, same_wp, chunk_size=1_000_000):
    return sum(int(np.count_nonzero(mask)) for _, mask in _iter_valid_5vs(total, w1n, w2n, bn, has_pawn, same_wp, chunk_size))

class Generator5Vs:
    def __init__(self, w1_class, w2_class, b_class):
        ws = sorted([w1_class, w2_class], key=lambda c: (_PIECE_CANONICAL_ORDER.get(c,99), c.__name__))
        self.w1_name, self.w2_name = ws[0].__name__, ws[1].__name__; self.b_name = b_class.__name__
        self.same_wp = (self.w1_name == self.w2_name)
        self.has_pawn = ("Pawn" in {self.w1_name, self.w2_name, self.b_name})
        base_name = f"K_{self.w1_name}_{self.w2_name}_vs_{self.b_name}_K"
        self.filename = os.path.join(TB_DIR, f"{base_name}{TB_SUFFIX}")
        self.wk_size = 32 if self.has_pawn else 10
        self.total_positions = self.wk_size * 64 * 64 * 64 * 64 * 2
        self.table = None
        self.transition_workers = max(1, (os.cpu_count() or 2) - TB_THREADS_SUBTRACT)

    def generate(self):
        if os.path.exists(self.filename) and os.path.exists(self.filename + TB_WDL_MARKER_SUFFIX): return
        start_time = time.time()
        sz_mb = self.wk_size * 64**4 * 2 * 1 / 1024**2
        print(f"\n{'='*60}\n GENERATING: K+{self.w1_name}+{self.w2_name} vs K+{self.b_name} (working int16; disk auto-selects int8/int16)", flush=True)
        print(f" Estimated file size at int8: {sz_mb:.0f} MB\n{'='*60}", flush=True)
        s1 = time.time(); print(f"[Stage 1] Enumerating candidates...", flush=True)
        total = _count_valid_5vs_indices_numpy(
            self.total_positions, self.w1_name, self.w2_name,
            self.b_name, self.has_pawn, self.same_wp)
        print(f"[Stage 1] Done: {total:,} candidates | {_fmt_elapsed(time.time()-s1)}", flush=True)
        
        s2 = time.time(); print(f"[Stage 2] Building flat disk cache ({total:,} states)...", flush=True)
        unsolved_flats = array('I')
        init_table = array('h'); init_out_degree = array('H')
        init_max_child_dtm = array('H')
        
        run_prefix, tmp_b2w, tmp_w2b = _make_temp_graph_paths(self.filename)
        f_b2w = open(tmp_b2w, "wb")
        f_w2b = open(tmp_w2b, "wb")
        
        done = 0
        with multiprocessing.Pool(processes=self.transition_workers, initializer=_init_transition_worker_5vs,
                                  initargs=(self.w1_name, self.w2_name, self.b_name), maxtasksperchild=500) as pool:
            chunk_size = 10_000  # 10k reduces IPC pipe messages, preventing Windows send_bytes collisions
            chunk_iter = _gen_valid_5vs_indices_numpy(
                self.total_positions, self.w1_name, self.w2_name,
                self.b_name, self.has_pawn, self.same_wp, chunk_size=chunk_size)
            
            acc = _FullWdlAccum(unsolved_flats, init_table, init_out_degree, init_max_child_dtm, f_b2w, f_w2b)
            for processed_count, packed in pool.imap(_worker_5vs_chunk, chunk_iter):
                acc.add(packed)
                done += processed_count
                elapsed = time.time() - start_time; speed = done / max(0.001, time.time() - s2)
                pct = (done / total * 100) if total else 100.0
                print(f"  > {pct:.1f}% ({done:,}/{total:,}) | {speed:,.0f} st/s | Elapsed: {_fmt_elapsed(elapsed)}", end='\r', flush=True)
        
        f_b2w.close(); f_w2b.close()
        print(); s2e = time.time() - s2
        print(f"[Stage 2] Cache built: {len(unsolved_flats):,} valid states | {_fmt_elapsed(s2e)} ({total/max(0.001,s2e):,.0f} st/s avg)", flush=True)
        
        s3 = time.time(); print(f"[Stage 2b] Sorting states and flattening reverse graph via Disk CSR...", flush=True)
        unsolved_flats_np, sort_idx, old_to_new = _sort_unsolved_flats(unsolved_flats)
        init_table_np = np.frombuffer(init_table, dtype=TB_DTYPE)[sort_idx]
        init_out_degree_np = np.frombuffer(init_out_degree, dtype=np.uint16)[sort_idx]
        init_max_child_dtm_np = np.frombuffer(init_max_child_dtm, dtype=np.uint16)[sort_idx]
        del unsolved_flats, init_table, init_out_degree, init_max_child_dtm, sort_idx
        b2w_head, b2w_edges, b2w_file, b2w_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_b2w, f"{run_prefix}_b2w", old_to_new)
        w2b_head, w2b_edges, w2b_file, w2b_head_file = _build_csr_from_disk(unsolved_flats_np, tmp_w2b, f"{run_prefix}_w2b", old_to_new)
        print(f"[Stage 2b] Done | {_fmt_elapsed(time.time()-s3)}", flush=True)
        
        try:
            table_flat, max_dtm, decisive = _run_flat_bfs_full_wdl(
                unsolved_flats_np,
                init_table_np,
                init_out_degree_np,
                init_max_child_dtm_np,
                b2w_head, b2w_edges, w2b_head, w2b_edges, start_time)

            storage_format = _write_dense_table(self.filename, self.total_positions, unsolved_flats_np, table_flat)
            _write_wdl_marker(self.filename)
                
            elapsed = time.time() - start_time
            tb_key = os.path.basename(self.filename).replace(TB_SUFFIX, '')
            _safe_record_longest_mate(tb_key, max_dtm, decisive, len(unsolved_flats_np) - decisive, elapsed, storage_format)
            print(f"SUCCESS: {self.filename} | Total time: {_fmt_elapsed(elapsed)}", flush=True)

        finally:
            if hasattr(b2w_head, '_mmap'): b2w_head._mmap.close()
            if hasattr(w2b_head, '_mmap'): w2b_head._mmap.close()
            if hasattr(b2w_edges, '_mmap'): b2w_edges._mmap.close()
            if hasattr(w2b_edges, '_mmap'): w2b_edges._mmap.close()
            del b2w_head; del w2b_head; del b2w_edges; del w2b_edges
            try:
                os.remove(tmp_b2w); os.remove(tmp_w2b)
                os.remove(b2w_file); os.remove(w2b_file)
                os.remove(b2w_head_file); os.remove(w2b_head_file)
            except Exception as e:
                print(f"  [Warning] Temporary file cleanup failed: {e}")

# ==============================================================================
# ENTRY POINT
# ==============================================================================

def auto_cleanup_tb_directory():
    if not os.path.exists(TB_DIR): return
    print("[Auto-Cleanup] Scanning for orphaned temp files and incomplete tables...")
    cleaned = 0

    # Startup cleanup assumes only one generator process is running.
    if os.path.isdir(TEMP_DIR):
        for tf in os.listdir(TEMP_DIR):
            tpath = os.path.join(TEMP_DIR, tf)
            if os.path.isfile(tpath):
                try:
                    os.remove(tpath)
                    cleaned += 1
                except OSError as e:
                    print(f"  [Warning] Failed to remove temporary file {tpath}: {e}")
    
    for f in os.listdir(TB_DIR):
        path = os.path.join(TB_DIR, f)
        
        # 1. Nuke any leftover temp files from crashes
        if f.endswith(".tmp") or any(x in f for x in ("_tmp_", "_bin_", "_edges.")):
            try:
                os.remove(path)
                cleaned += 1
            except: pass
            continue
            
        # 2a. Orphaned WDL marker (its table .bin was deleted)
        if f.endswith(TB_SUFFIX + TB_WDL_MARKER_SUFFIX):
            if not os.path.exists(path[:-len(TB_WDL_MARKER_SUFFIX)]):
                print(f"  [!] Deleting orphaned WDL marker: {f}")
                try:
                    os.remove(path)
                    cleaned += 1
                except: pass
            continue

        # 2. Check for incomplete cross-tables (missing WDL markers)
        if f.endswith(TB_SUFFIX) and "_vs_" in f:
            wdl_path = path + TB_WDL_MARKER_SUFFIX
            if not os.path.exists(wdl_path):
                print(f"  [!] Deleting incomplete cross-table: {f}")
                try:
                    os.remove(path)
                    cleaned += 1
                except: pass
                continue
                
    if cleaned > 0:
        print(f"[Auto-Cleanup] Removed {cleaned} leftover/incomplete files.\n")

def is_possible(pieces):
    counts = {Queen: 0, Rook: 0, Bishop: 0, Knight: 0, Pawn: 0}
    for p in pieces: counts[p] += 1
    if counts[Rook] > 2 or counts[Bishop] > 2 or counts[Knight] > 2: return False
    return True

if __name__ == "__main__":
    _install_main_interrupt_ignores()
    
    # Single-instance guard: startup cleanup wipes TBs/temp.
    import atexit
    _lock_path = os.path.join(TB_DIR, "generator.lock")
    _lock_pid = str(os.getpid())
    _lock_token = uuid.uuid4().hex
    _lock_owner = f"{_lock_pid} {_lock_token}"
    _lock_fd = None
    for _attempt in range(3):
        try:
            _lock_fd = os.open(_lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if _remove_stale_generator_lock(_lock_path):
                continue
            print(f"Another generator appears to be running (lock file: {_lock_path}).\n"
                  "The lock is retained because its owner may still be active.")
            sys.exit(1)
    if _lock_fd is None:
        print(f"Could not claim generator lock after retries: {_lock_path}")
        sys.exit(1)
    try:
        os.write(_lock_fd, (_lock_owner + "\n").encode("ascii"))
    except BaseException:
        try:
            os.remove(_lock_path)
        except OSError:
            pass
        raise
    finally:
        os.close(_lock_fd)

    def _release_generator_lock():
        try:
            with open(_lock_path, "r", encoding="ascii") as lock_file:
                if lock_file.read().strip() == _lock_owner:
                    os.remove(_lock_path)
        except OSError:
            pass

    atexit.register(_release_generator_lock)
    try:
        _install_windows_console_close_handler(_release_generator_lock)
    except Exception as e:
        print(f"[Lock] Windows close handler unavailable; stale-lock recovery remains enabled: {e}", flush=True)

    # Run the auto-cleanup routine before starting
    auto_cleanup_tb_directory()
    
    overall_start = time.time()
    print("=== Tablebase Generator (v24.6 - Adaptive DTM Storage & 64-bit CSR) ===")

    all_pieces = [Queen, Rook, Bishop, Knight, Pawn]
    all_gens = []

    # --- TIER 1 & 2: 3-Man ---
    for pc in all_pieces:
        all_gens.append(Generator(pc))

    # --- TIER 3 & 4: 4-Man Same-Side ---
    for p1, p2 in combinations_with_replacement(all_pieces, 2):
        if is_possible([p1, p2]):
            all_gens.append(Generator4(p1, p2))

    # --- TIER 3b & 4b: 4-Man Cross (K+w vs K+b) ---
    for w, b in combinations_with_replacement(all_pieces, 2):
        all_gens.append(Generator4Vs(w, b))

    # --- TIER 5 & 6: 5-Man Same-Side ---
    for p1, p2, p3 in combinations_with_replacement(all_pieces, 3):
        if is_possible([p1, p2, p3]):
            all_gens.append(Generator5(p1, p2, p3))

    # --- TIER 5b & 6b: 5-Man Cross (K+w1+w2 vs K+b) ---
    seen_5vs = set()
    for w1, w2 in combinations_with_replacement(all_pieces, 2):
        if not is_possible([w1, w2]): continue
        for b in all_pieces:
            ws = tuple(sorted([w1.__name__, w2.__name__]))
            key = (ws[0], ws[1], b.__name__)
            if key not in seen_5vs:
                seen_5vs.add(key)
                all_gens.append(Generator5Vs(w1, w2, b))

    # --- TOPOLOGICAL SORTING ---
    def get_gen_sort_key(gen):
        if isinstance(gen, Generator):
            return (3, 1 if gen.piece_name == "Pawn" else 0)
        elif isinstance(gen, Generator4):
            return (4, sum(1 for n in [gen.p1_name, gen.p2_name] if n == "Pawn"))
        elif isinstance(gen, Generator4Vs):
            return (4, sum(1 for n in [gen.w_name, gen.b_name] if n == "Pawn"))
        elif isinstance(gen, Generator5):
            return (5, sum(1 for n in [gen.p1_name, gen.p2_name, gen.p3_name] if n == "Pawn"))
        elif isinstance(gen, Generator5Vs):
            return (5, sum(1 for n in [gen.w1_name, gen.w2_name, gen.b_name] if n == "Pawn"))
        return (99, 99)

    all_gens.sort(key=get_gen_sort_key)

    # --- EXECUTE ---
    print(f"\nFound {len(all_gens)} valid Tablebases to generate.")
    print("Generation order strictly optimized for Pawn promotion dependencies.")
    
    for i, gen in enumerate(all_gens, 1):
        print(f"\n[{i}/{len(all_gens)}] Queued: {os.path.basename(gen.filename)}")
        gen.generate()

    overall_elapsed = time.time() - overall_start
    print(f"\n\n=== ALL TABLEBASE GENERATION COMPLETE ===")
    print(f"=== Total overall runtime: {_fmt_elapsed(overall_elapsed)} ===")
