"""Independent pure-Python reference verifiers for VERA Benchmarks A-F.

Each verifier is decoupled from dataset generators so labels, masks, and
exact-match evaluations can be independently audited.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Any, Mapping, Sequence


def _to_int_list(values: Any) -> list[int]:
    """Convert a sequence or tensor-like object into a plain Python list of ints."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (int, float)):
        return [int(values)]
    return [int(v) for v in values]


def _to_float_list(values: Any) -> list[float]:
    """Convert a sequence or tensor-like object into a plain Python list of floats."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (int, float)):
        return [float(values)]
    return [float(v) for v in values]


def _to_int_scalar(value: Any) -> int:
    """Convert a scalar tensor or numeric value into a Python int."""
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _normalize_grid(grid: Any) -> list[list[int]] | None:
    """Normalize a 2D list/tensor or square 1D sequence into a 2D list of ints."""
    if hasattr(grid, "detach"):
        raw = grid.detach().cpu().tolist()
    elif hasattr(grid, "tolist"):
        raw = grid.tolist()
    else:
        raw = grid

    if not isinstance(raw, (list, tuple)) or not raw:
        return None

    if isinstance(raw[0], (list, tuple)):
        width = len(raw[0])
        if width == 0 or any(not isinstance(row, (list, tuple)) or len(row) != width for row in raw):
            return None
        return [[int(cell) for cell in row] for row in raw]

    # Square 1D flat grid fallback
    n = len(raw)
    side = math.isqrt(n)
    if side * side != n:
        return None
    flat = [int(v) for v in raw]
    return [flat[r * side : (r + 1) * side] for r in range(side)]


def verify_cumulative_parity(
    inputs: Any,
    targets: Any,
    mask: Any | None = None,
) -> bool:
    """Verify Benchmark A: exact running XOR parity over valid binary tokens."""
    inp = _to_int_list(inputs)
    tgt = _to_int_list(targets)
    if not inp or len(inp) != len(tgt):
        return False

    m_list: list[float] | None = None
    if mask is not None:
        m_list = _to_float_list(mask)
        if len(m_list) != len(inp):
            return False

    running = 0
    checked = 0
    for idx, (bit, target) in enumerate(zip(inp, tgt)):
        if m_list is not None and m_list[idx] <= 0.0:
            continue
        if bit not in (0, 1) or target not in (0, 1):
            return False
        running ^= bit
        if target != running:
            return False
        checked += 1
    return checked > 0


def verify_dyck2(tokens: Any) -> tuple[bool, int]:
    """Verify Benchmark B: stack-automaton Dyck-2 recognizer returning (is_valid, max_depth)."""
    toks = _to_int_list(tokens)
    if not toks:
        return False, 0

    stack: list[int] = []
    max_depth = 0
    for tok in toks:
        if tok == 0:  # '('
            stack.append(1)
            if len(stack) > max_depth:
                max_depth = len(stack)
        elif tok == 2:  # '['
            stack.append(3)
            if len(stack) > max_depth:
                max_depth = len(stack)
        elif tok in (1, 3):  # ')' or ']'
            if not stack or stack.pop() != tok:
                return False, max_depth
        else:
            return False, max_depth
    return len(stack) == 0, max_depth


def verify_sorting(
    inputs: Any,
    targets: Any,
    mask: Any | None = None,
) -> bool:
    """Verify Benchmark C: non-decreasing order and exact multiset equality."""
    inp = _to_int_list(inputs)
    tgt = _to_int_list(targets)
    if not inp or len(inp) != len(tgt):
        return False

    if mask is not None:
        m_list = _to_float_list(mask)
        if len(m_list) != len(inp):
            return False
        inp = [x for x, w in zip(inp, m_list) if w > 0.0]
        tgt = [y for y, w in zip(tgt, m_list) if w > 0.0]

    if not tgt:
        return False
    if any(tgt[i] > tgt[i + 1] for i in range(len(tgt) - 1)):
        return False
    return Counter(inp) == Counter(tgt)


def verify_copy_reverse(
    inputs: Any,
    targets: Any,
    target_mask: Any | None = None,
) -> bool:
    """Verify Benchmark D: parse MODE/SEP and check exact copy or reverse output slice."""
    inp = _to_int_list(inputs)
    tgt = _to_int_list(targets)
    if len(inp) != len(tgt) or len(inp) < 4:
        return False

    mode = inp[0]
    if mode not in (0, 1):
        return False

    sep_token = 10
    mask_token = 11
    try:
        sep_idx = inp.index(sep_token, 1)
    except ValueError:
        return False

    payload = inp[1:sep_idx]
    if not payload or any(not (2 <= tok <= 9) for tok in payload):
        return False

    out_start = sep_idx + 1
    out_end = out_start + len(payload)
    if len(inp) < out_end:
        return False

    if any(tok != mask_token for tok in inp[out_start:out_end]):
        return False
    if any(tok != 0 for tok in inp[out_end:]):
        return False

    expected = payload if mode == 0 else list(reversed(payload))
    if tgt[out_start:out_end] != expected:
        return False

    if target_mask is not None:
        tmask = _to_float_list(target_mask)
        if len(tmask) != len(inp):
            return False
        if any(tmask[i] != 0.0 for i in range(out_start)):
            return False
        if any(tmask[i] != 1.0 for i in range(out_start, out_end)):
            return False
        if any(tmask[i] != 0.0 for i in range(out_end, len(tmask))):
            return False

    return True


class _ModularExprParser:
    """Recursive-descent AST evaluator with `*` precedence over `+` and `-`."""

    def __init__(self, tokens: list[int], mod: int) -> None:
        self.tokens = tokens
        self.mod = mod
        self.pos = 0

    def parse(self) -> int:
        val = self._parse_expr()
        if self.pos != len(self.tokens):
            raise ValueError(
                f"Unexpected trailing token {self.tokens[self.pos]} at index {self.pos}"
            )
        return val

    def _parse_expr(self) -> int:
        left = self._parse_term()
        while self.pos < len(self.tokens) and self.tokens[self.pos] in (13, 14):
            op = self.tokens[self.pos]
            self.pos += 1
            right = self._parse_term()
            if op == 13:  # '+'
                left = (left + right) % self.mod
            else:  # '-'
                left = (left - right) % self.mod
        return left

    def _parse_term(self) -> int:
        left = self._parse_factor()
        while self.pos < len(self.tokens) and self.tokens[self.pos] == 15:
            self.pos += 1
            right = self._parse_factor()
            left = (left * right) % self.mod
        return left

    def _parse_factor(self) -> int:
        if self.pos >= len(self.tokens):
            raise ValueError("Unexpected end of modular expression.")
        tok = self.tokens[self.pos]
        if not (0 <= tok < self.mod):
            raise ValueError(f"Expected integer operand in [0, {self.mod - 1}], got {tok}")
        self.pos += 1
        return tok % self.mod


def verify_modular_expr(tokens: Any, mod: int = 13) -> int:
    """Verify Benchmark E: precedence-aware modular arithmetic evaluator."""
    if mod <= 0:
        raise ValueError(f"Modulus must be positive, got {mod}")
    toks = _to_int_list(tokens)
    if 16 in toks:
        pad_idx = toks.index(16)
        if any(t != 16 for t in toks[pad_idx:]):
            raise ValueError("PAD token (16) appears before end of modular expression.")
        toks = toks[:pad_idx]
    if not toks or len(toks) % 2 == 0:
        raise ValueError(f"Invalid modular expression token length: {len(toks)}")
    return _ModularExprParser(toks, mod).parse()


def _bfs_reachable(
    grid: list[list[int]],
    source: tuple[int, int],
    stop_at: tuple[int, int] | None = None,
) -> dict[tuple[int, int], tuple[int, int] | None]:
    """Run deterministic 4-neighbor BFS from `source`, avoiding obstacle cells (`2`)."""
    height = len(grid)
    width = len(grid[0])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {source: None}
    queue: deque[tuple[int, int]] = deque([source])
    directions = ((-1, 0), (0, 1), (1, 0), (0, -1))

    while queue:
        r, c = queue.popleft()
        if stop_at is not None and (r, c) == stop_at:
            continue
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width:
                if (nr, nc) not in parent and grid[nr][nc] != 2:
                    parent[(nr, nc)] = (r, c)
                    queue.append((nr, nc))
    return parent


def simulate_grid_transform(grid_in: Any, regime: str) -> list[list[int]]:
    """Deterministic rule simulator & BFS solver for all 4 Benchmark F regimes."""
    grid = _normalize_grid(grid_in)
    if grid is None:
        raise ValueError("grid_in must be a non-empty 2D grid or square 1D sequence.")

    valid_regimes = {"local", "position", "global", "combined"}
    if regime not in valid_regimes:
        raise ValueError(f"Unknown grid regime {regime!r}; expected one of {sorted(valid_regimes)}")

    height = len(grid)
    width = len(grid[0])
    sources = [(r, c) for r in range(height) for c in range(width) if grid[r][c] == 1]
    targets = [(r, c) for r in range(height) for c in range(width) if grid[r][c] == 3]
    if len(sources) != 1 or len(targets) != 1:
        raise ValueError("grid_in must contain exactly one source (1) and one target (3).")

    src = sources[0]
    tgt = targets[0]
    dirs4 = ((-1, 0), (0, 1), (1, 0), (0, -1))
    out = [[0 for _ in range(width)] for _ in range(height)]

    if regime == "local":
        for r in range(height):
            for c in range(width):
                cell = grid[r][c]
                if cell in (1, 2, 3):
                    out[r][c] = cell
                    continue
                adj_terminal = False
                obs_neighbors = 0
                for dr, dc in dirs4:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < height and 0 <= nc < width:
                        nb = grid[nr][nc]
                        if nb in (1, 3):
                            adj_terminal = True
                        elif nb == 2:
                            obs_neighbors += 1
                if adj_terminal:
                    out[r][c] = 4
                elif obs_neighbors >= 2:
                    out[r][c] = 1
                else:
                    out[r][c] = 0
        return out

    if regime == "position":
        for r in range(height):
            for c in range(width):
                cell = grid[r][c]
                if cell in (1, 2, 3):
                    out[r][c] = cell
                    continue
                border_dist = min(r, c, height - 1 - r, width - 1 - c)
                src_dist = abs(r - src[0]) + abs(c - src[1])
                if border_dist == 0:
                    out[r][c] = 4
                elif (r + c) % 2 == src_dist % 2:
                    out[r][c] = 1
                else:
                    out[r][c] = 0
        return out

    if regime == "global":
        parent = _bfs_reachable(grid, src)
        tgt_reachable = tgt in parent
        for r in range(height):
            for c in range(width):
                cell = grid[r][c]
                if cell in (1, 2, 3):
                    out[r][c] = cell
                elif (r, c) in parent:
                    out[r][c] = 4 if tgt_reachable else 1
                else:
                    out[r][c] = 0
        return out

    # regime == "combined": multi-hop BFS shortest path around obstacles
    parent = _bfs_reachable(grid, src, stop_at=tgt)
    for r in range(height):
        for c in range(width):
            if grid[r][c] == 2:
                out[r][c] = 2
            elif (r, c) in parent:
                out[r][c] = 4

    if tgt in parent:
        curr: tuple[int, int] | None = parent[tgt]
        while curr is not None:
            pr, pc = curr
            out[pr][pc] = 1
            curr = parent[curr]
    out[tgt[0]][tgt[1]] = 3
    return out


def verify_grid_transform(grid_in: Any, regime: str, grid_out: Any) -> bool:
    """Verify Benchmark F: check `grid_out` matches the deterministic `regime` transform."""
    norm_in = _normalize_grid(grid_in)
    norm_out = _normalize_grid(grid_out)
    if norm_in is None or norm_out is None:
        return False
    if len(norm_in) != len(norm_out) or len(norm_in[0]) != len(norm_out[0]):
        return False
    try:
        expected = simulate_grid_transform(norm_in, regime)
    except ValueError:
        return False
    return norm_out == expected


def _verify_ood_length_gen(inputs: list[int], targets: list[int], mask: list[float] | None) -> bool:
    """Verify joint mod-5 running sum and Dyck-2 depth parity semantics."""
    if not inputs or len(inputs) != len(targets):
        return False
    stack: list[int] = []
    running_sum = 0
    for idx, (tok, tgt) in enumerate(zip(inputs, targets)):
        if mask is not None and mask[idx] <= 0.0:
            continue
        if 0 <= tok <= 4:
            running_sum = (running_sum + tok) % 5
        elif tok == 5:
            stack.append(6)
        elif tok == 7:
            stack.append(8)
        elif tok in (6, 8):
            if not stack or stack.pop() != tok:
                return False
        else:
            return False
        if tgt != running_sum + 5 * (len(stack) % 2):
            return False
    return len(stack) == 0


def _verify_modular_tabular(sample_dict: Mapping[str, Any]) -> bool:
    """Verify 2-arg tabular modular arithmetic sample `(a op b) mod 13`."""
    raw_inp = sample_dict["inputs"]
    if hasattr(raw_inp, "detach"):
        vals = raw_inp.detach().cpu().tolist()
    elif hasattr(raw_inp, "tolist"):
        vals = raw_inp.tolist()
    else:
        vals = list(raw_inp)
    if isinstance(vals[0], (list, tuple)):
        vals = vals[0]
    if len(vals) != 3:
        return False
    a = round(float(vals[0]) * 12.0)
    b = round(float(vals[1]) * 12.0)
    op = round(float(vals[2]) * 2.0)
    if op == 0:
        expected = (a + b) % 13
    elif op == 1:
        expected = (a - b) % 13
    elif op == 2:
        expected = (a * b) % 13
    else:
        return False
    return _to_int_scalar(sample_dict["targets"]) == expected


def verify_sample(task_name: str, sample_dict: Mapping[str, Any]) -> bool:
    """Dispatch independent reference verification for a single dataset sample."""
    length = int(sample_dict.get("length", len(sample_dict["inputs"])))
    tmask = (
        _to_float_list(sample_dict["target_mask"])[:length]
        if "target_mask" in sample_dict
        and task_name not in ("balanced_parens", "modular_arithmetic", "modular_arithmetic_tabular")
        else None
    )

    if task_name == "parity_cumulative":
        inp = _to_int_list(sample_dict["inputs"])[:length]
        tgt = _to_int_list(sample_dict["targets"])[:length]
        return verify_cumulative_parity(inp, tgt, mask=tmask)

    if task_name == "balanced_parens":
        inp = _to_int_list(sample_dict["inputs"])[:length]
        is_valid, _ = verify_dyck2(inp)
        return (1 if is_valid else 0) == _to_int_scalar(sample_dict["targets"])

    if task_name == "sorting":
        inp = _to_int_list(sample_dict["inputs"])[:length]
        tgt = _to_int_list(sample_dict["targets"])[:length]
        return verify_sorting(inp, tgt, mask=tmask)

    if task_name == "sequence_copy_reverse":
        inp = _to_int_list(sample_dict["inputs"])[:length]
        tgt = _to_int_list(sample_dict["targets"])[:length]
        return verify_copy_reverse(inp, tgt, target_mask=tmask)

    if task_name == "modular_arithmetic":
        inp = _to_int_list(sample_dict["inputs"])[:length]
        try:
            expected = verify_modular_expr(inp, mod=13)
        except ValueError:
            return False
        return expected == _to_int_scalar(sample_dict["targets"])

    if task_name == "modular_arithmetic_tabular":
        return _verify_modular_tabular(sample_dict)

    if task_name == "grid_symbolic":
        inp = _to_int_list(sample_dict["inputs"])[:length]
        tgt = _to_int_list(sample_dict["targets"])[:length]
        grid_shape = sample_dict.get("grid_shape")
        if grid_shape is not None:
            h, w = int(grid_shape[0]), int(grid_shape[1])
            if len(inp) != h * w or len(tgt) != h * w:
                return False
            grid_in = [inp[r * w : (r + 1) * w] for r in range(h)]
            grid_out = [tgt[r * w : (r + 1) * w] for r in range(h)]
        else:
            grid_in = inp
            grid_out = tgt
        regime = str(sample_dict.get("regime", "combined"))
        return verify_grid_transform(grid_in, regime, grid_out)

    if task_name == "ood_length_gen":
        inp = _to_int_list(sample_dict["inputs"])[:length]
        tgt = _to_int_list(sample_dict["targets"])[:length]
        return _verify_ood_length_gen(inp, tgt, tmask)

    raise KeyError(f"No reference verifier registered for task {task_name!r}")


def verify_dataset(dataset: Any) -> tuple[int, int]:
    """Verify every sample in a dataset, returning `(num_passed, total_count)`."""
    spec = getattr(dataset, "spec", None)
    default_task = spec.name if spec is not None else None
    passed = 0
    total = 0
    for sample in dataset:
        task_name = str(sample.get("task_name", default_task))
        if verify_sample(task_name, sample):
            passed += 1
        total += 1
    return passed, total
