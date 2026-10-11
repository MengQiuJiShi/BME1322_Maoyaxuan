"""协议 v1 的独立 AI：迭代加深 Negamax、Alpha-Beta 和自适应线评价。

作者：Codex
创建日期：2026-09-29
"""

import logging
import math
import random
import time

NAME = "LineSearch-CPU-Frozen"
logger = logging.getLogger(__name__)
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
MATE = 1000000.0
MAX_DEPTH = 6
BRANCH_LIMIT = 14
NEIGHBOR_RADIUS = 2
TIME_FRACTION = 0.85


class SearchTimeout(Exception):
    """内部预算耗尽；调用方保留上一次完整迭代的走法。"""


class _SearchAI:
    """单文件可加载，无本地模块或第三方依赖；每局创建独立实例。"""

    def __init__(self, player_id: int, board_size: int, win_length: int):
        """保存协议参数并预计算几何线段，不保存固定应答。"""
        if type(player_id) is not int or player_id not in (1, 2):
            raise ValueError("player_id must be 1 or 2")
        if (type(board_size) is not int or type(win_length) is not int
                or not 3 <= win_length <= board_size):
            raise ValueError("Expected 3 <= K <= N")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.max_depth = MAX_DEPTH
        self.branch_limit = BRANCH_LIMIT
        self.enable_l3 = True
        self.enable_potential = True
        self.lines = []
        self.members = [[] for _ in range(board_size**2)]
        for row in range(board_size):
            for col in range(board_size):
                for dr, dc in DIRECTIONS:
                    end_r, end_c = row + (win_length - 1)*dr, col + (win_length - 1)*dc
                    if 0 <= end_r < board_size and 0 <= end_c < board_size:
                        line = tuple((row + step*dr)*board_size + col + step*dc
                                     for step in range(win_length))
                        for point in line:
                            self.members[point].append(len(self.lines))
                        self.lines.append(line)
        self.weights = [0.0] + [0.5**(win_length - count)
                               for count in range(1, win_length + 1)]
        self.last_stats = {}


    def get_move(self, board, last_opponent_move, time_limit):
        """按协议返回整数坐标元组；只修改自己的棋盘副本。"""
        start = time.perf_counter()
        if not isinstance(time_limit, (int, float)) or not math.isfinite(time_limit):
            raise ValueError("time_limit must be finite")
        if time_limit <= 0:
            raise ValueError("time_limit must be positive")
        if len(board) != self.board_size or any(len(row) != self.board_size
                                               for row in board):
            raise ValueError("Board shape differs from constructor")
        self.cells = [value for row in board for value in row]
        if any(type(value) is not int or value not in (0, 1, 2)
               for value in self.cells):
            raise ValueError("Board cells must be 0, 1, 2")
        empties = [point for point, value in enumerate(self.cells) if not value]
        if not empties:
            raise ValueError("No legal move on a full board")
        center = (self.board_size - 1) / 2
        best = min(empties, key=lambda point: sum(
            (coordinate - center)**2 for coordinate in divmod(point, self.board_size)
        ))
        self.deadline = start + time_limit * TIME_FRACTION
        self.nodes = 0
        self.completed_depth = 0
        self.counts = [[sum(self.cells[p] == color for p in line)
                        for color in (1, 2)] for line in self.lines]
        # 根局面先完整生成双方图谱，不因立即获胜、候选裁剪或搜索超时而漏枚举。
        empty_bits = sum(1 << point for point in empties)
        masks = {player: self._short_masks(player) for player in (1, 2)}
        self.last_tactics = {
            player: {
                "l1": {divmod(bit.bit_length() - 1, self.board_size)
                       for bit in _bits(_singletons(masks[player]))},
                "l2": {divmod(bit.bit_length() - 1, self.board_size)
                       for bit in _bits(_l2_points(
                           masks[player], masks[3 - player], empty_bits))},
            } for player in (1, 2)
        }
        try:
            if len(empties) != len(self.cells):
                best = self._choose(best)
        except SearchTimeout:
            pass
        self.last_stats = {
            "nodes": self.nodes, "depth": self.completed_depth,
            "elapsed_seconds": time.perf_counter() - start,
        }
        logger.debug("Search completed; N=%d K=%d nodes=%d depth=%d elapsed=%.6f",
                     self.board_size, self.win_length, self.nodes,
                     self.completed_depth, self.last_stats["elapsed_seconds"])
        return divmod(best, self.board_size)


    def _check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout()


    def _wins(self, player):
        result = set()
        for line, counts in zip(self.lines, self.counts):
            if counts[player - 1] == self.win_length - 1 and not counts[2 - player]:
                result.update(point for point in line if not self.cells[point])
        return result


    def _choose(self, fallback):
        self._check_time()
        wins = self._wins(self.player_id)
        if wins:
            return min(wins)
        blocks = self._wins(3 - self.player_id)
        if len(blocks) == 1:
            return next(iter(blocks))
        if len(blocks) > 1:
            return min(blocks)
        ordered = self._ordered(self.player_id)
        best = ordered[0] if ordered else fallback
        # 提前验证 L2/L3；计时失败时仍保留排序后的合法首选点。
        try:
            if self.enable_l3:
                forcing = self._forcing_move(ordered)
                if forcing is not None:
                    return forcing
            for depth in range(1, self.max_depth + 1):
                value, move = self._root(depth, best)
                best = move
                self.completed_depth = depth
                if value >= MATE / 2:
                    break
        except SearchTimeout:
            return best
        return best


    def _put(self, move, player, remove=False):
        self.cells[move] = 0 if remove else player
        for index in self.members[move]:
            self.counts[index][player - 1] += -1 if remove else 1


    def _ordered(self, player):
        self._check_time()
        wins = self._wins(player)
        if wins:
            return sorted(wins)
        blocks = self._wins(3 - player)
        if blocks:
            return sorted(blocks)
        tactical = self._tactical_moves(player)
        if tactical:
            return sorted(tactical,
                          key=lambda move: (-self._priority(move, player), move))
        candidates = set()
        size = self.board_size
        for point, value in enumerate(self.cells):
            if value:
                row, col = divmod(point, size)
                for near_r in range(max(0, row - NEIGHBOR_RADIUS),
                                    min(size, row + NEIGHBOR_RADIUS + 1)):
                    for near_c in range(max(0, col - NEIGHBOR_RADIUS),
                                        min(size, col + NEIGHBOR_RADIUS + 1)):
                        near = near_r*size + near_c
                        if not self.cells[near]:
                            candidates.add(near)
        if not candidates:
            candidates = {p for p, value in enumerate(self.cells) if not value}
        ranked = sorted(candidates,
                        key=lambda move: (-self._priority(move, player), move))
        self._check_time()
        return ranked[:self.branch_limit]


    def _short_masks(self, player):
        """全盘枚举缺一、缺二的无敌子线；相同缺口去重。"""
        masks = set()
        for line, counts in zip(self.lines, self.counts):
            if not counts[2 - player] and self.win_length - 2 <= counts[player - 1]:
                holes = sum(1 << point for point in line if not self.cells[point])
                if holes:
                    masks.add(holes)
        return masks


    def _tactical_moves(self, player):
        """双方 L1 已处理后，先返回己方全部 L2，否则处理敌方 L2。

        防守按落子后的局面重新验证，包含占据后续决胜点和冲四反击。
        None 表示无威胁，空集合表示没有安全应手，不受普通候选上限影响。
        调用前须优先处理双方 L1。
        """
        own = self._short_masks(player)
        enemy = self._short_masks(3 - player)
        forks = _l2_points(own, enemy)
        if forks:
            return {bit.bit_length() - 1 for bit in _bits(forks)}
        if not _l2_points(enemy, own):
            return None
        defenses = set()
        counters = set()
        for point, value in enumerate(self.cells):
            if value:
                continue
            self._check_time()
            move = 1 << point
            own_after = {holes & ~move for holes in own}
            enemy_after = {holes for holes in enemy if not holes & move}
            # 首先实际拆掉威胁；仅当无法拆除时，才尝试靠冲四夺回先手。
            if not _l2_points(enemy_after, set()):
                defenses.add(point)
            elif not _l2_points(enemy_after, own_after):
                counters.add(point)
        return defenses or counters


    def _priority(self, move, player):
        score = 0.0
        upper = (self.win_length + 1) // 2 + 1
        for index in self.members[move]:
            own, enemy = self.counts[index][player - 1], self.counts[index][2 - player]
            if not enemy:
                score += self.weights[own + 1] - self.weights[own]
                level = self.win_length - own
                if self.enable_potential and 4 <= level <= upper:
                    score += 0.5**level
            if not own:
                score += self.weights[enemy + 1] - self.weights[enemy]
                level = self.win_length - enemy + 1
                if self.enable_potential and 4 <= level <= upper:
                    score += 0.5**level
        return score


    def _evaluate(self, player):
        score = 0.0
        for counts in self.counts:
            own, enemy = counts[player - 1], counts[2 - player]
            if not enemy:
                score += self.weights[own]
            if not own:
                score -= self.weights[enemy]
        return math.tanh(score)


    def _root(self, depth, preferred):
        moves = self._ordered(self.player_id)
        if preferred in moves:
            moves.remove(preferred)
            moves.insert(0, preferred)
        best, alpha = moves[0], -math.inf
        for move in moves:
            self._check_time()
            self._put(move, self.player_id)
            try:
                value = -self._search(depth - 1, -math.inf, -alpha,
                                      3 - self.player_id, 1)
            finally:
                self._put(move, self.player_id, remove=True)
            if value > alpha:
                alpha, best = value, move
        return alpha, best


    def _search(self, depth, alpha, beta, player, ply):
        self._check_time()
        self.nodes += 1
        enemy = 3 - player
        if any(counts[enemy - 1] == self.win_length for counts in self.counts):
            return -MATE + ply
        if not any(value == 0 for value in self.cells):
            return 0.0
        if self._wins(player):
            return MATE - ply - 1
        blocks = self._wins(enemy)
        if len(blocks) > 1:
            return -MATE + ply + 2
        tactical = None if blocks else self._tactical_moves(player)
        if tactical == set():
            return -MATE + ply + 4
        if depth <= 0 and not blocks and tactical is None:
            return self._evaluate(player)
        value = -math.inf
        moves = (sorted(blocks) if blocks else sorted(tactical)
                 if tactical else self._ordered(player))
        for move in moves:
            self._put(move, player)
            try:
                child = -self._search(depth - 1, -beta, -alpha, enemy, ply + 1)
            finally:
                self._put(move, player, remove=True)
            value = max(value, child)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value


    def _forcing_move(self, candidates):
        own, enemy = set(), set()
        empties = sum(1 << p for p, value in enumerate(self.cells) if not value)
        for line, counts in zip(self.lines, self.counts):
            holes = sum(1 << p for p in line if not self.cells[p])
            if not counts[2 - self.player_id] and 1 <= holes.bit_count() <= 3:
                own.add(holes)
            if not counts[self.player_id - 1] and 1 <= holes.bit_count() <= 2:
                enemy.add(holes)
        for point in candidates:
            self._check_time()
            move = 1 << point
            after = {holes & ~move for holes in own}
            opposing = {holes for holes in enemy if not holes & move}
            if _singletons(opposing):
                continue
            wins = _singletons(after)
            if wins.bit_count() >= 2:
                return point
            forks = {first: first | (targets if targets.bit_count() == 2 else 0)
                     for first, targets in _pairs(after).items()
                     if targets.bit_count() >= 2}
            if not forks:
                continue
            common = empties & ~move
            for blockers in forks.values():
                common &= blockers
            counters = _pairs(opposing)
            for reply in _bits(wins or (empties & ~move)):
                counter = counters.get(reply, 0)
                if counter.bit_count() >= 2:
                    break
                if counter:
                    if counter not in forks or forks[counter] & reply:
                        break
                elif common & reply:
                    break
            else:
                return point
        return None


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _singletons(masks):
    result = 0
    for mask in masks:
        if mask.bit_count() == 1:
            result |= mask
    return result


def _pairs(masks):
    result = {}
    for mask in masks:
        if mask.bit_count() == 2:
            first = mask & -mask
            second = mask ^ first
            result[first] = result.get(first, 0) | second
            result[second] = result.get(second, 0) | first
    return result


def _l2_points(own, enemy, empties=0):
    """枚举两次己方落子内必胜、且非 L1 的点，考虑敌方立即获胜反击。"""
    wins = _singletons(own)
    enemy_wins = _singletons(enemy)
    result = 0
    if wins.bit_count() >= 2:
        for move in _bits(empties & ~wins):
            if not enemy_wins & ~move:
                result |= move
    for move, targets in _pairs(own).items():
        if move & wins or enemy_wins & ~move:
            continue
        if (targets | wins).bit_count() >= 2:
            result |= move
    return result



def _two_hole_targets(masks: set[int]) -> dict[int, int]:
    targets: dict[int, int] = {}
    for holes in masks:
        if holes.bit_count() == 2:
            first = holes & -holes
            second = holes ^ first
            targets[first] = targets.get(first, 0) | second
            targets[second] = targets.get(second, 0) | first
    return targets


def _survives_all_replies(
    empties: int, own_masks: set[int], enemy_masks: set[int],
) -> bool:
    winning_bits = _singletons(own_masks)
    forks = {
        move: targets for move, targets in _two_hole_targets(own_masks).items()
        if targets.bit_count() >= 2
    }
    if not forks or not empties:
        return False
    # 三个及以上不同后续决胜点，只能通过占据首步点破坏这条双威胁路线。
    blockers = {
        move: move | (targets if targets.bit_count() == 2 else 0)
        for move, targets in forks.items()
    }
    common_blockers = empties
    for blocked_by in blockers.values():
        common_blockers &= blocked_by
    counterattacks = _two_hole_targets(enemy_masks)
    # 已有一个直接决胜点时，除封堵该点外的应手均让攻击方下一手直接获胜。
    replies = winning_bits if winning_bits else empties
    for reply in _bits(replies):
        enemy_wins_next = counterattacks.get(reply, 0)
        if enemy_wins_next.bit_count() >= 2:
            return False
        if enemy_wins_next:
            # 对手的单威胁必须被封堵，封堵点本身还必须制造己方双威胁。
            blocked_by = blockers.get(enemy_wins_next)
            if blocked_by is None or blocked_by & reply:
                return False
        elif common_blockers & reply:
            return False
    return True


def _classify_move(
    move: int, empties: int, own_masks: set[int], enemy_masks: set[int],
) -> int | None:
    if move & _singletons(own_masks):
        return 1
    own_after = {holes & ~move for holes in own_masks}
    enemy_after = {holes for holes in enemy_masks if not holes & move}
    if _singletons(enemy_after):
        return None
    if _singletons(own_after).bit_count() >= 2:
        return 2
    if _survives_all_replies(empties & ~move, own_after, enemy_after):
        return 3
    return None


LM_WEIGHT_BASE = 0.8
LM_SHARE = 0.15
LM_SCALE = 4.0
MC_WEIGHT = 0.15
ROOT_CANDIDATES = 4
CLOSE_SCORE_GAP = 0.10


class GomokuAI(_SearchAI):
    """Frozen standalone CPU AI; runtime search, no opening book."""


    def __init__(self, player_id: int, board_size: int, win_length: int):
        """Initialize per-game search and simulation; no files or native modules."""
        super().__init__(player_id, board_size, win_length)
        self.random = random.Random()
        self.lm_share = LM_SHARE
        self.mc_weight = MC_WEIGHT
        self.enable_mc = True
        self.root_moves = None
        self.root_scores = []
        self.root_gate = "quiet"
        self.l3_checked = 0
        self.rollouts = 0


    def get_move(self, board, last_opponent_move, time_limit):
        """Enumerate all L1/L2 first, search, then compare quiet root candidates."""
        started = time.perf_counter()
        self.root_scores = []
        self.root_moves = None
        self.root_gate = "quiet"
        self.l3_checked = 0
        self.rollouts = 0
        self.rollout_candidates = 0
        move = super().get_move(board, last_opponent_move, time_limit)
        self.deadline = started + time_limit * 0.95
        best = move[0] * self.board_size + move[1]
        if self.enable_mc and self.root_scores and self.root_gate == "quiet":
            best = self._compare_rollouts(best)
        self.last_stats.update(
            elapsed_seconds=time.perf_counter() - started,
            rollout_samples=self.rollouts,
            rollout_candidates=self.rollout_candidates,
            tactical_gate=self.root_gate,
            l3_defenses_checked=self.l3_checked,
        )
        return divmod(best, self.board_size)


    def _evaluate(self, player):
        """Mix line score and top-three Lm potentials, matching frozen features."""
        self._check_time()
        line_score = 0.0
        potentials = [[0.0] * len(self.cells) for _ in (1, 2)]
        upper = (self.win_length + 1) // 2 + 1
        for index, (black, white) in enumerate(self.counts):
            if not white:
                line_score += self.weights[black]
            if not black:
                line_score -= self.weights[white]
            if black and white:
                continue
            for side, own, enemy in ((0, black, white), (1, white, black)):
                build, block = self.win_length - own, self.win_length - enemy + 1
                weight = (LM_WEIGHT_BASE**build
                          if not enemy and 4 <= build <= upper else 0.0)
                if not own and 4 <= block <= upper:
                    weight += LM_WEIGHT_BASE**block
                if weight:
                    for point in self.lines[index]:
                        if not self.cells[point]:
                            potentials[side][point] += weight
        values = [sum(value * weight for value, weight in zip(
            sorted(points, reverse=True)[:3], (1.0, 0.25, 0.125),
        )) for points in potentials]
        lm = math.tanh((values[0] - values[1]) / LM_SCALE)
        score = (1 - self.lm_share) * math.tanh(line_score) + self.lm_share * lm
        return score if player == 1 else -score


    def _compare_rollouts(self, fallback):
        """Use complete playouts only; retain search choice on partial comparison."""
        best_score = self.root_scores[0][0]
        if self.mc_weight == 0 or abs(best_score) >= MATE / 2:
            return fallback
        candidates = [(score, move) for score, move in self.root_scores
                      if score >= best_score - CLOSE_SCORE_GAP][:ROOT_CANDIDATES]
        if len(candidates) < 2:
            return fallback
        self.random.shuffle(candidates)
        results = []
        for index, (score, move) in enumerate(candidates):
            remaining = self.deadline - time.perf_counter()
            budget = min(0.05, remaining / (len(candidates) - index))
            if budget < 0.005:
                return fallback
            total, samples = self._rollout(move, time.perf_counter() + budget)
            self.rollouts += samples
            self.rollout_candidates += 1
            if not samples:
                return fallback
            weight = self.mc_weight * samples / (samples + 32)
            mixed = (1 - weight) * score + weight * total / samples
            results.append((mixed, move))
        return max(results)[1]


    def _rollout(self, move, deadline):
        """Uniform alternating random playouts with incremental last-move wins."""
        initial = self.cells.copy()
        initial[move] = self.player_id
        empties = [point for point, value in enumerate(initial) if not value]
        total = samples = 0
        for _ in range(10000):
            if time.perf_counter() >= deadline:
                break
            cells = initial.copy()
            order = empties.copy()
            self.random.shuffle(order)
            player = 3 - self.player_id
            result = 0
            for point in order:
                if time.perf_counter() >= deadline:
                    return total, samples
                cells[point] = player
                if self._rollout_wins(cells, point, player):
                    result = 1 if player == self.player_id else -1
                    break
                player = 3 - player
            total += result
            samples += 1
        return total, samples


    def _rollout_wins(self, cells, point, player):
        size = self.board_size
        row, col = divmod(point, size)
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (-1, 1):
                near_r, near_c = row + sign * dr, col + sign * dc
                while (0 <= near_r < size and 0 <= near_c < size
                       and cells[near_r * size + near_c] == player):
                    count += 1
                    near_r += sign * dr
                    near_c += sign * dc
            if count >= self.win_length:
                return True
        return False



    def _choose(self, fallback):
        # 根节点战术枚举必须完成；不能因搜索计时异常回退到中心附近的随意空点。
        own, enemy = self.player_id, 3 - self.player_id
        wins, blocks = self._wins(own), self._wins(enemy)
        if wins:
            self.root_gate = 'own_l1'
            return min(wins)
        if blocks:
            self.root_gate = 'enemy_l1'
            return min(blocks)
        own_masks, enemy_masks = self._short_masks(own), self._short_masks(enemy)
        forks = _l2_points(own_masks, enemy_masks)
        if forks:
            self.root_gate = 'own_l2'
            return min(bit.bit_length() - 1 for bit in _bits(forks))
        if _l2_points(enemy_masks, own_masks):
            self.root_gate = 'enemy_l2'
            defenses, counters = [], []
            for point, value in enumerate(self.cells):
                if value:
                    continue
                move = 1 << point
                opposing = {holes for holes in enemy_masks if not holes & move}
                after = {holes & ~move for holes in own_masks}
                if not _l2_points(opposing, set()):
                    defenses.append(point)
                elif not _l2_points(opposing, after):
                    counters.append(point)
            self.root_moves = defenses or counters
            if not self.root_moves:
                self.root_gate = 'unavoidable_l2'
        best = fallback
        if self.root_moves:
            self.root_moves.sort(key=lambda p: (-self._priority(p, own), p))
            best = self.root_moves[0]
        try:
            if not self.root_moves:
                self.root_moves = super()._ordered(own)
                best = self.root_moves[0]
            self._screen_l3()
            best = self.root_moves[0]
            if self.enable_l3:
                forcing = self._forcing_move(self.root_moves)
                if forcing is not None:
                    return forcing
            for depth in range(1, self.max_depth + 1):
                value, move = self._root(depth, best)
                best, self.completed_depth = move, depth
                if value >= MATE / 2:
                    break
        except SearchTimeout:
            pass
        return best


    def _screen_l3(self):
        """在有限预算内验证 L3 防守，只有已完整验证的应手才进入替代列表。"""
        if not self.enable_l3 or self.root_gate == 'unavoidable_l2':
            return
        own, enemy = set(), set()
        empties = sum(1 << p for p, value in enumerate(self.cells) if not value)
        for line, counts in zip(self.lines, self.counts):
            holes = sum(1 << p for p in line if not self.cells[p])
            if 1 <= holes.bit_count() <= 3:
                if not counts[2 - self.player_id]:
                    own.add(holes)
                if not counts[self.player_id - 1]:
                    enemy.add(holes)
        deadline = min(self.deadline, time.perf_counter() + 0.08)

        def threatened(opposing, counter, empty):
            for reply in _bits(empty):
                if time.perf_counter() >= deadline:
                    raise SearchTimeout()
                if _classify_move(reply, empty, opposing, counter) is not None:
                    return True
            return False

        safe = []
        try:
            if not threatened(enemy, {h for h in own if h.bit_count() <= 2}, empties):
                return
            self.root_gate = 'enemy_l3' if self.root_gate == 'quiet' else self.root_gate
            candidates = self.root_moves if self.root_gate == 'enemy_l2' else sorted(
                (p for p, value in enumerate(self.cells) if not value),
                key=lambda p: (-self._priority(p, self.player_id), p))
            for point in candidates:
                move = 1 << point
                opposing = {h for h in enemy if not h & move}
                counter = {h & ~move for h in own if (h & ~move).bit_count() <= 2}
                dangerous = threatened(opposing, counter, empties & ~move)
                self.l3_checked += 1
                if not dangerous:
                    safe.append(point)
        except SearchTimeout:
            pass
        if safe:
            self.root_moves = safe


    def _priority(self, move, player):
        """把 L4..ceil(K/2)+1 的构造/破坏权重调整为 0.8**m。"""
        score = super()._priority(move, player)
        if not self.enable_potential:
            return score
        upper = (self.win_length + 1) // 2 + 1
        for index in self.members[move]:
            own = self.counts[index][player - 1]
            enemy = self.counts[index][2 - player]
            build_level = self.win_length - own
            break_level = self.win_length - enemy + 1
            if not enemy and 4 <= build_level <= upper:
                score += LM_WEIGHT_BASE**build_level - 0.5**build_level
            if not own and 4 <= break_level <= upper:
                score += LM_WEIGHT_BASE**break_level - 0.5**break_level
        return score


    def _root(self, depth, preferred):
        moves = list(self.root_moves)
        if preferred in moves:
            moves.remove(preferred)
            moves.insert(0, preferred)
        scores, alpha = [], -math.inf
        for move in moves:
            self._check_time()
            self._put(move, self.player_id)
            try:
                score = -self._search(depth - 1, -math.inf, -alpha,
                                      3 - self.player_id, 1)
            finally:
                self._put(move, self.player_id, remove=True)
            # 仅超过当前 alpha 的根结果是精确分数，fail-low 的上界不能用于模拟排序。
            if score > alpha:
                scores.append((score, move))
                alpha = score
        self.root_scores = sorted(scores, reverse=True)
        value = max(score for score, _ in scores)
        return value, next(move for score, move in scores if score == value)
