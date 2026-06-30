# AL-2002 Artificial Intelligence
# Module 2: Sudoku Puzzle Solver (CSP)
# Algorithms: AC-3 (Arc Consistency) + Backtracking with MRV heuristic

import tkinter as tk
from tkinter import messagebox
import time
import copy
from collections import deque


# Puzzle dataset — 0 = empty cell

PUZZLES = {
    "Easy": [
        # Easy Puzzle 1 
        [
            [0, 7, 0, 3, 5, 0, 8, 0, 0],
            [0, 3, 8, 7, 1, 4, 0, 6, 9],
            [6, 4, 5, 0, 0, 0, 7, 1, 3],
            [5, 8, 0, 1, 0, 0, 4, 0, 0],
            [0, 0, 2, 0, 0, 9, 3, 0, 7],
            [3, 9, 0, 4, 7, 8, 2, 5, 1],
            [9, 5, 0, 2, 4, 1, 0, 0, 0],
            [0, 6, 0, 8, 9, 5, 1, 0, 2],
            [8, 2, 1, 6, 3, 7, 0, 0, 5],
        ],
        # Easy Puzzle 2 
        [
            [0, 7, 1, 0, 8, 0, 0, 3, 0],
            [3, 0, 9, 6, 5, 7, 0, 1, 0],
            [0, 0, 2, 0, 1, 9, 6, 8, 0],
            [0, 6, 0, 2, 3, 5, 8, 0, 1],
            [0, 2, 3, 0, 9, 0, 7, 5, 0],
            [1, 0, 8, 0, 0, 6, 3, 9, 2],
            [8, 1, 6, 0, 0, 3, 0, 2, 5],
            [7, 3, 5, 0, 0, 4, 9, 0, 0],
            [2, 9, 4, 5, 0, 8, 1, 7, 3],
        ],
        # Easy Puzzle 3 
        [
            [7, 6, 1, 9, 3, 4, 0, 0, 2],
            [5, 0, 0, 8, 2, 1, 0, 6, 0],
            [0, 0, 2, 6, 7, 0, 0, 1, 4],
            [0, 1, 0, 3, 0, 6, 0, 0, 0],
            [9, 3, 0, 0, 0, 7, 0, 8, 5],
            [0, 5, 7, 2, 8, 9, 0, 3, 0],
            [0, 2, 9, 5, 0, 8, 4, 0, 0],
            [0, 0, 5, 7, 9, 3, 0, 2, 6],
            [6, 7, 3, 4, 0, 2, 0, 9, 0],
        ],
        # Easy Puzzle 4 
        [
            [1, 0, 0, 0, 0, 0, 3, 5, 6],
            [9, 0, 0, 4, 3, 5, 1, 2, 0],
            [0, 0, 0, 1, 2, 0, 0, 0, 4],
            [8, 2, 7, 3, 6, 0, 0, 0, 1],
            [0, 0, 1, 0, 5, 0, 0, 6, 0],
            [0, 3, 6, 0, 1, 9, 8, 4, 0],
            [0, 5, 4, 2, 9, 3, 6, 0, 8],
            [0, 0, 9, 6, 8, 7, 4, 3, 0],
            [6, 8, 3, 5, 4, 0, 2, 7, 9],
        ],
    ],

    "Medium": [
        # Medium Puzzle 1 
        [
            [2, 7, 3, 0, 0, 0, 0, 8, 5],
            [0, 0, 1, 8, 0, 0, 0, 7, 0],
            [5, 0, 0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 8, 9, 0, 4, 0],
            [0, 0, 8, 0, 6, 5, 0, 3, 7],
            [4, 0, 7, 0, 0, 2, 8, 5, 0],
            [3, 5, 0, 1, 7, 0, 0, 2, 4],
            [0, 0, 0, 0, 0, 0, 7, 1, 0],
            [7, 0, 0, 9, 0, 3, 0, 6, 8],
        ],
        # Medium Puzzle 2 
        [
            [3, 5, 6, 0, 8, 0, 9, 0, 1],
            [2, 0, 0, 1, 0, 3, 7, 5, 6],
            [9, 1, 7, 0, 0, 0, 0, 0, 8],
            [4, 8, 0, 6, 0, 0, 3, 0, 0],
            [0, 0, 0, 8, 3, 0, 1, 0, 0],
            [0, 3, 0, 0, 0, 2, 6, 8, 5],
            [5, 6, 4, 0, 0, 9, 8, 1, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 4, 0, 0, 0, 0, 7],
        ],
        # Medium Puzzle 3 
        [
            [9, 6, 2, 0, 4, 0, 0, 7, 0],
            [7, 0, 0, 1, 0, 0, 0, 2, 0],
            [3, 5, 1, 8, 0, 2, 9, 6, 4],
            [0, 0, 3, 7, 8, 4, 0, 1, 0],
            [8, 1, 0, 0, 0, 6, 0, 0, 7],
            [0, 0, 7, 0, 0, 5, 0, 8, 2],
            [0, 0, 0, 9, 0, 0, 0, 4, 0],
            [4, 0, 0, 0, 0, 0, 0, 0, 5],
            [0, 7, 5, 0, 0, 0, 0, 0, 0],
        ],
        # Medium Puzzle 4
        [
            [5, 0, 0, 0, 0, 0, 7, 8, 0],
            [0, 0, 0, 8, 0, 0, 0, 1, 0],
            [0, 3, 7, 0, 1, 0, 9, 0, 0],
            [0, 0, 0, 1, 0, 0, 6, 0, 8],
            [9, 8, 0, 3, 2, 6, 0, 0, 0],
            [0, 0, 3, 0, 0, 0, 0, 9, 0],
            [3, 0, 0, 0, 6, 4, 0, 5, 9],
            [0, 7, 9, 2, 5, 0, 3, 4, 0],
            [6, 0, 4, 9, 3, 0, 0, 2, 0],
        ],
    ],

    "Hard": [
        # Hard Puzzle 1 
        [
            [7, 0, 0, 0, 0, 5, 0, 0, 0],
            [0, 0, 0, 1, 0, 4, 6, 5, 0],
            [0, 0, 0, 0, 6, 0, 3, 0, 1],
            [3, 0, 6, 4, 0, 0, 0, 0, 0],
            [0, 0, 4, 8, 0, 0, 1, 0, 9],
            [9, 0, 0, 0, 7, 0, 4, 6, 0],
            [0, 0, 0, 0, 3, 0, 0, 0, 2],
            [5, 0, 0, 0, 0, 0, 9, 0, 0],
            [0, 0, 8, 0, 4, 0, 5, 0, 0],
        ],
        # Hard Puzzle 2
        [
            [0, 0, 0, 6, 0, 0, 4, 0, 0],
            [7, 0, 0, 0, 0, 3, 6, 0, 0],
            [0, 0, 0, 0, 9, 1, 0, 8, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 5, 0, 1, 8, 0, 0, 0, 3],
            [0, 0, 0, 3, 0, 6, 0, 4, 5],
            [0, 4, 0, 2, 0, 0, 0, 6, 0],
            [9, 0, 3, 0, 0, 0, 0, 0, 0],
            [0, 2, 0, 0, 0, 0, 1, 0, 0],
        ],
        # Hard Puzzle 3
        [
            [8, 0, 0, 0, 0, 0, 0, 0, 3],
            [0, 0, 3, 0, 0, 4, 7, 0, 0],
            [0, 0, 2, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 5, 8, 0, 9, 7, 0],
            [3, 0, 0, 0, 0, 0, 8, 5, 1],
            [0, 0, 5, 0, 0, 0, 0, 0, 4],
            [9, 0, 0, 0, 0, 7, 0, 0, 0],
            [0, 0, 0, 4, 0, 6, 2, 0, 0],
            [0, 0, 0, 8, 0, 0, 6, 4, 9],
        ],
        # Hard Puzzle 4 
        [
            [8, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 3, 6, 0, 0, 0, 0, 0],
            [0, 7, 0, 0, 9, 0, 2, 0, 0],
            [0, 5, 0, 0, 0, 7, 0, 0, 0],
            [0, 0, 0, 0, 4, 5, 7, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 3, 0],
            [0, 0, 1, 0, 0, 0, 0, 6, 8],
            [0, 0, 8, 5, 0, 0, 0, 1, 0],
            [0, 9, 0, 0, 0, 0, 4, 0, 0],
        ],
    ],
}

# CSP helper functions

def get_peers(row, col):
    # Returns all cells in the same row, column, or 3x3 box
    peers = set()

    # Same row
    for c in range(9):
        if c != col:
            peers.add((row, c))

    # Same column
    for r in range(9):
        if r != row:
            peers.add((r, col))

    # Same 3x3 box
    box_row_start = (row // 3) * 3
    box_col_start = (col // 3) * 3
    for r in range(box_row_start, box_row_start + 3):
        for c in range(box_col_start, box_col_start + 3):
            if (r, c) != (row, col):
                peers.add((r, c))

    return peers


def build_domains(board):
    # Singleton domain for pre-filled cells, {1..9} for empty ones
    domains = {}
    for r in range(9):
        for c in range(9):
            if board[r][c] != 0:
                domains[(r, c)] = {board[r][c]}
            else:
                domains[(r, c)] = set(range(1, 10))
    return domains


def is_consistent(board, row, col, value):
    # Returns True if placing value at (row, col) doesn't break any constraint
    # Check row
    if value in board[row]:
        return False

    # Check column
    if value in [board[r][col] for r in range(9)]:
        return False

    # Check 3x3 box
    box_r = (row // 3) * 3
    box_c = (col // 3) * 3
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            if board[r][c] == value:
                return False

    return True

# AC-3 Algorithm

def revise(domains, xi, xj):
    # Remove values from xi's domain that have no support in xj's domain
    revised = False
    for x in set(domains[xi]):
        # No value y in Dj that is different from x
        if all(x == y for y in domains[xj]):
            domains[xi].discard(x)
            revised = True
    return revised


def ac3(domains):
    # Propagates arc consistency, returns False if any domain is wiped out
    # Initialise queue with every arc (Xi, Xj) for each pair of peers
    queue = deque()
    for r in range(9):
        for c in range(9):
            for peer in get_peers(r, c):
                queue.append(((r, c), peer))

    while queue:
        xi, xj = queue.popleft()
        if revise(domains, xi, xj):
            if len(domains[xi]) == 0:
                return False   # domain wiped out
            for xk in get_peers(xi[0], xi[1]):
                if xk != xj:
                    queue.append((xk, xi))

    return True


def solve_ac3(board):
    # Run AC-3 first; fall back to backtracking if needed
    domains = build_domains(board)

    # Run AC-3 to reduce domains
    if not ac3(domains):
        return None

    # if all domains are singletons AC-3 fully solved it
    if all(len(d) == 1 for d in domains.values()):
        solved = [[0] * 9 for _ in range(9)]
        for (r, c), d in domains.items():
            solved[r][c] = next(iter(d))
        return solved

    # Otherwise, fall back to backtracking on reduced domains
    return _ac3_backtrack(domains)


def _ac3_backtrack(domains):
    # MRV: pick the unassigned cell with fewest remaining values
    unassigned = [(r, c) for (r, c), d in domains.items() if len(d) > 1]
    if not unassigned:
        result = [[0] * 9 for _ in range(9)]
        for (r, c), d in domains.items():
            result[r][c] = next(iter(d))
        return result

    cell = min(unassigned, key=lambda x: len(domains[x]))

    for value in sorted(domains[cell]):
        new_domains = copy.deepcopy(domains)
        new_domains[cell] = {value}
        if ac3(new_domains):
            result = _ac3_backtrack(new_domains)
            if result is not None:
                return result

    return None


# Backtracking Search

def solve_backtracking(board):
    board_copy = copy.deepcopy(board)
    if _backtrack(board_copy):
        return board_copy
    return None


def _select_unassigned_variable(board):
    # Returns the first empty cell (value == 0)
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                return (r, c)
    return None


def _backtrack(board):
    cell = _select_unassigned_variable(board)
    if cell is None:
        return True

    row, col = cell
    for value in range(1, 10):
        if is_consistent(board, row, col, value):
            board[row][col] = value
            if _backtrack(board):
                return True
            board[row][col] = 0

    return False


# Tkinter GUI

class SudokuApp:

    BG_COLOUR         = "#f5f5f0"
    GRID_BG           = "#ffffff"
    ORIGINAL_FG       = "#1a1a2e"
    SOLVED_FG         = "#c0392b"
    HINT_FG           = "#2980b9"
    SELECTED_BG       = "#d6eaf8"
    THICK_LINE_COLOUR = "#2c3e50"
    THIN_LINE_COLOUR  = "#95a5a6"
    BUTTON_BG         = "#2c3e50"
    BUTTON_FG         = "#ffffff"
    HINT_BTN_BG       = "#27ae60"
    SOLVE_BTN_BG      = "#2980b9"
    RESET_BTN_BG      = "#7f8c8d"

    CELL_SIZE    = 54
    GRID_PADDING = 8

    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku")
        self.root.configure(bg=self.BG_COLOUR)
        self.root.resizable(False, False)

        self.selected_level  = tk.StringVar(value="Easy")
        self.selected_puzzle = tk.IntVar(value=1)
        self.selected_algo   = tk.StringVar(value="AC-3")

        self.current_board  = None
        self.original_board = None
        self.solution_board = None

        self.cells    = [[None for _ in range(9)] for _ in range(9)]
        self.prefilled = [[False] * 9 for _ in range(9)]

        self._build_menu()
        self._build_layout()
        self._load_puzzle()

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        level_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Level", menu=level_menu)
        for level in ["Easy", "Medium", "Hard"]:
            level_menu.add_radiobutton(
                label=level,
                variable=self.selected_level,
                value=level,
                command=self._on_level_change,
            )

    def _build_layout(self):
        main_frame = tk.Frame(self.root, bg=self.BG_COLOUR, padx=12, pady=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        grid_frame = tk.Frame(main_frame, bg=self.BG_COLOUR)
        grid_frame.pack(side=tk.LEFT, padx=(0, 12))
        self._build_grid(grid_frame)

        self.time_label = tk.Label(
            grid_frame, text="Time:",
            font=("Courier New", 10), bg=self.BG_COLOUR, fg="#555555", anchor="w",
        )
        self.time_label.pack(fill=tk.X, pady=(6, 0))

        ctrl_frame = tk.Frame(main_frame, bg=self.BG_COLOUR)
        ctrl_frame.pack(side=tk.LEFT, anchor=tk.N, pady=20)
        self._build_controls(ctrl_frame)

    def _build_grid(self, parent):
        total = self.CELL_SIZE * 9 + self.GRID_PADDING * 2
        self.canvas = tk.Canvas(
            parent,
            width=total,
            height=total,
            bg=self.GRID_BG,
            highlightthickness=2,
            highlightbackground=self.THICK_LINE_COLOUR,
        )
        self.canvas.pack()

        p  = self.GRID_PADDING
        cs = self.CELL_SIZE

        for i in range(10):
            x      = p + i * cs
            y      = p + i * cs
            width  = 3 if i % 3 == 0 else 1
            colour = self.THICK_LINE_COLOUR if i % 3 == 0 else self.THIN_LINE_COLOUR
            self.canvas.create_line(x, p, x, p + 9 * cs, width=width, fill=colour)
            self.canvas.create_line(p, y, p + 9 * cs, y, width=width, fill=colour)

        for r in range(9):
            for c in range(9):
                x_center = p + c * cs + cs // 2
                y_center = p + r * cs + cs // 2
                var   = tk.StringVar()
                entry = tk.Entry(
                    self.canvas, textvariable=var, width=2,
                    font=("Courier New", 18, "bold"), justify="center",
                    bd=0, relief=tk.FLAT, bg=self.GRID_BG, fg=self.ORIGINAL_FG,
                    highlightthickness=0, insertbackground=self.ORIGINAL_FG,
                )
                entry.var = var
                self.canvas.create_window(x_center, y_center, window=entry, width=cs - 4, height=cs - 4)
                self.cells[r][c] = entry
                vcmd = (self.root.register(lambda s: len(s) <= 1 and (s == "" or s.isdigit())), "%P")
                entry.config(validate="key", validatecommand=vcmd)

    def _build_controls(self, parent):
        btn_cfg = dict(
            font=("Courier New", 11, "bold"), fg=self.BUTTON_FG,
            relief=tk.FLAT, cursor="hand2", padx=10, pady=6, width=14,
        )
        tk.Button(parent, text="Reset",  bg=self.RESET_BTN_BG, command=self._on_reset, **btn_cfg).pack(pady=(0, 10))
        tk.Button(parent, text="Solve",  bg=self.SOLVE_BTN_BG, command=self._on_solve, **btn_cfg).pack(pady=(0, 10))
        tk.Button(parent, text="Hint",   bg=self.HINT_BTN_BG,  command=self._on_hint,  **btn_cfg).pack(pady=(0, 20))

        tk.Label(parent, text="Algorithms:", font=("Courier New", 10, "bold"),
                 bg=self.BG_COLOUR, fg="#2c3e50", anchor="w").pack(fill=tk.X)
        for algo in ["AC-3", "Backtracking"]:
            tk.Radiobutton(parent, text=f"  {algo}", variable=self.selected_algo, value=algo,
                           font=("Courier New", 10), bg=self.BG_COLOUR, fg="#2c3e50",
                           selectcolor=self.BG_COLOUR, anchor="w").pack(fill=tk.X)

        tk.Label(parent, text="\nChoose Puzzle:", font=("Courier New", 10, "bold"),
                 bg=self.BG_COLOUR, fg="#2c3e50", anchor="w").pack(fill=tk.X)
        for i in range(1, 5):
            tk.Radiobutton(parent, text=f"  Puzzle {i}", variable=self.selected_puzzle, value=i,
                           font=("Courier New", 10), bg=self.BG_COLOUR, fg="#2c3e50",
                           selectcolor=self.BG_COLOUR, anchor="w",
                           command=self._on_puzzle_change).pack(fill=tk.X)

    def _load_puzzle(self):
        level = self.selected_level.get()
        index = self.selected_puzzle.get() - 1
        board = PUZZLES[level][index]

        self.original_board = copy.deepcopy(board)
        self.current_board  = copy.deepcopy(board)
        self.solution_board = None
        self.time_label.config(text="Time:")

        for r in range(9):
            for c in range(9):
                entry = self.cells[r][c]
                val   = board[r][c]
                entry.config(state=tk.NORMAL, fg=self.ORIGINAL_FG, bg=self.GRID_BG)
                entry.var.set("" if val == 0 else str(val))
                if val != 0:
                    self.prefilled[r][c] = True
                    entry.config(state="disabled", disabledforeground=self.ORIGINAL_FG,
                                 disabledbackground=self.GRID_BG)
                else:
                    self.prefilled[r][c] = False

    def _display_solution(self, solution, hint_cell=None):
        for r in range(9):
            for c in range(9):
                if not self.prefilled[r][c] and solution[r][c] != 0:
                    entry  = self.cells[r][c]
                    colour = self.HINT_FG if hint_cell and (r, c) == hint_cell else self.SOLVED_FG
                    entry.config(state=tk.NORMAL)
                    entry.var.set(str(solution[r][c]))
                    entry.config(fg=colour, state="disabled",
                                 disabledforeground=colour, disabledbackground=self.GRID_BG)

    def _on_level_change(self):
        self.selected_puzzle.set(1)
        self._load_puzzle()

    def _on_puzzle_change(self):
        self._load_puzzle()

    def _on_reset(self):
        self._load_puzzle()

    def _on_solve(self):
        board = self._read_board()
        if board is None:
            return
        algo  = self.selected_algo.get()
        start = time.perf_counter()
        solution = solve_ac3(board) if algo == "AC-3" else solve_backtracking(board)
        elapsed  = time.perf_counter() - start
        if solution is None:
            messagebox.showerror("No Solution", "The puzzle has no valid solution.")
            return
        self.solution_board = solution
        self._display_solution(solution)
        self.time_label.config(text=f"Time: {elapsed:.4f} seconds")

    def _on_hint(self):
        if self.solution_board is None:
            board = self._read_board()
            if board is None:
                return
            algo     = self.selected_algo.get()
            solution = solve_ac3(board) if algo == "AC-3" else solve_backtracking(board)
            if solution is None:
                messagebox.showerror("No Solution", "Cannot provide a hint: puzzle has no valid solution.")
                return
            self.solution_board = solution

        for r in range(9):
            for c in range(9):
                if not self.prefilled[r][c] and self.cells[r][c].var.get() in ("", "0"):
                    entry = self.cells[r][c]
                    entry.config(state=tk.NORMAL)
                    entry.var.set(str(self.solution_board[r][c]))
                    entry.config(fg=self.HINT_FG, state="disabled",
                                 disabledforeground=self.HINT_FG,
                                 disabledbackground=self.GRID_BG)
                    return

        messagebox.showinfo("Hint", "All cells are already filled!")

    def _read_board(self):
        board = []
        for r in range(9):
            row = []
            for c in range(9):
                val = self.cells[r][c].var.get().strip()
                if val == "" or val == "0":
                    row.append(0)
                elif val.isdigit() and 1 <= int(val) <= 9:
                    row.append(int(val))
                else:
                    messagebox.showwarning(
                        "Invalid Input",
                        f"Cell ({r+1}, {c+1}) contains an invalid value '{val}'.\n"
                        "Please enter digits 1-9 only.",
                    )
                    return None
            board.append(row)
        return board


if __name__ == "__main__":
    root = tk.Tk()
    app  = SudokuApp(root)
    root.mainloop()