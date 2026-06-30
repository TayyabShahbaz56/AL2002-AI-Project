# AL-2002 Artificial Intelligence — Semester Project

**Institution:** National University of Computer & Emerging Sciences, Faisalabad-Chiniot Campus  
**Course:** AL-2002 Artificial Intelligence  
**Session:** 2026

---

## Project Structure

```
AL2002_AI_Project/
│
├── module1_pathfinding.py            # Search algorithms on a city grid
├── module2_sudoku_solver.py          # Sudoku solver using CSP (AC-3 + Backtracking)
├── module3_exam_management.py        # Exam management using K-Means clustering
├── module4_perceptron_delta_rule.py  # Perceptron & Delta Rule on Iris dataset
│
├── outputs/
│   ├── seating_plan.csv              # Generated exam seating plan
│   └── exam_management_report.txt   # Full exam management report
│
├── requirements.txt                  # Python dependencies
├── .gitignore
└── README.md
```

---

## Module 1 — Pathfinding on a City Grid

**File:** `module1_pathfinding.py`

Simulates a delivery robot navigating a **15×15 city grid** from a base station through 5 delivery points.

### Grid
| Symbol | Type     | Cost   |
|--------|----------|--------|
| `B`    | Building | ∞ (blocked) |
| `R`    | Road     | 1–5    |
| `T`    | Traffic  | 10–20  |

### Algorithms
| Algorithm | Strategy | Optimal? |
|-----------|----------|----------|
| BFS       | Level-by-level (queue) | Shortest hops |
| DFS       | Deep-first (stack) | No |
| UCS       | Lowest cost first | Yes (cost) |
| Greedy    | Heuristic only (Manhattan + Euclidean) | No |
| A\*       | `f = g + h` (cost + heuristic) | Yes |

### Run
```bash
python module1_pathfinding.py
```

---

## Module 2 — Sudoku Puzzle Solver (CSP)

**File:** `module2_sudoku_solver.py`

Solves Sudoku as a **Constraint Satisfaction Problem** with a Tkinter GUI.

### CSP Model
- **Variables:** 81 cells
- **Domains:** {1–9} for empty cells
- **Constraints:** No duplicates in row, column, or 3×3 box

### Algorithms
| Algorithm | Description |
|-----------|-------------|
| AC-3      | Arc consistency propagation to reduce domains, then MRV backtracking |
| Backtracking | Recursive trial-and-error with constraint checking |

### GUI Features
- Easy / Medium / Hard difficulty (4 puzzles each)
- Solve, Reset, Hint buttons
- Solve time display

### Run
```bash
python module2_sudoku_solver.py
```

> Requires `tkinter` (included with standard Python installation).

---

## Module 3 — Automated Exam Management System

**File:** `module3_exam_management.py`

Uses **K-Means Clustering** to automatically assign ~2400–2500 students to 30 exam rooms and allocate faculty, with full time slot scheduling.

### Pipeline
| Phase | Description |
|-------|-------------|
| 1 | Data generation (students, rooms, faculty) |
| 2 | Preprocessing (LabelEncoder + StandardScaler) |
| 3 | Elbow Method to find optimal K |
| 4 | K-Means clustering (students grouped by domain + batch) |
| 5 | Seating plan (best-fit cluster-to-room assignment) |
| 6 | Time slot management (3 days × 2 slots, conflict detection) |
| 7 | Faculty allocation (by domain expertise) |
| 8 | Report + Visualizations |

### Outputs Generated
| File | Description |
|------|-------------|
| `cluster_visualization.png` | PCA 2D cluster plot |
| `elbow_curve.png` | Inertia vs K elbow curve |
| `room_utilization.png` | Room occupancy heatmap |
| `faculty_distribution.png` | Faculty per domain chart |
| `time_slot_distribution.png` | Students & rooms per exam slot |
| `outputs/seating_plan.csv` | Full seating plan export |
| `outputs/exam_management_report.txt` | Complete system report |

### Run
```bash
python module3_exam_management.py
```

---

## Module 4 — Perceptron & Delta Rule

**File:** `module4_perceptron_delta_rule.py`

Implements two neural learning algorithms **from scratch** on the Iris dataset (binary classification).

### Dataset
- Iris dataset (150 samples, 4 features)
- Converted to binary: class 0 vs classes 1 & 2
- Standardized, 80/20 train-test split

### Algorithms
| Algorithm | Activation | Update Rule |
|-----------|-----------|-------------|
| Perceptron | Step | Error-correction only |
| Delta Rule (Sigmoid) | Sigmoid | Gradient descent every epoch |
| Delta Rule (Tanh) | Tanh | Gradient descent every epoch |

### Learning Rates Tested
`0.001`, `0.01`, `0.1`

### Run
```bash
python module4_perceptron_delta_rule.py
```

---

## Installation

```bash
pip install -r requirements.txt
```

### Dependencies
```
numpy
pandas
scikit-learn
matplotlib
```

> `tkinter` is required for Module 2 and is included with standard Python. No separate install needed.

---

## How to Upload to GitHub

1. Create a new repository on [github.com](https://github.com)
2. Open terminal in this folder and run:

```bash
git init
git add .
git commit -m "Initial commit - AL2002 AI Project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

---

## Authors

| Student ID | Name |
|------------|------|
| f240506    | Tayyab Shahbaz |
| f240549    | Ahmed Abeer |
"# AL2002-AI-Project" 
