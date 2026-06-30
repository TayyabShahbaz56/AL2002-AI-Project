# AL-2002 Artificial Intelligence
# Module 1: Delivery Pathfinding on a City Grid
# Algorithms: BFS, DFS, UCS, Greedy, A*

import random
import time
import heapq
import matplotlib.pyplot as plt
from collections import deque

GRID_SIZE = 15


def create_grid():
    grid = []
    for i in range(GRID_SIZE):
        row = []
        for j in range(GRID_SIZE):
            r = random.random()
            if r < 0.2:
                row.append(("B", float('inf')))   # Building - blocked
            elif r < 0.4:
                row.append(("T", random.randint(10, 20)))  # Traffic zone
            else:
                row.append(("R", random.randint(1, 5)))    # Road
        grid.append(row)
    return grid


def get_valid_position(grid):
    while True:
        x, y = random.randint(0, 14), random.randint(0, 14)
        if grid[x][y][0] != "B":
            return (x, y)


def get_neighbors(grid, node):
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    neighbors = []
    for dx, dy in directions:
        nx, ny = node[0] + dx, node[1] + dy
        if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
            if grid[nx][ny][0] != "B":
                neighbors.append((nx, ny))
    return neighbors


def calculate_path_cost(grid, path):
    cost = 0
    for node in path[1:]:
        cost += grid[node[0]][node[1]][1]
    return cost


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


# BFS - explores level by level, finds shortest path by number of hops
def bfs(grid, start, goal):
    queue = deque([(start, [start])])
    visited = set([start])
    nodes = 0

    while queue:
        node, path = queue.popleft()
        nodes += 1
        if node == goal:
            return path, calculate_path_cost(grid, path), nodes
        for n in get_neighbors(grid, node):
            if n not in visited:
                visited.add(n)
                queue.append((n, path + [n]))

    return None, float('inf'), nodes


# DFS - goes deep first, not cost-optimal
def dfs(grid, start, goal):
    stack = [(start, [start])]
    visited = set()
    nodes = 0

    while stack:
        node, path = stack.pop()
        nodes += 1
        if node == goal:
            return path, calculate_path_cost(grid, path), nodes
        if node not in visited:
            visited.add(node)
            for n in get_neighbors(grid, node):
                stack.append((n, path + [n]))

    return None, float('inf'), nodes


# UCS - always expands the lowest cost node, guarantees optimal cost
def ucs(grid, start, goal):
    pq = [(0, start, [start])]
    visited = set()
    nodes = 0

    while pq:
        cost, node, path = heapq.heappop(pq)
        nodes += 1
        if node == goal:
            return path, cost, nodes
        if node in visited:
            continue
        visited.add(node)
        for n in get_neighbors(grid, node):
            new_cost = cost + grid[n[0]][n[1]][1]
            heapq.heappush(pq, (new_cost, n, path + [n]))

    return None, float('inf'), nodes


# Greedy - uses heuristic only, fast but not guaranteed optimal
def greedy(grid, start, goal):
    pq = [(0, start, [start])]
    visited = set()
    nodes = 0

    while pq:
        _, node, path = heapq.heappop(pq)
        nodes += 1
        if node == goal:
            return path, calculate_path_cost(grid, path), nodes
        if node in visited:
            continue
        visited.add(node)
        for n in get_neighbors(grid, node):
            h = manhattan(n, goal) + euclidean(n, goal)
            heapq.heappush(pq, (h, n, path + [n]))

    return None, float('inf'), nodes


# A* - combines actual cost g and heuristic h, optimal and efficient
def astar(grid, start, goal):
    pq = [(0, 0, start, [start])]
    visited = set()
    nodes = 0

    while pq:
        f, g, node, path = heapq.heappop(pq)
        nodes += 1
        if node == goal:
            return path, g, nodes
        if node in visited:
            continue
        visited.add(node)
        for n in get_neighbors(grid, node):
            g_new = g + grid[n[0]][n[1]][1]
            h = manhattan(n, goal) + euclidean(n, goal)
            heapq.heappush(pq, (g_new + h, g_new, n, path + [n]))

    return None, float('inf'), nodes


def plot_grid(grid, path, title):
    data = [[0] * GRID_SIZE for _ in range(GRID_SIZE)]
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            if grid[i][j][0] == "B":
                data[i][j] = -1
            elif grid[i][j][0] == "T":
                data[i][j] = 2
            else:
                data[i][j] = 1
    for (x, y) in path:
        data[x][y] = 5
    plt.figure()
    plt.imshow(data)
    plt.title(title)
    plt.colorbar()


def run():
    grid = create_grid()
    current = get_valid_position(grid)
    print("Base Station:", current)

    deliveries = set()
    while len(deliveries) < 5:
        deliveries.add(get_valid_position(grid))
    deliveries = list(deliveries)

    algorithms = {
        "BFS"   : bfs,
        "DFS"   : dfs,
        "UCS"   : ucs,
        "Greedy": greedy,
        "A*"    : astar
    }

    for i, goal in enumerate(deliveries):
        print(f"\n===== DELIVERY {i + 1}: {current} -> {goal} =====")
        results = []

        for name, func in algorithms.items():
            start_time = time.time()
            path, cost, nodes = func(grid, current, goal)
            end_time = time.time()

            if path:
                results.append((name, cost, end_time - start_time, nodes))
                plot_grid(grid, path, f"{name} - Delivery {i + 1}")

        print("\nAlgorithm Comparison:")
        print(f"{'Algo':<10} {'Cost':<10} {'Time (s)':<12} {'Nodes'}")
        print("-" * 45)
        for r in results:
            print(f"{r[0]:<10} {r[1]:<10} {r[2]:<12.5f} {r[3]}")

        current = goal

    plt.show()


if __name__ == "__main__":
    run()
