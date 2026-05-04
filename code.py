import heapq
import matplotlib.pyplot as plt
import numpy as np
import time
from collections import deque
import random

ROWS, COLS = 20, 20
start = (0, 0)
goal = (19, 19)

dirs = [(-1,0),(1,0),(0,-1),(0,1)]

# ---------------- GRID GENERATION (GUARANTEED PATH) ----------------
def generate_grid():
    while True:
        grid = np.random.randint(1, 6, size=(ROWS, COLS))

        # fewer obstacles (controlled)
        for _ in range(40):
            x, y = np.random.randint(0, ROWS), np.random.randint(0, COLS)
            grid[x][y] = -1

        grid[start] = 1
        grid[goal] = 1

        # check if path exists using BFS
        if bfs_check(grid):
            return grid

def bfs_check(grid):
    q = deque([start])
    visited = set([start])

    while q:
        x, y = q.popleft()
        if (x, y) == goal:
            return True

        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if (0 <= nx < ROWS and 0 <= ny < COLS and
                grid[nx][ny] != -1 and (nx, ny) not in visited):
                visited.add((nx, ny))
                q.append((nx, ny))
    return False

grid = generate_grid()

def valid(x, y):
    return 0 <= x < ROWS and 0 <= y < COLS and grid[x][y] != -1

# ---------------- HEURISTIC ----------------
def h(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

# ---------------- PATH RECONSTRUCTION ----------------
def reconstruct(parent):
    node = goal
    path = []
    while node in parent:
        path.append(node)
        node = parent[node]
    path.append(start)
    return path[::-1]

# ---------------- BFS ----------------
def bfs():
    q = deque([start])
    visited = set([start])
    parent = {}

    while q:
        x, y = q.popleft()
        if (x, y) == goal:
            break

        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if valid(nx, ny) and (nx, ny) not in visited:
                visited.add((nx, ny))
                parent[(nx, ny)] = (x, y)
                q.append((nx, ny))

    return reconstruct(parent), visited

# ---------------- DIJKSTRA ----------------
def dijkstra():
    pq = [(0, start)]
    dist = {start: 0}
    parent = {}
    visited = set()

    while pq:
        cost, (x, y) = heapq.heappop(pq)

        if (x, y) in visited:
            continue
        visited.add((x, y))

        if (x, y) == goal:
            break

        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if valid(nx, ny):
                new_cost = cost + grid[nx][ny]
                if (nx, ny) not in dist or new_cost < dist[(nx, ny)]:
                    dist[(nx, ny)] = new_cost
                    heapq.heappush(pq, (new_cost, (nx, ny)))
                    parent[(nx, ny)] = (x, y)

    return reconstruct(parent), visited

# ---------------- A* ----------------
def astar():
    pq = [(0, start)]
    g = {start: 0}
    parent = {}
    visited = set()

    while pq:
        f, (x, y) = heapq.heappop(pq)

        if (x, y) in visited:
            continue
        visited.add((x, y))

        if (x, y) == goal:
            break

        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if valid(nx, ny):
                new_g = g[(x, y)] + grid[nx][ny]
                if (nx, ny) not in g or new_g < g[(nx, ny)]:
                    g[(nx, ny)] = new_g
                    f = new_g + h((nx, ny), goal)
                    heapq.heappush(pq, (f, (nx, ny)))
                    parent[(nx, ny)] = (x, y)

    return reconstruct(parent), visited

# ---------------- CLEAN VISUALIZATION ----------------
def plot(grid, path, visited, title):
    vis = np.zeros((ROWS, COLS, 3))

    for i in range(ROWS):
        for j in range(COLS):
            if grid[i][j] == -1:
                vis[i][j] = [0, 0, 0]  # obstacle
            else:
                vis[i][j] = [1, 1, 1]  # free

    for x, y in visited:
        vis[x][y] = [0.6, 0.8, 1]  # explored

    for x, y in path:
        vis[x][y] = [1, 0, 0]  # path

    vis[start] = [0, 1, 0]  # start
    vis[goal] = [1, 1, 0]  # goal

    plt.imshow(vis)
    plt.title(title)
    plt.axis('off')
    plt.show()

# ---------------- RUN ----------------
def run_all():
    results = {}

    for name, algo in [("BFS", bfs), ("Dijkstra", dijkstra), ("A*", astar)]:
        start_time = time.time()
        path, visited = algo()
        end_time = time.time()

        cost = sum(grid[x][y] for x, y in path)

        results[name] = {
            "cost": cost,
            "nodes": len(visited),
            "time": round(end_time - start_time, 5)
        }

        plot(grid, path, visited, name)

    print("\n===== FINAL COMPARISON =====")
    for k, v in results.items():
        print(f"{k}: Cost={v['cost']}, Nodes={v['nodes']}, Time={v['time']}s")

run_all()
