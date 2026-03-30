import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import heapq

# 1. 3D 환경 설정 (6x6x6 격자)
GRID_SIZE = 6
grid = np.zeros((GRID_SIZE, GRID_SIZE, GRID_SIZE))

# 탐구 문제에 맞춘 1x1x1 장애물 3개 배치
obstacles = [(1, 1, 1), (3, 2, 3), (4, 4, 2)]
for obs in obstacles:
    grid[obs] = 1

start = (0, 0, 0)
goal = (5, 5, 5)

# 2. 4가지 휴리스틱 함수 정의
def get_heuristic(p1, p2, mode):
    dx, dy, dz = abs(p1[0]-p2[0]), abs(p1[1]-p2[1]), abs(p1[2]-p2[2])
    if mode == 'dijkstra':
        return 0
    elif mode == 'manhattan':
        return dx + dy + dz
    elif mode == 'euclidean':
        return np.sqrt(dx**2 + dy**2 + dz**2)
    elif mode == 'chebyshev':
        return max(dx, dy, dz)
    return 0

# 3. A* 알고리즘 엔진 (3D 26방향 탐색)
def solve_astar(h_mode):
    open_list = []
    heapq.heappush(open_list, (0, start))
    came_from = {}
    g_score = {start: 0}
    nodes_explored = 0
    
    while open_list:
        current_f, current = heapq.heappop(open_list)
        nodes_explored += 1
        
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1], nodes_explored, g_score[goal]

        # 3D 주변 26방향 탐색
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0: continue
                    
                    neighbor = (current[0]+dx, current[1]+dy, current[2]+dz)
                    
                    if 0 <= neighbor[0] < GRID_SIZE and 0 <= neighbor[1] < GRID_SIZE and 0 <= neighbor[2] < GRID_SIZE:
                        if grid[neighbor] == 1: continue
                        
                        # 실제 이동 비용 (유클리드 거리 기반)
                        move_cost = np.sqrt(dx**2 + dy**2 + dz**2)
                        tentative_g = g_score[current] + move_cost
                        
                        if neighbor not in g_score or tentative_g < g_score[neighbor]:
                            came_from[neighbor] = current
                            g_score[neighbor] = tentative_g
                            f_score = tentative_g + get_heuristic(neighbor, goal, h_mode)
                            heapq.heappush(open_list, (f_score, neighbor))
                            
    return [], nodes_explored, 0

# 4. 시각화 및 결과 분석
modes = ['dijkstra', 'manhattan', 'euclidean', 'chebyshev']
colors = ['gray', 'orange', 'blue', 'purple']
fig = plt.figure(figsize=(16, 10))

print(f"{'Mode':<12} | {'Nodes Explored':<15} | {'Path Cost':<10}")
print("-" * 45)

for i, mode in enumerate(modes):
    path, nodes, cost = solve_astar(mode)
    print(f"{mode.capitalize():<12} | {nodes:<15} | {cost:<10.2f}")
    
    ax = fig.add_subplot(2, 2, i+1, projection='3d')
    
    # 장애물 (빨간색 큐브)
    ax.voxels(grid, facecolors='red', edgecolors='k', alpha=0.4)
    
    # 탐색 경로 (파란색 선)
    if path:
        px, py, pz = zip(*path)
        ax.plot(px, py, pz, color='blue', linewidth=3, marker='o', markersize=4, label='Path')
        
    # 시작점/목표점
    ax.scatter(*start, color='green', s=100, label='Start')
    ax.scatter(*goal, color='gold', marker='*', s=200, label='Goal')
    
    ax.set_title(f"Heuristic: {mode.upper()}\nExplored: {nodes} Nodes", fontsize=12)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_xticks(range(GRID_SIZE)); ax.set_yticks(range(GRID_SIZE)); ax.set_zticks(range(GRID_SIZE))

plt.suptitle("3D Grid Pathfinding Efficiency Analysis", fontsize=20)
plt.tight_layout()
plt.show()
