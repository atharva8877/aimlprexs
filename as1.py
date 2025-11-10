# Implement the Informed Search algorithm for real-life problems.

import heapq
import math

# Positions for each node (example coordinates)
positions = {
    'A': (0, 0),
    'B': (1, 0),
    'C': (0, 1),
    'D': (2, 0),
    'E': (1, 1),
    'F': (0, 2),
    'G': (2, 1)
}

def heuristic(a, b):
    pos_a = positions[a]
    pos_b = positions[b]
    return math.sqrt((pos_a[0] - pos_b[0])**2 + (pos_a[1] - pos_b[1])**2)

def a_star_search(graph, start, goal):
    open_list = []
    heapq.heappush(open_list, (0, start))
    came_from = {}
    g_cost = {start: 0}

    while open_list:
        _, current = heapq.heappop(open_list)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for neighbor, cost in graph[current]:
            tentative_g = g_cost[current] + cost

            if neighbor not in g_cost or tentative_g < g_cost[neighbor]:
                g_cost[neighbor] = tentative_g
                f_cost = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_list, (f_cost, neighbor))
                came_from[neighbor] = current

    return None

# Example: City graph (node: [(neighbor, distance)])
graph = {
    'A': [('B', 2), ('C', 5)],
    'B': [('A', 2), ('D', 4), ('E', 7)],
    'C': [('A', 5), ('F', 3)],
    'D': [('B', 4), ('G', 1)],
    'E': [('B', 7), ('G', 2)],
    'F': [('C', 3), ('G', 6)],
    'G': [('D', 1), ('E', 2), ('F', 6)]
}

path = a_star_search(graph, 'A', 'G')
print("Shortest path:", path)
