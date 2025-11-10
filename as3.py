# Implement Depth-First Search (DFS) to find a path from a start node to a goal node in a graph. The algorithm should return the path to the goal and the order of traversal.

def dfs(graph, start, goal, visited=None, path=None, traversal_order=None):
    if visited is None:
        visited = set()
    if path is None:
        path = []
    if traversal_order is None:
        traversal_order = []

    visited.add(start)
    traversal_order.append(start)
    path.append(start)

    # Goal reached
    if start == goal:
        return path, traversal_order

    for neighbor in graph.get(start, []):
        if neighbor not in visited:
            result = dfs(graph, neighbor, goal, visited, path.copy(), traversal_order)
            if result[0] is not None:
                return result

    return None, traversal_order

# Example graph (adjacency list)
graph = {
    'A': ['B', 'C'],
    'B': ['D', 'E'],
    'C': ['F'],
    'D': [],
    'E': ['F'],
    'F': []
}

path, order = dfs(graph, 'A', 'F')
print("Traversal order:", order)
print("Path to goal:", path)
