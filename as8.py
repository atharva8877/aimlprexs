# Water Jug Problem implementation
def water_jug_problem(jug1_capacity, jug2_capacity, target):
    # Using BFS to find the solution
    from collections import deque

    visited = set()
    queue = deque([(0, 0, [])])  # (jug1, jug2, path)

    while queue:
        jug1, jug2, path = queue.popleft()
        if jug1 == target or jug2 == target:
            return path + [(jug1, jug2)]

        state = (jug1, jug2)
        if state in visited:
            continue
        visited.add(state)

        # Fill jug1
        if jug1 < jug1_capacity:
            queue.append((jug1_capacity, jug2, path + [(jug1, jug2)]))

        # Fill jug2
        if jug2 < jug2_capacity:
            queue.append((jug1, jug2_capacity, path + [(jug1, jug2)]))

        # Empty jug1
        if jug1 > 0:
            queue.append((0, jug2, path + [(jug1, jug2)]))

        # Empty jug2
        if jug2 > 0:
            queue.append((jug1, 0, path + [(jug1, jug2)]))

        # Pour jug1 to jug2
        if jug1 > 0 and jug2 < jug2_capacity:
            pour = min(jug1, jug2_capacity - jug2)
            queue.append((jug1 - pour, jug2 + pour, path + [(jug1, jug2)]))

        # Pour jug2 to jug1
        if jug2 > 0 and jug1 < jug1_capacity:
            pour = min(jug2, jug1_capacity - jug1)
            queue.append((jug1 + pour, jug2 - pour, path + [(jug1, jug2)]))

    return None

# Example: Jugs of 4 and 3 liters, target 2 liters
jug1_capacity = 4
jug2_capacity = 3
target = 2
solution = water_jug_problem(jug1_capacity, jug2_capacity, target)
if solution:
    print("Solution steps:")
    for step in solution:
        print(f"Jug1: {step[0]}, Jug2: {step[1]}")
else:
    print("No solution found")
