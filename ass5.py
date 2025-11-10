import heapq

class PuzzleNode:
    def __init__(self, board, parent=None, cost=0):
        self.board = board          # Board state as tuple of tuples
        self.parent = parent        # Parent node to reconstruct path
        self.cost = cost            # Cost to reach this node (number of moves)
        self.empty_pos = self.find_empty()  # Position of the empty tile (0)

    def find_empty(self):
        for i, row in enumerate(self.board):
            for j, val in enumerate(row):
                if val == 0:
                    return i, j

    def __lt__(self, other):
        return (self.cost + self.heuristic()) < (other.cost + other.heuristic())

    def heuristic(self):
        # Use Manhattan distance heuristic for 8 puzzle
        dist = 0
        for i in range(3):
            for j in range(3):
                val = self.board[i][j]
                if val != 0:
                    goal_x, goal_y = divmod(val - 1, 3)
                    dist += abs(i - goal_x) + abs(j - goal_y)
        return dist

    def get_neighbors(self):
        neighbors = []
        r, c = self.empty_pos
        moves = [(r-1, c), (r+1, c), (r, c-1), (r, c+1)]
        for nr, nc in moves:
            if 0 <= nr < 3 and 0 <= nc < 3:
                new_board = [list(row) for row in self.board]  # mutable copy
                new_board[r][c], new_board[nr][nc] = new_board[nr][nc], new_board[r][c]  # swap empty with neighbor
                neighbors.append(PuzzleNode(tuple(tuple(row) for row in new_board), self, self.cost + 1))
        return neighbors


def a_star_8_puzzle(start, goal):
    open_list = []
    closed_set = set()

    start_node = PuzzleNode(start)
    goal_board = goal

    heapq.heappush(open_list, (start_node.cost + start_node.heuristic(), start_node))

    while open_list:
        _, current = heapq.heappop(open_list)

        if current.board == goal_board:
            # Reconstruct path
            path = []
            while current:
                path.append(current.board)
                current = current.parent
            return path[::-1]

        closed_set.add(current.board)

        for neighbor in current.get_neighbors():
            if neighbor.board not in closed_set:
                heapq.heappush(open_list, (neighbor.cost + neighbor.heuristic(), neighbor))
    return None


def print_board(board):
    for row in board:
        print(' '.join(str(num) if num != 0 else ' ' for num in row))
    print()


start_state = (
    (1, 2, 3),
    (4, 0, 5),
    (7, 8, 6)
)

goal_state = (
    (1, 2, 3),
    (4, 5, 6),
    (7, 8, 0)
)

solution = a_star_8_puzzle(start_state, goal_state)

if solution:
    print(f"Solved in {len(solution)-1} moves.\n")
    for step in solution:
        print_board(step)
else:
    print("No solution found.")
