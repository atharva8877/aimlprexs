# Initialize empty board
board = [' ' for _ in range(9)]

# Display board
def display_board(board):
    print(f"{board[0]} | {board[1]} | {board[2]}")
    print("--+---+--")
    print(f"{board[3]} | {board[4]} | {board[5]}")
    print("--+---+--")
    print(f"{board[6]} | {board[7]} | {board[8]}")
    print()

# Check if someone has won
def check_winner(board, player):
    win_positions = [
        (0,1,2), (3,4,5), (6,7,8),  # rows
        (0,3,6), (1,4,7), (2,5,8),  # columns
        (0,4,8), (2,4,6)  # diagonals
    ]
    for pos in win_positions:
        if board[pos[0]] == board[pos[1]] == board[pos[2]] == player:
            return True
    return False

# Main game loop
current_player = 'X'

for turn in range(9):
    display_board(board)
    move = int(input(f"Player {current_player}, choose position (1-9): ")) - 1
    if board[move] == ' ':
        board[move] = current_player
    else:
        print("❌ Position already taken!")
        continue

    if check_winner(board, current_player):
        display_board(board)
        print(f"🎉 Player {current_player} wins!")
        break

    # Switch player
    current_player = 'O' if current_player == 'X' else 'X'

else:
    display_board(board)
    print("🤝 It's a draw!")
