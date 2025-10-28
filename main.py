# main.py
import pygame
import sys

# -----------------------
# 基本設定
# -----------------------
CELL = 64
N = 8
MARGIN = 40
INFO_H = 60
WIDTH = MARGIN*2 + CELL*N
HEIGHT = MARGIN*2 + CELL*N + INFO_H
FPS = 60

EMPTY, BLACK, WHITE = 0, 1, -1

# 高級感トーン
BG_TOP = (20, 40, 30)
BG_BOTTOM = (50, 80, 60)
BOARD_GREEN = (34, 85, 55)
BORDER_GOLD_MAIN = (182, 150, 85)     # 中心の金
GRID = (80, 120, 90)
BLACK_C = (25, 25, 25)
WHITE_C = (230, 230, 230)
TEXT = (235, 220, 200)
HINT_RING = (200, 175, 110)           # 指標の輪（控えめな金色）
HINT_GLOW = (255, 230, 160)           # 指標の柔らかい光

DIRS = [(-1,-1), (-1,0), (-1,1),
        (0,-1),         (0,1),
        (1,-1),  (1,0), (1,1)]

# 思考と強さ
AI_THINK_MS = 700
SEARCH_DEPTH = 3

# 角・辺
CORNER = {(0,0), (0,N-1), (N-1,0), (N-1,N-1)}
ADJ_TO_CORNER = {
    (0,1),(1,0),(1,1),
    (0,N-2),(1,N-1),(1,N-2),
    (N-2,0),(N-1,1),(N-2,1),
    (N-2,N-1),(N-1,N-2),(N-2,N-2)
}
def is_edge(y, x): return y == 0 or y == N-1 or x == 0 or x == N-1

def jp_font(size):
    path = pygame.font.match_font('meiryo,ms gothic,arial')
    return pygame.font.Font(path, size)

# -----------------------
# 盤面ユーティリティ
# -----------------------
def new_board():
    b = [[EMPTY]*N for _ in range(N)]
    m = N//2
    b[m-1][m-1] = WHITE
    b[m][m] = WHITE
    b[m-1][m] = BLACK
    b[m][m-1] = BLACK
    return b

def on_board(y, x): return 0 <= y < N and 0 <= x < N

def flips_if_place(board, y, x, color):
    if board[y][x] != EMPTY:
        return []
    opp = -color
    flips = []
    for dy, dx in DIRS:
        ny, nx = y+dy, x+dx
        line = []
        while on_board(ny, nx) and board[ny][nx] == opp:
            line.append((ny, nx))
            ny += dy; nx += dx
        if on_board(ny, nx) and board[ny][nx] == color and line:
            flips.extend(line)
    return flips

def legal_moves(board, color):
    return [(y, x, flips)
            for y in range(N)
            for x in range(N)
            if (flips := flips_if_place(board, y, x, color))]

def has_any_move(board, color):
    for y in range(N):
        for x in range(N):
            if flips_if_place(board, y, x, color):
                return True
    return False

def apply_move(board, y, x, color, flips):
    board[y][x] = color
    for fy, fx in flips:
        board[fy][fx] = color

def copy_board(board): return [r[:] for r in board]

def score(board):
    b = sum(c == BLACK for r in board for c in r)
    w = sum(c == WHITE for r in board for c in r)
    return b, w

def empty_count(board):
    return sum(c == EMPTY for r in board for c in r)

# -----------------------
# 評価関数（角重視＋可動性＋石差）
# -----------------------
def evaluate(board, color):
    opp = -color
    val = 0
    corner_w, corner_adj_w, edge_w = 1200, -200, 80

    for y in range(N):
        for x in range(N):
            if board[y][x] == color:
                if (y,x) in CORNER: val += corner_w
                elif (y,x) in ADJ_TO_CORNER: val += corner_adj_w
                elif is_edge(y,x): val += edge_w
            elif board[y][x] == opp:
                if (y,x) in CORNER: val -= corner_w
                elif (y,x) in ADJ_TO_CORNER: val -= corner_adj_w
                elif is_edge(y,x): val -= edge_w

    my_mob = len(legal_moves(board, color))
    op_mob = len(legal_moves(board, opp))
    val += (my_mob - op_mob) * 20

    remain = empty_count(board)
    phase = 1.0 - (remain / 60.0)  # 終盤ほど重く
    b, w = score(board)
    diff = (b - w) if color == BLACK else (w - b)
    val += diff * int(30 + 120*phase)

    return val

# -----------------------
# Minimax（negamax + αβ）
# -----------------------
def best_move_minimax(board, color, depth):
    moves = legal_moves(board, color)
    if not moves: return None

    def move_order_key(m):
        y, x, flips = m
        if (y, x) in CORNER: return -10000
        if (y, x) in ADJ_TO_CORNER: return 100
        if is_edge(y, x): return -100
        return 0
    moves.sort(key=move_order_key)

    alpha, beta = -10**9, 10**9
    best_val, best = -10**9, None
    for y, x, flips in moves:
        nb = copy_board(board)
        apply_move(nb, y, x, color, flips)
        val = -negamax(nb, -color, depth-1, -beta, -alpha)
        if val > best_val:
            best_val, best = val, (y, x, flips)
        if val > alpha:
            alpha = val
        if alpha >= beta:
            break
    return best

def negamax(board, color, depth, alpha, beta):
    moves = legal_moves(board, color)

    if depth == 0:
        return evaluate(board, color)

    if not moves:
        if not has_any_move(board, -color):
            return evaluate(board, color)
        return -negamax(board, -color, depth-1, -beta, -alpha)

    def move_order_key(m):
        y, x, flips = m
        if (y, x) in CORNER: return -10000
        if (y, x) in ADJ_TO_CORNER: return 100
        if is_edge(y, x): return -100
        return 0
    moves.sort(key=move_order_key)

    best = -10**9
    for y, x, flips in moves:
        nb = copy_board(board)
        apply_move(nb, y, x, color, flips)
        val = -negamax(nb, -color, depth-1, -beta, -alpha)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best

# -----------------------
# 描画（高級感アップ）
# -----------------------
def draw_background(screen):
    # 縦グラデーション
    for i in range(HEIGHT):
        t = i / HEIGHT
        r = int(BG_TOP[0]*(1-t) + BG_BOTTOM[0]*t)
        g = int(BG_TOP[1]*(1-t) + BG_BOTTOM[1]*t)
        b = int(BG_TOP[2]*(1-t) + BG_BOTTOM[2]*t)
        pygame.draw.line(screen, (r,g,b), (0,i), (WIDTH,i))
    # ビネット（周辺減光）
    vignette = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    cx, cy = WIDTH//2, HEIGHT//2
    max_r = int((WIDTH**2 + HEIGHT**2) ** 0.5 // 1.8)
    for rad in range(max_r, 0, -20):
        alpha = int(80 * (rad / max_r))
        pygame.draw.circle(vignette, (0,0,0, alpha), (cx, cy), rad)
    screen.blit(vignette, (0,0))

def draw_board_shadow(screen, rect):
    # 盤の下に柔らかい影
    shadow = pygame.Surface((rect.width+30, rect.height+30), pygame.SRCALPHA)
    for i in range(18):
        a = 90 - i*5
        pygame.draw.rect(
            shadow, (0,0,0,a),
            pygame.Rect(15-i, 15-i, rect.width+2*i, rect.height+2*i),
            border_radius=14+i
        )
    screen.blit(shadow, (rect.x-15, rect.y-8))

def draw_gold_frame(screen, rect):
    # 疑似ゴールド（内外に色味をずらして重ね塗り）
    colors = [
        (120, 95, 45),   # 暗金
        (160, 130, 70),  # 中間
        BORDER_GOLD_MAIN,# メイン
        (210, 185, 120), # 明金
        (235, 215, 150)  # ハイライト
    ]
    w = 4
    for i, col in enumerate(colors):
        pygame.draw.rect(screen, col, rect.inflate(-i*2, -i*2), w, border_radius=10)

def draw_board(screen, board):
    board_rect = pygame.Rect(MARGIN, MARGIN, CELL*N, CELL*N)

    draw_board_shadow(screen, board_rect)

    pygame.draw.rect(screen, BOARD_GREEN, board_rect, border_radius=10)
    draw_gold_frame(screen, board_rect)

    # 罫線
    for i in range(N+1):
        x = MARGIN + i*CELL
        y = MARGIN + i*CELL
        pygame.draw.line(screen, GRID, (MARGIN, y), (MARGIN+CELL*N, y), 1)
        pygame.draw.line(screen, GRID, (x, MARGIN), (x, MARGIN+CELL*N), 1)

    # 石（わずかな縁とハイライト）
    pad = 6
    r = CELL//2 - pad
    for y in range(N):
        for x in range(N):
            cx = MARGIN + x*CELL + CELL//2
            cy = MARGIN + y*CELL + CELL//2
            if board[y][x] == BLACK:
                pygame.draw.circle(screen, BLACK_C, (cx, cy), r)
                pygame.draw.circle(screen, (60,60,60), (cx, cy), r, 1)
                pygame.draw.arc(screen, (140,140,140), (cx-r+6, cy-r+6, (r-6)*2, (r-6)*2), 3.9, 5.6, 2)
            elif board[y][x] == WHITE:
                pygame.draw.circle(screen, WHITE_C, (cx, cy), r)
                pygame.draw.circle(screen, (200,200,200), (cx, cy), r, 1)
                pygame.draw.arc(screen, (255,255,255), (cx-r+6, cy-r+6, (r-6)*2, (r-6)*2), 3.9, 5.6, 2)

def draw_move_hints(screen, moves):
    # 指標：控えめな光＋金色の細い輪
    for y, x, _ in moves:
        cx = MARGIN + x*CELL + CELL//2
        cy = MARGIN + y*CELL + CELL//2
        glow = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        for rr in range(14, 0, -3):
            a = int(36 * rr / 14)
            pygame.draw.circle(glow, (HINT_GLOW[0], HINT_GLOW[1], HINT_GLOW[2], a), (CELL//2, CELL//2), rr)
        screen.blit(glow, (cx - CELL//2, cy - CELL//2), special_flags=pygame.BLEND_PREMULTIPLIED)
        pygame.draw.circle(screen, HINT_RING, (cx, cy), 10, 2)

def draw_status(screen, font, msg):
    # 位置を少し上に（既存より約12px上げ）
    target_y = HEIGHT - INFO_H + 20
    surf = font.render(msg, True, TEXT)
    rect = surf.get_rect(center=(WIDTH//2, target_y))
    screen.blit(surf, rect)

def game_over_text(board):
    b, w = score(board)
    if b > w: return f"黒の勝ち {b}-{w}"
    if w > b: return f"白の勝ち {b}-{w}"
    return f"引き分け {b}-{w}"

def board_from_mouse(pos):
    mx, my = pos
    if not (MARGIN <= mx < MARGIN + CELL*N and MARGIN <= my < MARGIN + CELL*N):
        return None
    return (my - MARGIN)//CELL, (mx - MARGIN)//CELL

# -----------------------
# メイン
# -----------------------
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Othello – Refined Edition")
    clock = pygame.time.Clock()
    font = jp_font(20)
    big = jp_font(26)

    board = new_board()
    turn = BLACK
    passed_last = False
    game_over = False
    ai_waiting = False
    ai_start_time = 0

    while True:
        clock.tick(FPS)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()
                if e.key == pygame.K_r:
                    board = new_board()
                    turn = BLACK
                    game_over = False
                    passed_last = False
                    ai_waiting = False
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and not game_over:
                if turn == BLACK and not ai_waiting:
                    lm = legal_moves(board, BLACK)
                    cell = board_from_mouse(e.pos)
                    if cell:
                        y, x = cell
                        for my, mx, flips in lm:
                            if (my, mx) == (y, x):
                                apply_move(board, y, x, BLACK, flips)
                                turn = WHITE
                                passed_last = False
                                ai_waiting = True
                                ai_start_time = pygame.time.get_ticks()
                                break

        if not game_over:
            if turn == BLACK and not ai_waiting:
                if not has_any_move(board, BLACK):
                    if passed_last:
                        game_over = True
                    else:
                        passed_last = True
                        turn = WHITE
                        ai_waiting = True
                        ai_start_time = pygame.time.get_ticks()

            elif turn == WHITE:
                if ai_waiting and pygame.time.get_ticks() - ai_start_time >= AI_THINK_MS:
                    if has_any_move(board, WHITE):
                        move = best_move_minimax(board, WHITE, SEARCH_DEPTH)
                        if move:
                            y, x, flips = move
                            apply_move(board, y, x, WHITE, flips)
                            passed_last = False
                        else:
                            passed_last = True
                    else:
                        if passed_last:
                            game_over = True
                        else:
                            passed_last = True
                    turn = BLACK
                    ai_waiting = False

            if not any(EMPTY in row for row in board):
                game_over = True

        draw_background(screen)
        draw_board(screen, board)

        if not game_over:
            if ai_waiting:
                msg = "AI思考中…"
            elif turn == BLACK:
                msg = "あなたの番"
                draw_move_hints(screen, legal_moves(board, BLACK))  # 指標を表示
            else:
                msg = "AIの番"
        else:
            msg = game_over_text(board)

        draw_status(screen, big, msg)
        pygame.display.flip()

if __name__ == "__main__":
    main()
