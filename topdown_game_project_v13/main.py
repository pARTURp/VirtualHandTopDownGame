# main.py v8
import pygame, sys, os, json
from pygame import Rect
from hand_game_embedded import HandGame

pygame.init()
WIN_W, WIN_H = 960, 680
screen = pygame.display.set_mode((WIN_W, WIN_H))
pygame.display.set_caption("Integrated Top-down + HandGame v8")
clock = pygame.time.Clock()
ASSETS = os.path.join(os.path.dirname(__file__),"assets")

# generate fallback player sprite
if not os.path.exists(os.path.join(ASSETS,"player.png")):
    from PIL import Image, ImageDraw
    img = Image.new("RGBA",(48,48),(0,0,0,0))
    d = ImageDraw.Draw(img)
    d.ellipse([8,6,40,38], fill=(70,150,230), outline=(0,0,0))
    img.save(os.path.join(ASSETS,"player.png"))

player_img = pygame.image.load(os.path.join(ASSETS,"player.png")).convert_alpha()
player_rect = player_img.get_rect(center=(WIN_W//2, WIN_H-120))
player_speed = 220

table_rect = pygame.Rect(WIN_W//2 - 80, WIN_H//2 - 60, 160, 100)
mini_rect = Rect(80,60,800,520)
handgame = HandGame(mini_rect)

SAVE_FILE = os.path.join(os.path.dirname(__file__),"inventory.json")
if os.path.exists(SAVE_FILE):
    try:
        with open(SAVE_FILE,"r",encoding="utf-8") as f:
            global_inventory = json.load(f)
    except:
        global_inventory = []
else:
    global_inventory = []

mini_open = False
allow_collect = True
font = pygame.font.SysFont("Arial",18)

def save_inv():
    try:
        with open(SAVE_FILE,"w",encoding="utf-8") as f:
            json.dump(global_inventory,f,ensure_ascii=False,indent=2)
    except:
        pass

running = True
while running:
    dt = clock.tick(60)/1000.0
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT:
            running = False
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                if mini_open:
                    mini_open = False; save_inv()
                else:
                    running = False
            if ev.key == pygame.K_e:
                if player_rect.colliderect(table_rect):
                    to_spawn=[]
                    if 'human' not in global_inventory: to_spawn.append('human')
                    if 'cloth' not in global_inventory: to_spawn.append('cloth')
                    if 'box' not in global_inventory: to_spawn.append('box')
                    handgame.reset(kinds=to_spawn, view_only=False)
                    mini_open = True; allow_collect = True
            if ev.key == pygame.K_i:
                handgame.reset(kinds=global_inventory.copy(), view_only=True)
                mini_open = True; allow_collect = False

    keys = pygame.key.get_pressed()
    if not mini_open:
        dx = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
        dy = (keys[pygame.K_s] or keys[pygame.K_DOWN]) - (keys[pygame.K_w] or keys[pygame.K_UP])
        if dx or dy:
            import math
            l = math.hypot(dx,dy) or 1
            dx/=l; dy/=l
            player_rect.x += int(dx*player_speed*dt)
            player_rect.y += int(dy*player_speed*dt)
        player_rect.clamp_ip(pygame.Rect(0,0,WIN_W,WIN_H))

    collected_now=[]
    if mini_open:
        collect_zone = None
        if allow_collect:
            cz = pygame.Rect(mini_rect.left + 10, mini_rect.top + 10, mini_rect.width - 20, 60)
            collect_zone = cz
        collected_now = handgame.step(dt, collect_zone_rect=collect_zone)
        for it in collected_now:
            if it=='human' and 'human' not in global_inventory: global_inventory.append('human')
            if it=='cloth' and 'cloth' not in global_inventory: global_inventory.append('cloth')
            if it=='box' and 'box' not in global_inventory: global_inventory.append('box')
        if collected_now: save_inv()

    # draw main
    screen.fill((34,36,44))
    pygame.draw.rect(screen, (160,110,40), table_rect)
    screen.blit(player_img, player_rect)
    screen.blit(font.render("E-open mini (collect), I-view collected, ESC-close", True, (220,220,220)), (10,10))
    ix = WIN_W - 54; iy = 10
    for it in global_inventory:
        if it=='human': pygame.draw.rect(screen, (200,80,120), (ix,iy,36,36))
        elif it=='cloth': pygame.draw.polygon(screen, (180,200,240), [(ix+4,iy+6),(ix+32,iy+10),(ix+26,iy+30),(ix+6,iy+22)])
        elif it=='box': pygame.draw.rect(screen, (180,160,100), (ix,iy,36,36))
        iy += 44

    if mini_open:
        s = pygame.Surface((mini_rect.width, mini_rect.height), pygame.SRCALPHA); s.fill((8,10,12,230))
        screen.blit(s, mini_rect.topleft); pygame.draw.rect(screen, (200,200,200), mini_rect, 2)
        if allow_collect:
            cz = pygame.Rect(mini_rect.left + 10, mini_rect.top + 10, mini_rect.width - 20, 60)
            pygame.draw.rect(screen, (60,60,70), cz); pygame.draw.rect(screen, (160,160,160), cz, 2)
            screen.blit(font.render("Collect zone", True, (220,220,220)), (cz.left + 6, cz.top + 6))
        else:
            screen.blit(font.render("View-only (collected) mode", True, (200,200,200)), (mini_rect.left+8, mini_rect.top+36))
        handgame.draw(screen)

    pygame.display.flip()

handgame.close()
pygame.quit()
sys.exit()
