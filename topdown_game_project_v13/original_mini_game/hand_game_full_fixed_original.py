
# hand_game_full_fixed.py
"""
Updated demo with fixes and improvements:
- Cloth creation corrected: all cloth nodes are DYNAMIC bodies, top row pinned to static via PinJoint.
- Physics substepping for improved stability (PHYS_SUBSTEPS)
- Slightly improved ragdoll joints: added rotary limits to avoid extreme contortions
- No ripping cloth; no violent content.
- Soft grab remains (DampedSpring + DampedRotarySpring)
- Friendly mediapipe import message for Python 3.11 users.
"""

import math, sys, time
from collections import defaultdict

# Attempt mediapipe import with helpful message
try:
    import mediapipe as mp
except Exception as e:
    print("Warning: failed to import mediapipe:", e)
    print("If you are on Python 3.11, mediapipe may be incompatible. Use Python 3.10 or try mediapipe-solutions.")
    raise

import cv2, pygame, pymunk, pymunk.pygame_util

# ---------------- Config ----------------
CAM_W, CAM_H = 640, 480
WIN_W, WIN_H = 1280, 900  # slightly larger scene
FPS = 60
PHYS_SUBSTEPS = 3  # physics substeps per frame for stability

# Grab / finger detection
FINGER_TOUCH_DISTANCE = 90
FINGER_CURL_THRESHOLD = 0.07
SMOOTHING_ALPHA = 0.6

# Soft grab params
MAX_SPRING_FORCE = 1e6
SPRING_STIFFNESS = 1500.0
SPRING_DAMPING = 220.0
ROTARY_STIFFNESS = 80.0
ROTARY_DAMPING = 8.0

# Ragdoll params
HEAD_R = 20
BODY_W, BODY_H = 40, 80
LIMB_W, LIMB_H = 18, 55

# Cloth (soft tissue) params
CLOTH_ROWS = 6
CLOTH_COLS = 12
CLOTH_SPACING = 20
CLOTH_STIFFNESS = 800.0
CLOTH_DAMPING = 60.0

# MediaPipe init (2 hands)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.6, min_tracking_confidence=0.6)

# Pygame + Pymunk setup
pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
pygame.display.set_caption("Hand Game Fixed: Cloth + Ragdoll + Soft Grab")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 18)

space = pymunk.Space()
space.gravity = (0, 1400)
draw_options = pymunk.pygame_util.DrawOptions(screen)

# floor
static = space.static_body
floor = pymunk.Segment(static, (0, WIN_H - 40), (WIN_W, WIN_H - 40), 6)
floor.friction = 1.0
space.add(floor)

# Box
size = 90
mass = 3
moment = pymunk.moment_for_box(mass, (size, size))
box_body = pymunk.Body(mass, moment)
box_body.position = WIN_W//2 + 150, WIN_H//2 - 80
box_shape = pymunk.Poly.create_box(box_body, (size, size))
box_shape.friction = 0.8
space.add(box_body, box_shape)

# helper hand body
hand_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
hand_body.position = (100, 100)

# grab data
grab_data = {}
grabbed_keys = set()

# MediaPipe topology
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]
FINGERTIP_INDICES = [4,8,12,16,20]
PIP_INDICES = [3,6,10,14,18]

smoothed_per_hand = {}

# ---------------- RAGDOLL ----------------
def create_ragdoll(space, x=300, y=300):
    parts = {}
    joints = []
    hitboxes = {}

    head = pymunk.Body(1.2, pymunk.moment_for_circle(1.2, 0, HEAD_R))
    head.position = (x, y)
    head_shape = pymunk.Circle(head, HEAD_R)
    head_shape.friction = 0.9
    space.add(head, head_shape)
    parts['head'] = head

    body = pymunk.Body(4, pymunk.moment_for_box(4, (BODY_W, BODY_H)))
    body.position = (x, y + 80)
    body_shape = pymunk.Poly.create_box(body, (BODY_W, BODY_H))
    body_shape.friction = 0.9
    space.add(body, body_shape)
    parts['body'] = body

    def make_limb(name, offx):
        b = pymunk.Body(1.6, pymunk.moment_for_box(1.6, (LIMB_W, LIMB_H)))
        b.position = (x + offx, y + 80)
        s = pymunk.Poly.create_box(b, (LIMB_W, LIMB_H))
        s.friction = 0.9
        space.add(b, s)
        parts[name] = b
        return b

    left_arm = make_limb('left_arm', -60)
    right_arm = make_limb('right_arm', 60)
    left_leg = make_limb('left_leg', -20)
    right_leg = make_limb('right_leg', 20)

    # soft joint helper + rotary limits to avoid wild rotations
    def soft_joint(a, b, anchor_a, anchor_b, stiffness=1600, damping=100, min_angle=-1.5, max_angle=1.5):
        spring = pymunk.DampedSpring(a, b, anchor_a, anchor_b, 0, stiffness, damping)
        rotary = pymunk.DampedRotarySpring(a, b, 0, 80, 6)
        # add a rotary limit for realism
        limit = pymunk.RotaryLimitJoint(a, b, min_angle, max_angle)
        space.add(spring, rotary, limit)
        joints.extend([spring, rotary, limit])

    soft_joint(head, body, (0, HEAD_R), (0, -BODY_H/2), min_angle=-0.6, max_angle=0.6)
    soft_joint(body, left_arm, (-BODY_W/2, -BODY_H/4), (0, -LIMB_H/2), min_angle=-1.2, max_angle=0.2)
    soft_joint(body, right_arm, (BODY_W/2, -BODY_H/4), (0, -LIMB_H/2), min_angle=-0.2, max_angle=1.2)
    soft_joint(body, left_leg, (-BODY_W/4, BODY_H/2), (0, -LIMB_H/2), min_angle=-0.6, max_angle=0.6)
    soft_joint(body, right_leg, (BODY_W/4, BODY_H/2), (0, -LIMB_H/2), min_angle=-0.6, max_angle=0.6)

    # hitboxes (sensors)
    for name, b in parts.items():
        if name == 'head':
            s = pymunk.Circle(b, HEAD_R + 8)
        elif name == 'body':
            s = pymunk.Poly.create_box(b, (BODY_W + 12, BODY_H + 12))
        else:
            s = pymunk.Poly.create_box(b, (LIMB_W + 10, LIMB_H + 10))
        s.sensor = True
        s.collision_type = 5
        space.add(s)
        hitboxes[name] = s

    return {'parts': parts, 'joints': joints, 'hitboxes': hitboxes}

ragdoll = create_ragdoll(space, WIN_W//2 - 220, WIN_H//2 + 50)

# ---------------- CLOTH (fixed) ----------------
def create_cloth(space, top_left_x, top_left_y, rows=CLOTH_ROWS, cols=CLOTH_COLS, spacing=CLOTH_SPACING):
    nodes = []
    springs = []
    bodies = []

    # create dynamic nodes for all grid points
    for r in range(rows):
        row = []
        for c in range(cols):
            mass = 0.35
            b = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, 4))
            b.position = (top_left_x + c*spacing, top_left_y + r*spacing)
            s = pymunk.Circle(b, 4)
            s.friction = 0.8
            space.add(b, s)
            row.append(b)
            bodies.append(b)
        nodes.append(row)

    # connect neighbors with springs (horizontal & vertical)
    for r in range(rows):
        for c in range(cols):
            b = nodes[r][c]
            if c+1 < cols:
                b2 = nodes[r][c+1]
                spring = pymunk.DampedSpring(b, b2, (0,0), (0,0), spacing, CLOTH_STIFFNESS, CLOTH_DAMPING)
                space.add(spring)
                springs.append(spring)
            if r+1 < rows:
                b2 = nodes[r+1][c]
                spring = pymunk.DampedSpring(b, b2, (0,0), (0,0), spacing, CLOTH_STIFFNESS, CLOTH_DAMPING)
                space.add(spring)
                springs.append(spring)

    # pin top row to static body with PinJoint anchors (so the top is fixed)
    for c in range(cols):
        top_node = nodes[0][c]
        # create a PinJoint between static body and the node at its current local point
        pj = pymunk.PinJoint(static, top_node, (top_node.position.x, top_node.position.y), (0,0))
        pj.distance = 0
        space.add(pj)
        springs.append(pj)

    return {'nodes': nodes, 'springs': springs, 'bodies': bodies}

cloth = create_cloth(space, WIN_W//2 - 300, WIN_H//2 - 220, rows=CLOTH_ROWS, cols=CLOTH_COLS, spacing=CLOTH_SPACING)

# attach cloth softly to ragdoll/body for organic look
# connect three top nodes to ragdoll body
if cloth and ragdoll:
    attach_positions = [2, CLOTH_COLS//2, CLOTH_COLS-3]
    for idx in attach_positions:
        node = cloth['nodes'][0][idx]
        spring = pymunk.DampedSpring(ragdoll['parts']['body'], node, (0,0), (0,0), 80, 90.0, 3.0)
        space.add(spring)


# ---------------- Utility ----------------
def cam_to_game_coords(cx, cy):
    nx = 1.0 - (cx / CAM_W)
    ny = cy / CAM_H
    gx = nx * WIN_W
    gy = ny * WIN_H
    return gx, gy

def ema_smooth(old, new, alpha=SMOOTHING_ALPHA):
    if old is None:
        return new
    ox, oy, oz = old
    nx, ny, nz = new
    sx = alpha * nx + (1 - alpha) * ox
    sy = alpha * ny + (1 - alpha) * oy
    sz = alpha * nz + (1 - alpha) * oz
    return sx, sy, sz

def clamp(v, a, b):
    return max(a, min(b, v))

# Soft grab functions
def remove_grab(key):
    if key not in grab_data:
        return
    data = grab_data.pop(key)
    try:
        if data.get('spring') in space.constraints:
            space.remove(data['spring'])
    except Exception:
        pass
    try:
        if data.get('rotary') in space.constraints:
            space.remove(data['rotary'])
    except Exception:
        pass
    try:
        fb = data.get('finger_body')
        if fb in space.bodies:
            space.remove(fb)
    except Exception:
        pass
    grabbed_keys.discard(key)

def create_soft_grab(hand_id, fidx, world_pt, target_body):
    # key unique per (hand,finger,target body id)
    key = (hand_id, fidx, id(target_body))
    if key in grab_data:
        return key

    # zero velocity to avoid instantaneous impulse
    try:
        target_body.velocity = (0,0)
        target_body.angular_velocity = 0
    except Exception:
        pass

    finger_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    finger_body.position = world_pt
    space.add(finger_body)

    try:
        anchor_on_target = target_body.world_to_local(world_pt)
    except Exception:
        anchor_on_target = (0,0)
    try:
        anchor_on_finger = finger_body.world_to_local(world_pt)
    except Exception:
        anchor_on_finger = (0,0)

    rest_length = 0.0
    spring = pymunk.DampedSpring(target_body, finger_body, anchor_on_target, anchor_on_finger,
                                 rest_length, SPRING_STIFFNESS, SPRING_DAMPING)
    spring.max_force = MAX_SPRING_FORCE
    space.add(spring)

    rest_angle = target_body.angle - getattr(finger_body, "angle", 0.0)
    rotary = pymunk.DampedRotarySpring(target_body, finger_body, rest_angle, ROTARY_STIFFNESS, ROTARY_DAMPING)
    rotary.max_force = MAX_SPRING_FORCE
    space.add(rotary)

    grab_data[key] = {'spring': spring, 'rotary': rotary, 'finger_body': finger_body, 'target': target_body}
    grabbed_keys.add(key)
    return key

def ragdoll_target_under_point(pt):
    for name, hb in ragdoll['hitboxes'].items():
        if hb.point_query(pt).distance <= 0:
            return ragdoll['parts'][name], ('rag', name)
    return None, None

def cloth_node_under_point(pt):
    for r in range(len(cloth['nodes'])):
        for c in range(len(cloth['nodes'][0])):
            node = cloth['nodes'][r][c]
            if math.hypot(node.position.x - pt[0], node.position.y - pt[1]) < 12:
                return node, ('cloth', (r,c))
    return None, None

# ---------------- Main loop ----------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

running = True
prev_time = time.time()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            running = False

    success, frame = cap.read()
    if not success:
        print("Camera frame failed")
        break
    frame = cv2.resize(frame, (CAM_W, CAM_H))
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = None
    try:
        results = hands.process(frame_rgb)
    except Exception as e:
        print("MediaPipe processing error:", e)
        results = None

    detected = []
    if results and results.multi_hand_landmarks:
        for hid, hand_landmarks in enumerate(results.multi_hand_landmarks):
            if hid not in smoothed_per_hand:
                smoothed_per_hand[hid] = [None]*21
            for i in range(21):
                lm = hand_landmarks.landmark[i]
                px = int(lm.x * CAM_W)
                py = int(lm.y * CAM_H)
                pz = lm.z
                gx, gy = cam_to_game_coords(px, py)
                nz = clamp(-pz, -0.6, 0.6)
                nz = (nz + 0.6)/1.2
                smoothed_per_hand[hid][i] = ema_smooth(smoothed_per_hand[hid][i], (gx, gy, nz))
            detected.append((hid, smoothed_per_hand[hid]))
    else:
        detected = []

    screen.fill((18,18,22))
    space.debug_draw(draw_options)

    should_be_touching = set()

    for hid, pts in detected:
        # draw palm and segments
        palm_idx = [0,5,9,13,17]
        palm_pts = []
        for idx in palm_idx:
            if pts[idx] is None:
                palm_pts = []; break
            x,y,z = pts[idx]; palm_pts.append((x,y))
        if palm_pts:
            surf = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
            pygame.draw.polygon(surf, (20,150,200,90), palm_pts)
            screen.blit(surf, (0,0))

        for a,b in HAND_CONNECTIONS:
            if pts[a] is None or pts[b] is None: continue
            x1,y1,z1 = pts[a]; x2,y2,z2 = pts[b]
            avg_z = (z1+z2)/2.0
            w = int(max(6, 20 * (1.0 + (0.6 - avg_z))))
            pygame.draw.line(screen, (30,200,220), (x1,y1), (x2,y2), w)

        box_center = box_body.position
        for tip_idx, pip_idx in zip(FINGERTIP_INDICES, PIP_INDICES):
            if pts[tip_idx] is None or pts[pip_idx] is None: continue
            tx, ty, tz = pts[tip_idx]; px, py, pz = pts[pip_idx]
            raw_dist = math.hypot(tx-px, ty-py)
            diag = math.hypot(WIN_W, WIN_H)
            norm_raw = raw_dist/diag
            curled = norm_raw < FINGER_CURL_THRESHOLD
            dist_to_box = math.hypot(tx - box_center.x, ty - box_center.y)
            near_box = dist_to_box < FINGER_TOUCH_DISTANCE
            target_body, target_id = ragdoll_target_under_point((tx,ty))
            cloth_node, cloth_id = cloth_node_under_point((tx,ty))
            if curled:
                if target_body is not None and math.hypot(tx - target_body.position.x, ty - target_body.position.y) < FINGER_TOUCH_DISTANCE:
                    should_be_touching.add((hid, tip_idx, ('rag', target_id[1])))
                elif cloth_node is not None and math.hypot(tx - cloth_node.position.x, ty - cloth_node.position.y) < FINGER_TOUCH_DISTANCE:
                    should_be_touching.add((hid, tip_idx, ('cloth', cloth_id[1])))
                elif near_box:
                    should_be_touching.add((hid, tip_idx, ('box', None)))

    # sync grabs: remove released ones
    for key in list(grab_data.keys()):
        hid_k, fidx_k, target_uid = key
        still = False
        for cand in should_be_touching:
            if cand[0] == hid_k and cand[1] == fidx_k:
                still = True
                break
        if not still:
            remove_grab(key)

    # add new touches
    for hid, tip_idx, target in should_be_touching:
        if target[0] == 'box':
            target_body = box_body
        elif target[0] == 'rag':
            part_name = target[1]; target_body = ragdoll['parts'][part_name]
        elif target[0] == 'cloth':
            r,c = target[1]; target_body = cloth['nodes'][r][c]
        else:
            continue
        key = (hid, tip_idx, id(target_body))
        if key not in grab_data:
            if hid in smoothed_per_hand and smoothed_per_hand[hid][tip_idx] is not None:
                tx, ty, tz = smoothed_per_hand[hid][tip_idx]
                create_soft_grab(hid, tip_idx, (tx, ty), target_body)

    # update finger bodies and remove lost tracks
    for key, data in list(grab_data.items()):
        hid = key[0]; fidx = key[1]
        if hid in smoothed_per_hand and smoothed_per_hand[hid][fidx] is not None:
            tx, ty, tz = smoothed_per_hand[hid][fidx]
            fb = data.get('finger_body')
            if fb is not None:
                fb.position = (tx, ty)
        else:
            remove_grab(key)

    # HUD
    info = f"Active grabs: {len(grab_data)}  Box vel: ({box_body.velocity.x:.1f}, {box_body.velocity.y:.1f})"
    txt = font.render(info, True, (240,240,240))
    screen.blit(txt, (12,12))

    # physics stepping with substeps for stability
    dt = 1.0 / FPS
    sub_dt = dt / PHYS_SUBSTEPS
    for _ in range(PHYS_SUBSTEPS):
        space.step(sub_dt)

    pygame.display.flip()
    clock.tick(FPS)

# cleanup
cap.release()
hands.close()
pygame.quit()
sys.exit()
