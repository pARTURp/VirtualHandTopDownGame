# hand_game_embedded.py (v8) - fixes for coordinate mapping, hand ghosting, cloth stability, collection mapping
import math, random, cv2, pygame, pymunk, pymunk.pygame_util, time
try:
    import mediapipe as mp
except Exception as e:
    mp = None
    print("Warning: mediapipe import failed:", e)

CAM_W, CAM_H = 640, 480
WIN_W, WIN_H = 960, 520
PHYS_SUBSTEPS = 3

# Inertia constant for hand animation (seconds)
INERTIA_TAU = 0.06


# Tuned cloth params
CLOTH_ROWS = 5
CLOTH_COLS = 9
CLOTH_SPACING = 18
CLOTH_STIFFNESS = 100.0   # further reduced
CLOTH_DAMPING = 140.0     # increased
MAX_NODE_SPEED = 300.0

FINGER_TOUCH_DISTANCE = 90
FINGER_CURL_THRESHOLD = 0.07

def clamp(v, a, b): return max(a, min(b, v))

class HandGame:
    def __init__(self, mini_rect):
        self.mini_rect = mini_rect
        self.space = pymunk.Space()
        self.space.gravity = (0,900)
        self.draw_options = pymunk.pygame_util.DrawOptions(None)
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.mp_hands = mp.solutions.hands if mp is not None else None
        if self.mp_hands is not None:
            self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                             min_detection_confidence=0.6, min_tracking_confidence=0.6)
        else:
            self.hands = None
        self.smoothed_per_hand = {}
        # visual positions that lag behind smoothed landmarks for inertia
        self.visual_hands = {}
        self.grab_data = {}
        self.grabbed_keys = set()
        self.collected = set()
        self.collected_this_step = []
        self.view_only = False
        self.init_scene()
        self.create_walls()

    def create_walls(self):
        static = self.space.static_body
        pad = 8
        left = pymunk.Segment(static, (pad, pad), (pad, WIN_H - pad), 2)
        right = pymunk.Segment(static, (WIN_W - pad, pad), (WIN_W - pad, WIN_H - pad), 2)
        top = pymunk.Segment(static, (pad, pad), (WIN_W - pad, pad), 2)
        bottom = pymunk.Segment(static, (pad, WIN_H - 10), (WIN_W - pad, WIN_H - 10), 2)
        for seg in (left, right, top, bottom):
            seg.friction = 1.0
            seg.elasticity = 0.6
            try: self.space.add(seg)
            except: pass

    def init_scene(self):
        # clear previous
        for obj in list(self.space.bodies) + list(self.space.shapes) + list(self.space.constraints):
            try: self.space.remove(obj)
            except: pass
        static = self.space.static_body
        floor = pymunk.Segment(static, (0, WIN_H - 10), (WIN_W, WIN_H - 10), 6)
        floor.friction = 1.0
        try: self.space.add(floor)
        except: pass
        # box
        size = 48
        mass = 1.2
        moment = pymunk.moment_for_box(mass, (size,size))
        self.box_body = pymunk.Body(mass, moment)
        self.box_body.position = WIN_W//2 + 60, WIN_H//2 - 40
        bshape = pymunk.Poly.create_box(self.box_body, (size,size))
        bshape.friction = 0.8
        bshape.collision_type = 1
        self.space.add(self.box_body, bshape)
        # ragdoll & cloth
        self.ragdoll = {'parts':{}, 'hitboxes':{}}
        self.create_ragdoll(WIN_W//2 - 120, WIN_H//2 - 40)
        self.create_cloth(WIN_W//2 + 100, WIN_H//2 - 100, rows=CLOTH_ROWS, cols=CLOTH_COLS, spacing=CLOTH_SPACING)

    def create_ragdoll(self, x, y):
        parts = {}
        hitboxes = {}
        HEAD_R = 14
        BODY_W, BODY_H = 28, 56
        LIMB_W, LIMB_H = 12, 40
        head = pymunk.Body(1.2, pymunk.moment_for_circle(1.2,0,HEAD_R))
        head.position = (x,y)
        hshape = pymunk.Circle(head, HEAD_R); hshape.friction = 0.9
        self.space.add(head, hshape); parts['head']=head
        body = pymunk.Body(3.5, pymunk.moment_for_box(3.5,(BODY_W,BODY_H))); body.position=(x,y+60)
        bshape = pymunk.Poly.create_box(body,(BODY_W,BODY_H)); bshape.friction=0.9
        self.space.add(body,bshape); parts['body']=body
        def make_limb(name, offx):
            b = pymunk.Body(1.2, pymunk.moment_for_box(1.2,(LIMB_W,LIMB_H)))
            b.position = (x+offx, y+60)
            s = pymunk.Poly.create_box(b,(LIMB_W,LIMB_H)); s.friction=0.9
            self.space.add(b,s); parts[name]=b; return b
        left_arm = make_limb('left_arm', -40); right_arm = make_limb('right_arm', 40)
        left_leg = make_limb('left_leg', -12); right_leg = make_limb('right_leg', 12)
        def soft_joint(a,b,anchor_a,anchor_b):
            spring = pymunk.DampedSpring(a,b,anchor_a,anchor_b,0, 600.0, 40.0)
            rotary = pymunk.DampedRotarySpring(a,b,0,40,4)
            limit = pymunk.RotaryLimitJoint(a,b,-1.2,1.2)
            self.space.add(spring, rotary, limit)
        soft_joint(head, body, (0, HEAD_R), (0, -BODY_H/2))
        soft_joint(body, left_arm, (-BODY_W/2, -BODY_H/4), (0, -LIMB_H/2))
        soft_joint(body, right_arm, (BODY_W/2, -BODY_H/4), (0, -LIMB_H/2))
        soft_joint(body, left_leg, (-BODY_W/4, BODY_H/2), (0, -LIMB_H/2))
        soft_joint(body, right_leg, (BODY_W/4, BODY_H/2), (0, -LIMB_H/2))
        for name,b in parts.items():
            if name=='head':
                s = pymunk.Circle(b, HEAD_R+6)
            elif name=='body':
                s = pymunk.Poly.create_box(b,(BODY_W+8,BODY_H+8))
            else:
                s = pymunk.Poly.create_box(b,(LIMB_W+6,LIMB_H+6))
            s.sensor = True; s.collision_type = 5
            self.space.add(s); hitboxes[name]=s
        self.ragdoll['parts']=parts; self.ragdoll['hitboxes']=hitboxes

    def create_cloth(self, top_left_x, top_left_y, rows=5, cols=9, spacing=18):
        nodes=[]; springs=[]; bodies=[]
        for r in range(rows):
            row=[]
            for c in range(cols):
                mass=0.25
                b = pymunk.Body(mass, pymunk.moment_for_circle(mass,0,4))
                b.position=(top_left_x + c*spacing + random.randint(-3,3), top_left_y + r*spacing + random.randint(-3,3))
                s = pymunk.Circle(b,4); s.friction=0.8
                self.space.add(b,s); row.append(b); bodies.append(b)
            nodes.append(row)
        for r in range(rows):
            for c in range(cols):
                b = nodes[r][c]
                if c+1<cols:
                    b2 = nodes[r][c+1]
                    spring = pymunk.DampedSpring(b,b2,(0,0),(0,0), spacing, CLOTH_STIFFNESS, CLOTH_DAMPING)
                    self.space.add(spring); springs.append(spring)
                if r+1<rows:
                    b2 = nodes[r+1][c]
                    spring = pymunk.DampedSpring(b,b2,(0,0),(0,0), spacing, CLOTH_STIFFNESS, CLOTH_DAMPING)
                    self.space.add(spring); springs.append(spring)
        self.cloth={'nodes':nodes,'springs':springs,'bodies':bodies}

    def create_soft_grab(self, hand_id, fidx, world_pt, target_body):
        key=(hand_id,fidx,id(target_body))
        if key in self.grab_data: return key
        try:
            target_body.velocity=(0,0); target_body.angular_velocity=0
        except: pass
        finger_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC); finger_body.position=world_pt
        self.space.add(finger_body)
        try:
            anchor_on_target = target_body.world_to_local(world_pt)
        except:
            anchor_on_target = (0,0)
        spring = pymunk.DampedSpring(target_body, finger_body, anchor_on_target, (0,0), 0.0, 1200.0, 120.0)
        spring.max_force = 1e6
        self.space.add(spring)
        rotary = pymunk.DampedRotarySpring(target_body, finger_body, 0, 80, 8)
        rotary.max_force = 1e6
        self.space.add(rotary)
        self.grab_data[key] = {'spring':spring,'rotary':rotary,'finger_body':finger_body,'target':target_body}
        self.grabbed_keys.add(key)
        return key

    def remove_grab(self, key):
        if key not in self.grab_data: return
        data = self.grab_data.pop(key)
        try:
            if data.get('spring') in self.space.constraints: self.space.remove(data['spring'])
        except: pass
        try:
            if data.get('rotary') in self.space.constraints: self.space.remove(data['rotary'])
        except: pass
        try:
            fb = data.get('finger_body')
            if fb in self.space.bodies: self.space.remove(fb)
        except: pass
        self.grabbed_keys.discard(key)

    def ragdoll_target_under_point(self, pt):
        for name,hb in self.ragdoll['hitboxes'].items():
            if hb.point_query(pt).distance <= 0:
                return self.ragdoll['parts'][name], ('rag', name)
        return None, None

    def cloth_node_under_point(self, pt):
        for r in range(len(self.cloth['nodes'])):
            for c in range(len(self.cloth['nodes'][0])):
                node = self.cloth['nodes'][r][c]
                if math.hypot(node.position.x - pt[0], node.position.y - pt[1]) < 12:
                    return node, ('cloth', (r,c))
        return None, None

    def process_hands(self):
        # read camera and update smoothed_per_hand (map into physics coords [0..WIN_W, 0..WIN_H])
        if self.cap is None or not self.cap.isOpened() or self.hands is None:
            # clear smoothed to avoid ghosting
            self.smoothed_per_hand.clear()
            return []
        success, frame = self.cap.read()
        if not success:
            self.smoothed_per_hand.clear()
            return []
        frame = cv2.resize(frame, (CAM_W, CAM_H))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            results = self.hands.process(frame_rgb)
        except Exception as e:
            results = None
        detected = []
        if results and results.multi_hand_landmarks:
            seen_hids = set()
            for hid, hand_landmarks in enumerate(results.multi_hand_landmarks):
                seen_hids.add(hid)
                if hid not in self.smoothed_per_hand:
                    self.smoothed_per_hand[hid] = [None]*21
                for i in range(21):
                    lm = hand_landmarks.landmark[i]
                    px = lm.x * CAM_W; py = lm.y * CAM_H; pz = lm.z
                    # map normalized camera coords to physics world coords
                    nx = px / CAM_W; ny = py / CAM_H
                    gx = nx * WIN_W
                    gy = ny * WIN_H
                    nz = clamp(-pz, -0.6, 0.6); nz = (nz + 0.6)/1.2
                    old = self.smoothed_per_hand[hid][i]
                    if old is None:
                        self.smoothed_per_hand[hid][i] = (gx,gy,nz)
                    else:
                        ox,oy,oz = old
                        self.smoothed_per_hand[hid][i] = (0.6*gx + 0.4*ox, 0.6*gy + 0.4*oy, 0.6*nz + 0.4*oz)
                detected.append((hid, self.smoothed_per_hand[hid]))
            # remove any smoothed entries for hands not seen this frame (prevent ghost duplicates)
            for existing in list(self.smoothed_per_hand.keys()):
                if existing not in seen_hids:
                    del self.smoothed_per_hand[existing]
        else:
            # no hands detected: clear to avoid lingering ghosts
            self.smoothed_per_hand.clear()
        return detected

    def step(self, dt, collect_zone_rect=None):
        detected = self.process_hands()
        # update visual hand positions with simple inertia smoothing
        alpha = 1.0 - math.exp(-dt / INERTIA_TAU) if dt > 0 else 1.0
        for hid, landmarks in list(self.smoothed_per_hand.items()):
            if hid not in self.visual_hands:
                self.visual_hands[hid] = [None]*len(landmarks)
            for i, lm in enumerate(landmarks):
                if lm is None:
                    self.visual_hands[hid][i] = None
                    continue
                vx = self.visual_hands[hid][i]
                tx, ty, tz = lm
                if vx is None:
                    self.visual_hands[hid][i] = (tx, ty, tz)
                else:
                    vx_x, vx_y, vx_z = vx
                    nx = vx_x + (tx - vx_x) * alpha
                    ny = vx_y + (ty - vx_y) * alpha
                    nz = vx_z + (tz - vx_z) * alpha
                    self.visual_hands[hid][i] = (nx, ny, nz)
        for existing in list(self.visual_hands.keys()):
            if existing not in self.smoothed_per_hand:
                del self.visual_hands[existing]

        should_be_touching = set()
        HAND_CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                            (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
                            (0,17),(17,18),(18,19),(19,20)]
        FINGERTIP_INDICES = [4,8,12,16,20]
        PIP_INDICES = [3,6,10,14,18]
        for hid, pts in detected:
            for tip_idx, pip_idx in zip(FINGERTIP_INDICES, PIP_INDICES):
                if pts[tip_idx] is None or pts[pip_idx] is None: continue
                tx,ty,tz = pts[tip_idx]; px,py,pz = pts[pip_idx]
                raw_dist = math.hypot(tx-px, ty-py)
                diag = math.hypot(WIN_W, WIN_H)
                norm_raw = raw_dist/diag
                curled = norm_raw < FINGER_CURL_THRESHOLD
                target_body, target_id = self.ragdoll_target_under_point((tx,ty))
                cloth_node, cloth_id = self.cloth_node_under_point((tx,ty))
                if curled:
                    if target_body is not None and math.hypot(tx - target_body.position.x, ty - target_body.position.y) < FINGER_TOUCH_DISTANCE:
                        should_be_touching.add((hid, tip_idx, ('rag', target_id[1])))
                    elif cloth_node is not None and math.hypot(tx - cloth_node.position.x, ty - cloth_node.position.y) < FINGER_TOUCH_DISTANCE:
                        should_be_touching.add((hid, tip_idx, ('cloth', cloth_id[1])))
                    else:
                        if self.box_body is not None:
                            bx,by = self.box_body.position.x, self.box_body.position.y
                            if math.hypot(tx - bx, ty - by) < FINGER_TOUCH_DISTANCE:
                                should_be_touching.add((hid, tip_idx, ('box', None)))
        # sync grabs
        for key in list(self.grab_data.keys()):
            hid_k, fidx_k, target_uid = key
            still = False
            for cand in should_be_touching:
                if cand[0]==hid_k and cand[1]==fidx_k:
                    still = True; break
            if not still:
                self.remove_grab(key)
        for hid, tip_idx, target in should_be_touching:
            if target[0]=='box':
                target_body = self.box_body
            elif target[0]=='rag':
                part_name = target[1]; target_body = self.ragdoll['parts'][part_name]
            elif target[0]=='cloth':
                r,c = target[1]; target_body = self.cloth['nodes'][r][c]
            else:
                continue
            key = (hid, tip_idx, id(target_body))
            if key not in self.grab_data:
                if hid in self.smoothed_per_hand and self.smoothed_per_hand[hid][tip_idx] is not None:
                    tx,ty,tz = self.smoothed_per_hand[hid][tip_idx]
                    self.create_soft_grab(hid, tip_idx, (tx,ty), target_body)
        # update finger bodies
        for key,data in list(self.grab_data.items()):
            hid = key[0]; fidx = key[1]
            if hid in self.smoothed_per_hand and self.smoothed_per_hand[hid][fidx] is not None:
                tx,ty,tz = self.smoothed_per_hand[hid][fidx]
                fb = data.get('finger_body')
                if fb is not None: fb.position = (tx,ty)
            else:
                self.remove_grab(key)
        # physics stepping
        sub_dt = dt / PHYS_SUBSTEPS
        for _ in range(PHYS_SUBSTEPS):
            self.space.step(sub_dt)
        # clamp velocities & positions
        for b in list(self.space.bodies):
            if hasattr(b, "velocity"):
                vx,vy = b.velocity
                spd = math.hypot(vx,vy)
                if spd > MAX_NODE_SPEED:
                    factor = MAX_NODE_SPEED / (spd + 1e-6)
                    b.velocity = (vx*factor, vy*factor)
            if hasattr(b, "position"):
                x,y = b.position
                x = max(2, min(WIN_W-2, x))
                y = max(2, min(WIN_H-2, y))
                b.position = (x,y)
        # collection: map collect_zone_rect (main window coords) to physics coords
        self.collected_this_step = []
        if collect_zone_rect is not None:
            # translate to mini local coordinates
            mx = collect_zone_rect.left - self.mini_rect.left
            my = collect_zone_rect.top - self.mini_rect.top
            mw = collect_zone_rect.width; mh = collect_zone_rect.height
            # scale factor from mini surface to physics world
            sx = WIN_W / float(self.mini_rect.width)
            sy = WIN_H / float(self.mini_rect.height)
            phys_rect = pygame.Rect(int(mx * sx), int(my * sy), int(mw * sx), int(mh * sy))
            # check box
            if self.box_body is not None:
                bx,by = self.box_body.position
                if phys_rect.collidepoint(int(bx), int(by)):
                    self.collected_this_step.append('box')
                    for s in list(self.box_body.shapes):
                        try: self.space.remove(s)
                        except: pass
                    if self.box_body in self.space.bodies:
                        try: self.space.remove(self.box_body)
                        except: pass
                    self.box_body = None
            # ragdoll
            human_collected = False
            for name, part in list(self.ragdoll['parts'].items()):
                px,py = part.position
                if phys_rect.collidepoint(int(px), int(py)):
                    human_collected = True; break
            if human_collected and 'human' not in self.collected:
                self.collected_this_step.append('human')
                for name,part in list(self.ragdoll['parts'].items()):
                    for s in list(part.shapes):
                        try: self.space.remove(s)
                        except: pass
                    try: self.space.remove(part)
                    except: pass
                for name,s in list(self.ragdoll['hitboxes'].items()):
                    try: self.space.remove(s)
                    except: pass
                self.ragdoll = {'parts':{},'hitboxes':{}}
            # cloth
            cloth_collected = False
            for r in range(len(self.cloth['nodes'])):
                for c in range(len(self.cloth['nodes'][0])):
                    node = self.cloth['nodes'][r][c]
                    if phys_rect.collidepoint(int(node.position.x), int(node.position.y)):
                        cloth_collected = True; break
                if cloth_collected: break
            if cloth_collected and 'cloth' not in self.collected:
                self.collected_this_step.append('cloth')
                for b in list(self.cloth['bodies']):
                    for s in list(b.shapes):
                        try: self.space.remove(s)
                        except: pass
                    try: self.space.remove(b)
                    except: pass
                for sp in list(self.cloth['springs']):
                    try: self.space.remove(sp)
                    except: pass
                self.cloth = {'nodes':[],'springs':[],'bodies':[]}
        for it in self.collected_this_step:
            self.collected.add(it)
        return list(self.collected_this_step)

    def draw(self, surface):
        # render physics into tmp surface sized WIN_W x WIN_H, then scale to mini_rect
        tmp = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        opts = pymunk.pygame_util.DrawOptions(tmp)
        self.space.debug_draw(opts)
        # draw hand skeletons (coordinates currently in physics coords)
        if self.smoothed_per_hand:
            for hid, pts in list(self.visual_hands.items() if getattr(self,'visual_hands',None) is not None else self.smoothed_per_hand.items()):
                HAND_CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                                    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
                                    (0,17),(17,18),(18,19),(19,20)]
                for a,b in HAND_CONNECTIONS:
                    if pts[a] is None or pts[b] is None: continue
                    xa,ya,_ = pts[a]; xb,yb,_ = pts[b]
                    pygame.draw.line(tmp, (30,200,220), (int(xa), int(ya)), (int(xb), int(yb)), 4)
                for i in [4,8,12,16,20]:
                    if pts[i] is None: continue
                    x,y,_ = pts[i]
                    pygame.draw.circle(tmp, (255,80,80), (int(x), int(y)), 6)
        # camera preview
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                preview_h = int(self.mini_rect.height * 0.25)
                preview_w = int(preview_h * (CAM_W / CAM_H))
                frame = cv2.resize(frame, (preview_w, preview_h))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                surf = pygame.surfarray.make_surface(frame.swapaxes(0,1))
                px = WIN_W - preview_w - 10; py = 6
                tmp.blit(surf, (px, py))
                pygame.draw.rect(tmp, (200,200,200), (px,py,preview_w,preview_h), 2)
        # scale tmp to mini_rect size
        scaled = pygame.transform.smoothscale(tmp, (self.mini_rect.width, self.mini_rect.height))
        surface.blit(scaled, self.mini_rect.topleft)

    def reset(self, kinds=None, view_only=False):
        self.init_scene()
        self.collected_this_step = []
        self.view_only = view_only
        if kinds is not None:
            if 'box' not in kinds and self.box_body is not None:
                for s in list(self.box_body.shapes):
                    try: self.space.remove(s)
                    except: pass
                try: self.space.remove(self.box_body)
                except: pass
                self.box_body = None
            if 'human' not in kinds and self.ragdoll and self.ragdoll.get('parts'):
                for name,part in list(self.ragdoll['parts'].items()):
                    for s in list(part.shapes):
                        try: self.space.remove(s)
                        except: pass
                    try: self.space.remove(part)
                    except: pass
                for name,s in list(self.ragdoll['hitboxes'].items()):
                    try: self.space.remove(s)
                    except: pass
                self.ragdoll = {'parts':{},'hitboxes':{}}
            if 'cloth' not in kinds and self.cloth and self.cloth.get('bodies'):
                for b in list(self.cloth['bodies']):
                    for s in list(b.shapes):
                        try: self.space.remove(s)
                        except: pass
                    try: self.space.remove(b)
                    except: pass
                for sp in list(self.cloth['springs']):
                    try: self.space.remove(sp)
                    except: pass
                self.cloth = {'nodes':[],'springs':[],'bodies':[]}

    def close(self):
        try:
            if self.cap is not None:
                self.cap.release()
        except: pass
        try:
            if self.hands is not None:
                self.hands.close()
        except: pass
