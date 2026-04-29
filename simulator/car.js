import * as THREE from 'three';

// Mecanum TurboPi-like car. 3-DOF holonomic motion.
//
// Action vector convention (matches what the neural network outputs):
//   vx     forward (+) / backward (-) speed in body frame
//   vy     strafe right (+) / strafe left (-) in screen / camera frame
//   omega  yaw right (+) / yaw left (-) in screen / camera frame
//
// World update each frame:
//   pos.x += ( vx*sin(h) - vy*cos(h) ) * dt
//   pos.z += ( vx*cos(h) + vy*sin(h) ) * dt
//   h     -= omega * dt

const MAX_VX = 1.2;     // m/s forward
const MAX_VY = 1.0;     // m/s strafe
const MAX_OMEGA = 1.8;  // rad/s yaw
const ACCEL = 6.0;      // how fast inputs ramp up/down (1/s)

// Car dimensions (TurboPi proportions, scaled up to ~1m for visibility)
const CHASSIS_W = 0.60;
const CHASSIS_H = 0.06;
const CHASSIS_L = 0.80;
const WHEEL_R   = 0.10;
const WHEEL_T   = 0.06;

export class MecanumCar {
  constructor(scene) {
    this.scene = scene;

    // Pose
    this.position = new THREE.Vector3(0, 0, 0);
    this.heading  = 0;  // Three.js Y rotation angle

    // Current applied (smoothed) action
    this.vx    = 0;
    this.vy    = 0;
    this.omega = 0;

    // Target action (set by keyboard or by inference)
    this.targetVx    = 0;
    this.targetVy    = 0;
    this.targetOmega = 0;

    // True when the last target came from setAction() (inference), so the
    // update loop should hold it instead of zeroing it out on "no keys".
    this._externalAction = false;

    // Pressed key state for teleop
    this.keys = { w: false, s: false, a: false, d: false, q: false, e: false, brake: false };

    // Build mesh
    this.group = new THREE.Group();
    this._buildMesh();
    scene.add(this.group);

    this._setupInput();
  }

  _buildMesh() {
    // ---- Chassis: dark aluminum plate ----
    const chassisGeo = new THREE.BoxGeometry(CHASSIS_W, CHASSIS_H, CHASSIS_L);
    const chassisMat = new THREE.MeshBasicMaterial({ color: 0x2a2a2e });
    const chassis = new THREE.Mesh(chassisGeo, chassisMat);
    chassis.position.y = WHEEL_R + CHASSIS_H / 2;
    this.group.add(chassis);

    // Thin top plate
    const topPlateGeo = new THREE.BoxGeometry(CHASSIS_W * 0.92, 0.01, CHASSIS_L * 0.92);
    const topPlate = new THREE.Mesh(topPlateGeo, new THREE.MeshBasicMaterial({ color: 0x3a3a40 }));
    topPlate.position.y = WHEEL_R + CHASSIS_H + 0.01;
    this.group.add(topPlate);

    // ---- Raspberry Pi board on top (small green PCB) ----
    const piGeo = new THREE.BoxGeometry(0.30, 0.025, 0.40);
    const pi = new THREE.Mesh(piGeo, new THREE.MeshBasicMaterial({ color: 0x0a5a30 }));
    pi.position.set(0, WHEEL_R + CHASSIS_H + 0.025, 0);
    this.group.add(pi);

    // Tiny silver Pi heatsink for visual character
    const hsGeo = new THREE.BoxGeometry(0.06, 0.02, 0.06);
    const hs = new THREE.Mesh(hsGeo, new THREE.MeshBasicMaterial({ color: 0xb0b0b0 }));
    hs.position.set(-0.05, WHEEL_R + CHASSIS_H + 0.05, 0.05);
    this.group.add(hs);

    // ---- Camera mast (thin black pole) ----
    const mastGeo = new THREE.CylinderGeometry(0.012, 0.012, 0.22, 6);
    const mast = new THREE.Mesh(mastGeo, new THREE.MeshBasicMaterial({ color: 0x101010 }));
    mast.position.set(0, WHEEL_R + CHASSIS_H + 0.03 + 0.11, CHASSIS_L / 2 - 0.10);
    this.group.add(mast);

    // ---- Camera box on top of mast (dark gray, slightly forward-facing) ----
    const camGeo = new THREE.BoxGeometry(0.08, 0.05, 0.06);
    const cam = new THREE.Mesh(camGeo, new THREE.MeshBasicMaterial({ color: 0x18181c }));
    cam.position.set(0, WHEEL_R + CHASSIS_H + 0.03 + 0.22, CHASSIS_L / 2 - 0.10);
    this.group.add(cam);
    // Tiny lens
    const lensGeo = new THREE.CylinderGeometry(0.018, 0.018, 0.012, 8);
    const lens = new THREE.Mesh(lensGeo, new THREE.MeshBasicMaterial({ color: 0x66ccff }));
    lens.rotation.x = Math.PI / 2;
    lens.position.set(0, WHEEL_R + CHASSIS_H + 0.03 + 0.22, CHASSIS_L / 2 - 0.10 + 0.035);
    this.group.add(lens);

    this._cameraLocalPos = new THREE.Vector3(
      0,
      WHEEL_R + CHASSIS_H + 0.03 + 0.22,
      CHASSIS_L / 2 - 0.10 + 0.04
    );

    // ---- 4 mecanum wheels at corners ----
    const wheelPositions = [
      { x: -CHASSIS_W / 2 - WHEEL_T / 2, z:  CHASSIS_L / 2 - 0.12, side:  1 }, // FL
      { x:  CHASSIS_W / 2 + WHEEL_T / 2, z:  CHASSIS_L / 2 - 0.12, side: -1 }, // FR
      { x: -CHASSIS_W / 2 - WHEEL_T / 2, z: -CHASSIS_L / 2 + 0.12, side: -1 }, // RL
      { x:  CHASSIS_W / 2 + WHEEL_T / 2, z: -CHASSIS_L / 2 + 0.12, side:  1 }, // RR
    ];

    // Per-wheel sign coefficients for inverse mecanum kinematics. For a
    // standard 4-wheel mecanum at position (x, z) with chassis velocity
    // (vx fwd, vy strafe, omega yaw), wheel hub angular speed is:
    //   omega_i = (1/r) * ( vx + sx * vy + (sw_fl/sw_fr...) * omega * L )
    // We pre-bake the per-wheel signs here so the per-frame update is just
    // three multiply-adds per wheel.
    //
    // Convention (matching wheelPositions order):
    //   FL: vx + vy + omega*K
    //   FR: vx - vy - omega*K
    //   RL: vx - vy + omega*K
    //   RR: vx + vy - omega*K
    const wheelSigns = [
      { sy:  1, so:  1 }, // FL
      { sy: -1, so: -1 }, // FR
      { sy: -1, so:  1 }, // RL
      { sy:  1, so: -1 }, // RR
    ];

    this.wheels = [];
    for (let i = 0; i < wheelPositions.length; i++) {
      const wp = wheelPositions[i];
      const wheel = this._buildMecanumWheel(wp.side);
      wheel.position.set(wp.x, WHEEL_R, wp.z);
      wheel.userData.sy = wheelSigns[i].sy;
      wheel.userData.so = wheelSigns[i].so;
      this.group.add(wheel);
      this.wheels.push(wheel);
    }

    // Forward-direction marker (small headlight pair so the car has a clear "front")
    const hlMat = new THREE.MeshBasicMaterial({ color: 0xfff2a8 });
    for (const sx of [-0.18, 0.18]) {
      const hl = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.025, 0.02), hlMat);
      hl.position.set(sx, WHEEL_R + 0.02, CHASSIS_L / 2 + 0.005);
      this.group.add(hl);
    }
  }

  _buildMecanumWheel(rollerSide) {
    // A mecanum wheel = black hub cylinder + a few diagonal "rollers" around
    // its outer face. rollerSide flips the diagonal direction so left-side and
    // right-side wheels look mirrored, like a real mecanum set.
    const wheel = new THREE.Group();

    const hubGeo = new THREE.CylinderGeometry(WHEEL_R, WHEEL_R, WHEEL_T, 12);
    const hubMat = new THREE.MeshBasicMaterial({ color: 0x141416 });
    const hub = new THREE.Mesh(hubGeo, hubMat);
    hub.rotation.z = Math.PI / 2;
    wheel.add(hub);

    // Hub cap
    const capMat = new THREE.MeshBasicMaterial({ color: 0xc0c0c0 });
    const capGeo = new THREE.CylinderGeometry(WHEEL_R * 0.3, WHEEL_R * 0.3, WHEEL_T + 0.002, 8);
    const cap = new THREE.Mesh(capGeo, capMat);
    cap.rotation.z = Math.PI / 2;
    wheel.add(cap);

    // 6 small diagonal rollers around the wheel (visual signature of mecanum)
    const rollerMat = new THREE.MeshBasicMaterial({ color: 0xd4a017 });
    const nRollers = 6;
    for (let i = 0; i < nRollers; i++) {
      const theta = (i / nRollers) * Math.PI * 2;
      const r = WHEEL_R * 0.78;
      const rollerGeo = new THREE.BoxGeometry(WHEEL_T + 0.005, 0.018, 0.05);
      const roller = new THREE.Mesh(rollerGeo, rollerMat);
      roller.position.set(0, Math.sin(theta) * r, Math.cos(theta) * r);
      // Tilt diagonally — sign flipped per side so the two sides are mirrored
      roller.rotation.x = (Math.PI / 4) * rollerSide;
      wheel.add(roller);
    }

    return wheel;
  }

  // ---------- Input ----------

  _setupInput() {
    this._keydownHandler = (e) => this._handleKey(e.code, true);
    this._keyupHandler   = (e) => this._handleKey(e.code, false);
    window.addEventListener('keydown', this._keydownHandler);
    window.addEventListener('keyup',   this._keyupHandler);
  }

  dispose() {
    window.removeEventListener('keydown', this._keydownHandler);
    window.removeEventListener('keyup',   this._keyupHandler);
  }

  _handleKey(code, pressed) {
    // Ignore key presses while typing in an input field
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    switch (code) {
      case 'KeyW': this.keys.w = pressed; break;
      case 'KeyS': this.keys.s = pressed; break;
      case 'KeyA': this.keys.a = pressed; break;
      case 'KeyD': this.keys.d = pressed; break;
      case 'KeyQ': this.keys.q = pressed; break;
      case 'KeyE': this.keys.e = pressed; break;
      case 'Space': this.keys.brake = pressed; break;
    }
  }

  // Programmatic control (used by inference)
  setAction(vx, vy, omega) {
    this.targetVx    = vx;
    this.targetVy    = vy;
    this.targetOmega = omega;
    this._externalAction = true;
  }

  // ---------- Update ----------

  update(dt) {
    if (dt <= 0) return;
    // Cap dt at 0.1s instead of dropping the frame entirely. The cap prevents
    // huge position jumps after tab-switches, but still lets the car integrate
    // a single 100ms step on slow frames (e.g. when JS inference takes
    // 100-200ms per call). Dropping the whole update would freeze the car.
    if (dt > 0.1) dt = 0.1;

    // Compute target from teleop keys. In inference mode setAction() is called
    // every frame and sets _externalAction=true so we keep its target. In teleop
    // mode, releasing all keys must zero the target so the car actually stops.
    if (this.keys.brake) {
      this.targetVx = 0;
      this.targetVy = 0;
      this.targetOmega = 0;
      this._externalAction = false;
    } else if (this.keys.w || this.keys.s || this.keys.a || this.keys.d || this.keys.q || this.keys.e) {
      let tx = 0, ty = 0, tw = 0;
      if (this.keys.w) tx += MAX_VX;
      if (this.keys.s) tx -= MAX_VX;
      if (this.keys.a) ty -= MAX_VY;     // strafe LEFT (visual)
      if (this.keys.d) ty += MAX_VY;     // strafe RIGHT (visual)
      if (this.keys.q) tw -= MAX_OMEGA;  // yaw LEFT (visual)
      if (this.keys.e) tw += MAX_OMEGA;  // yaw RIGHT (visual)
      this.targetVx = tx;
      this.targetVy = ty;
      this.targetOmega = tw;
      this._externalAction = false;
    } else if (!this._externalAction) {
      // Teleop with no keys held: stop. (Inference action would have set
      // _externalAction=true and is left alone.)
      this.targetVx = 0;
      this.targetVy = 0;
      this.targetOmega = 0;
    }

    // Smooth ramping toward target
    const blend = 1 - Math.exp(-ACCEL * dt);
    this.vx    += (this.targetVx    - this.vx)    * blend;
    this.vy    += (this.targetVy    - this.vy)    * blend;
    this.omega += (this.targetOmega - this.omega) * blend;

    // Snap small values to zero so the car comes to a clean stop
    if (Math.abs(this.vx)    < 0.005) this.vx = 0;
    if (Math.abs(this.vy)    < 0.005) this.vy = 0;
    if (Math.abs(this.omega) < 0.01)  this.omega = 0;

    // Holonomic body-to-world velocity
    const sin = Math.sin(this.heading);
    const cos = Math.cos(this.heading);
    this.position.x += ( this.vx * sin - this.vy * cos) * dt;
    this.position.z += ( this.vx * cos + this.vy * sin) * dt;
    // Three.js Y rotation is CW from above, but omega>0 means CCW, so subtract
    this.heading    -= this.omega * dt;

    // Sync mesh
    this.group.position.copy(this.position);
    this.group.rotation.y = this.heading;

    // Spin wheels using mecanum inverse kinematics so strafing and yawing
    // also turn the hubs (not just forward motion). The kinematic factor for
    // yaw is the wheelbase half-sum L = (CHASSIS_W + CHASSIS_L) / 2; an exact
    // value isn't important here since this is purely visual.
    const L = (CHASSIS_W + CHASSIS_L) / 2;
    const SPIN_GAIN = 1.6;  // visual exaggeration so the motion reads clearly
    for (const wheel of this.wheels) {
      const sy = wheel.userData.sy;
      const so = wheel.userData.so;
      const wheelLinear = this.vx + sy * this.vy + so * this.omega * L;
      wheel.rotation.x += (wheelLinear / WHEEL_R) * dt * SPIN_GAIN;
    }
  }

  // Reset target action (called when leaving inference / pressing brake)
  clearAction() {
    this.targetVx = 0;
    this.targetVy = 0;
    this.targetOmega = 0;
    this._externalAction = false;
  }

  // ---------- Cameras ----------

  getFPCameraPosition() {
    // Camera roughly at the on-board camera box, looking forward
    const local = this._cameraLocalPos.clone();
    local.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.heading);
    return this.position.clone().add(local);
  }

  getFPCameraLookAt() {
    // Aim well downward so the white tape on the floor stays in frame even
    // when the car is mid-turn at a corner. Pitch ~ atan2(0.40, 0.60) ~ 33 deg.
    const local = new THREE.Vector3(0, this._cameraLocalPos.y - 0.40, this._cameraLocalPos.z + 0.60);
    local.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.heading);
    return this.position.clone().add(local);
  }

  getTPCameraPosition() {
    const local = new THREE.Vector3(0, 1.5, -2.2);
    local.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.heading);
    return this.position.clone().add(local);
  }

  getTPCameraLookAt() {
    const local = new THREE.Vector3(0, 0.2, 0.6);
    local.applyAxisAngle(new THREE.Vector3(0, 1, 0), this.heading);
    return this.position.clone().add(local);
  }

  // ---------- State ----------

  getState() {
    return {
      position: { x: this.position.x, y: this.position.y, z: this.position.z },
      heading: this.heading,
      vx: this.vx,
      vy: this.vy,
      omega: this.omega,
    };
  }

  reset(position, heading) {
    this.position.copy(position);
    this.heading = heading;
    this.vx = this.vy = this.omega = 0;
    this.targetVx = this.targetVy = this.targetOmega = 0;
    this._externalAction = false;
    this.keys = { w: false, s: false, a: false, d: false, q: false, e: false, brake: false };
    this.group.position.copy(this.position);
    this.group.rotation.y = this.heading;
  }
}

// Export limits so other modules can clamp model output to the same range
export const ACTION_LIMITS = { MAX_VX, MAX_VY, MAX_OMEGA };
