import * as THREE from 'three';

// Figure-8 track environment.
//
// Two squares share a center vertical edge, forming a figure-8. The car
// starts at the bottom of the center divider heading north. At the top
// junction, the language intent resolves which way to turn:
//
//   Intent 0 ("Turn left"):  left at top → counterclockwise around left square
//   Intent 1 ("Turn right"): right at top → clockwise around right square
//
// Both loops return to the bottom of the center divider heading north,
// ready for another lap. The visual input at the junction is *identical*
// for both intents — the only difference is the language conditioning.
// This is the pedagogical point of the experiment.
//
// Track geometry (top-down, +X = east, +Z = north):
//
//   +--------+--------+
//   |        |        |
//   |  LEFT  | RIGHT  |
//   |        |        |
//   +--------+--------+
//       -SQ   0   +SQ
//
// Tape = outer rectangle + center vertical divider.

const FLOOR_SIZE    = 60;
const SQUARE_SIZE   = 8.0;    // each half is 8m wide → total width 16m
const TRACK_HALF_H  = SQUARE_SIZE / 2;  // 4m half-height
const STRIP_W       = 0.50;  // tape width (m)
const STRIP_Y       = 0.01;  // just above floor
const SAFE_RADIUS   = 12;    // decor placement ring

export class Figure8Env {
  constructor(scene) {
    this.scene = scene;
    this.squareSize = SQUARE_SIZE;
    this.stripWidth = STRIP_W;
    this._build();
  }

  _build() {
    // ---- Sky + fog ----
    const skyColor = new THREE.Color(0x6b7a96);
    this.scene.background = skyColor;
    this.scene.fog = new THREE.Fog(skyColor, 30, 70);

    // ---- Floor ----
    const floorGeo = new THREE.PlaneGeometry(FLOOR_SIZE, FLOOR_SIZE);
    const floorMat = new THREE.MeshBasicMaterial({ color: 0x474d5a });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    this.scene.add(floor);

    // ---- Tape ----
    const tapeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });

    // Horizontal strips (top + bottom, full width = 2 * SQUARE_SIZE)
    const hGeo = new THREE.PlaneGeometry(2 * SQUARE_SIZE + STRIP_W, STRIP_W);

    const top = new THREE.Mesh(hGeo, tapeMat);
    top.rotation.x = -Math.PI / 2;
    top.position.set(0, STRIP_Y, +TRACK_HALF_H);
    this.scene.add(top);

    const bot = new THREE.Mesh(hGeo, tapeMat);
    bot.rotation.x = -Math.PI / 2;
    bot.position.set(0, STRIP_Y, -TRACK_HALF_H);
    this.scene.add(bot);

    // Vertical strips (left wall, right wall, center divider)
    const vGeo = new THREE.PlaneGeometry(STRIP_W, 2 * TRACK_HALF_H + STRIP_W);

    const leftWall = new THREE.Mesh(vGeo, tapeMat);
    leftWall.rotation.x = -Math.PI / 2;
    leftWall.position.set(-SQUARE_SIZE, STRIP_Y, 0);
    this.scene.add(leftWall);

    const rightWall = new THREE.Mesh(vGeo, tapeMat);
    rightWall.rotation.x = -Math.PI / 2;
    rightWall.position.set(+SQUARE_SIZE, STRIP_Y, 0);
    this.scene.add(rightWall);

    const center = new THREE.Mesh(vGeo, tapeMat);
    center.rotation.x = -Math.PI / 2;
    center.position.set(0, STRIP_Y, 0);
    this.scene.add(center);

    // ---- Decor (outside the track) ----
    this._addDecor();

    // ---- Lighting ----
    const ambient = new THREE.AmbientLight(0xffffff, 0.4);
    this.scene.add(ambient);
  }

  _addDecor() {
    const crateMat  = new THREE.MeshBasicMaterial({ color: 0x9c6a3a });
    const crateGeo  = new THREE.BoxGeometry(0.7, 0.7, 0.7);
    const coneMat   = new THREE.MeshBasicMaterial({ color: 0xee7a3a });
    const coneGeo   = new THREE.ConeGeometry(0.22, 0.55, 10);
    const pillarMat = new THREE.MeshBasicMaterial({ color: 0x707888 });
    const pillarGeo = new THREE.CylinderGeometry(0.35, 0.35, 2.2, 10);

    const crates = [
      [12, 0.35, 6], [-12, 0.35, -6], [14, 0.35, -3],
      [-14, 0.35, 3], [0, 0.35, 10], [0, 0.35, -10],
    ];
    for (const [x, y, z] of crates) {
      if (Math.abs(x) < SQUARE_SIZE + 2 && Math.abs(z) < TRACK_HALF_H + 2) continue;
      const m = new THREE.Mesh(crateGeo, crateMat);
      m.position.set(x, y, z);
      m.rotation.y = (x * 0.3 + z * 0.7) % Math.PI;
      this.scene.add(m);
    }

    const cones = [
      [11, 0.275, -7], [-11, 0.275, 7], [10, 0.275, 3],
      [-10, 0.275, -3], [5, 0.275, 8], [-5, 0.275, -8],
    ];
    for (const [x, y, z] of cones) {
      if (Math.abs(x) < SQUARE_SIZE + 1 && Math.abs(z) < TRACK_HALF_H + 1) continue;
      const m = new THREE.Mesh(coneGeo, coneMat);
      m.position.set(x, y, z);
      this.scene.add(m);
    }

    const pillars = [
      [18, 1.1, 10], [-18, 1.1, 10], [18, 1.1, -10],
      [-18, 1.1, -10], [0, 1.1, 15], [0, 1.1, -15],
    ];
    for (const [x, y, z] of pillars) {
      const m = new THREE.Mesh(pillarGeo, pillarMat);
      m.position.set(x, y, z);
      this.scene.add(m);
    }
  }

  // Start at bottom of center divider, heading north (+Z).
  getStartPosition() {
    return new THREE.Vector3(0, 0, -TRACK_HALF_H);
  }

  getStartHeading() {
    // heading=0 → facing +Z (north). That is what we want.
    return 0;
  }
}
