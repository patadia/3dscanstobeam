/**
 * Pure WebGL2 Z-Up Point Cloud + 3D BIM Geometry Overlay Renderer.
 * Zero external CDN dependencies so it runs cleanly offline on Windows.
 */

export const CANONICAL_COLORS = [
  [96, 165, 250],   // 0 ceiling
  [148, 163, 184],  // 1 floor
  [245, 158, 11],   // 2 wall
  [168, 85, 247],   // 3 beam
  [236, 72, 153],   // 4 column
  [56, 189, 248],   // 5 window
  [34, 197, 94],    // 6 door
  [217, 119, 6],    // 7 table
  [251, 146, 60],   // 8 chair
  [244, 114, 182],  // 9 sofa
  [163, 230, 53],   // 10 bookcase
  [45, 212, 191],   // 11 board
  [100, 116, 139],  // 12 clutter
];

const RAW_EXTENDED_PALETTE = [
  ...CANONICAL_COLORS,
  [59, 130, 246],
  [234, 179, 8],
  [16, 185, 129],
  [249, 115, 22],
  [139, 92, 246],
  [20, 184, 166],
  [244, 63, 94],
];

function mulberry32Color(idx) {
  if (idx < RAW_EXTENDED_PALETTE.length) return RAW_EXTENDED_PALETTE[idx];
  const h = ((idx * 137.508) % 360) / 360;
  const s = 0.68;
  const l = 0.56;
  const q = l + s - l * s;
  const p = 2 * l - q;
  const hue2rgb = (t) => {
    let tt = t;
    if (tt < 0) tt += 1;
    if (tt > 1) tt -= 1;
    if (tt < 1 / 6) return p + (q - p) * 6 * tt;
    if (tt < 1 / 2) return q;
    if (tt < 2 / 3) return p + (q - p) * (2 / 3 - tt) * 6;
    return p;
  };
  return [
    Math.round(hue2rgb(h + 1 / 3) * 255),
    Math.round(hue2rgb(h) * 255),
    Math.round(hue2rgb(h - 1 / 3) * 255),
  ];
}

function confidenceColor(cNorm) {
  // Red (low) -> Amber (mid) -> Emerald/Cyan (high)
  if (cNorm < 0.5) {
    const t = cNorm * 2;
    return [239, Math.round(68 + t * 90), Math.round(68 - t * 57)];
  }
  const t = (cNorm - 0.5) * 2;
  return [Math.round(245 - t * 211), Math.round(158 + t * 39), Math.round(11 + t * 83)];
}

function perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function lookAtZUp(eye, target) {
  const up = [0, 0, 1];
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz);
  if (len < 1e-6) {
    xx = 1; xy = 0; xz = 0;
  } else {
    xx /= len; xy /= len; xz /= len;
  }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mulMat4(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c += 1) {
    for (let r = 0; r < 4; r += 1) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

const PT_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aClassId;
uniform mat4 uMvp;
uniform float uPointSize;
uniform float uVisibleMask[16];
out vec3 vColor;
out float vVisible;
void main() {
  int cid = clamp(int(aClassId + 0.5), 0, 15);
  vVisible = uVisibleMask[cid];
  gl_Position = uMvp * vec4(aPos, 1.0);
  gl_PointSize = max(1.0, uPointSize * (vVisible > 0.5 ? 1.0 : 0.0));
  vColor = aColor;
}`;

const PT_FS = `#version 300 es
precision mediump float;
in vec3 vColor;
in float vVisible;
out vec4 outColor;
void main() {
  if (vVisible < 0.5) discard;
  vec2 c = gl_PointCoord - vec2(0.5);
  if (dot(c, c) > 0.25) discard;
  outColor = vec4(vColor, 1.0);
}`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
uniform mat4 uMvp;
out vec4 vColor;
void main() {
  gl_Position = uMvp * vec4(aPos, 1.0);
  vColor = aColor;
}`;

const LINE_FS = `#version 300 es
precision mediump float;
in vec4 vColor;
out vec4 outColor;
void main() {
  outColor = vColor;
}`;

export class PointCloudViewer3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
    this.camera = { yaw: -Math.PI / 4, pitch: 0.45, dist: 25, target: [0, 0, 1.2] };
    this.pointSize = 2.6;
    this.colorMode = "canonical";
    this.showOverlay = true;
    this.visibleMask = new Float32Array(16).fill(1.0);
    this.pointCount = 0;
    this.lineVertexCount = 0;
    this.triVertexCount = 0;
    this.preview = null;

    if (!this.gl) {
      this.ctx2d = canvas.getContext("2d");
      return;
    }

    this._initShaders();
    this._initBuffers();
    this._bindControls();
    this._renderLoop();
  }

  _compile(type, src) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh) || "Shader compile error");
    }
    return sh;
  }

  _program(vsSrc, fsSrc) {
    const gl = this.gl;
    const prog = gl.createProgram();
    gl.attachShader(prog, this._compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, this._compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || "Program link error");
    }
    return prog;
  }

  _initShaders() {
    this.ptProg = this._program(PT_VS, PT_FS);
    this.lineProg = this._program(LINE_VS, LINE_FS);
  }

  _initBuffers() {
    const gl = this.gl;
    this.ptVao = gl.createVertexArray();
    this.ptPosBuf = gl.createBuffer();
    this.ptColBuf = gl.createBuffer();
    this.ptClsBuf = gl.createBuffer();

    this.lineVao = gl.createVertexArray();
    this.lineBuf = gl.createBuffer();

    this.triVao = gl.createVertexArray();
    this.triBuf = gl.createBuffer();
  }

  _bindControls() {
    let dragging = false;
    let mode = "orbit";
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      mode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
      lastX = e.clientX;
      lastY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (mode === "orbit") {
        this.camera.yaw -= dx * 0.0065;
        this.camera.pitch = Math.max(-1.48, Math.min(1.48, this.camera.pitch + dy * 0.0065));
      } else {
        const scale = this.camera.dist * 0.0014;
        const rightX = -Math.sin(this.camera.yaw);
        const rightY = Math.cos(this.camera.yaw);
        this.camera.target[0] -= rightX * dx * scale;
        this.camera.target[1] -= rightY * dx * scale;
        this.camera.target[2] += dy * scale;
      }
      this.draw();
    });

    const endDrag = () => { dragging = false; };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.12 : 0.89;
      this.camera.dist = Math.max(0.8, Math.min(350, this.camera.dist * factor));
      this.draw();
    }, { passive: false });
  }

  setPreview(preview, { resetCamera = true } = {}) {
    this.preview = preview;
    if (!preview || !preview.points) return;

    if (resetCamera && preview.bounds) {
      this.resetCamera();
    }
    this._uploadPoints();
    this._uploadOverlay();
    this.draw();
  }

  resetCamera(preset = "iso") {
    if (!this.preview || !this.preview.bounds) return;
    const { min, max, center } = this.preview.bounds;
    const span = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) || 10;
    this.camera.target = [...center];
    this.camera.dist = Math.max(3, span * 0.85);
    if (preset === "top") {
      this.camera.yaw = -Math.PI / 2;
      this.camera.pitch = 1.46;
    } else if (preset === "front") {
      this.camera.yaw = -Math.PI / 2;
      this.camera.pitch = 0.06;
    } else {
      this.camera.yaw = -Math.PI * 0.75;
      this.camera.pitch = 0.52;
    }
    this.draw();
  }

  setColorMode(mode) {
    this.colorMode = mode;
    if (this.preview) {
      this._uploadColorsOnly();
      this.draw();
    }
  }

  setPointSize(size) {
    this.pointSize = size;
    this.draw();
  }

  setShowOverlay(flag) {
    this.showOverlay = Boolean(flag);
    this.draw();
  }

  setClassVisible(cid, visible) {
    if (cid >= 0 && cid < 16) {
      this.visibleMask[cid] = visible ? 1.0 : 0.0;
      this.draw();
    }
  }

  _buildColorArray() {
    const pts = this.preview.points;
    const n = pts.count;
    const cols = new Float32Array(n * 3);
    const rgb = pts.rgb;
    const canon = pts.canonical_label;
    const raw = pts.raw_label || canon;
    const conf = pts.confidence;

    for (let i = 0; i < n; i += 1) {
      let c;
      if (this.colorMode === "rgb") {
        c = [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]];
      } else if (this.colorMode === "raw") {
        c = mulberry32Color(raw[i]);
      } else if (this.colorMode === "confidence") {
        c = confidenceColor((conf ? conf[i] : 255) / 255.0);
      } else {
        c = CANONICAL_COLORS[canon[i] % CANONICAL_COLORS.length];
      }
      cols[i * 3] = c[0] / 255.0;
      cols[i * 3 + 1] = c[1] / 255.0;
      cols[i * 3 + 2] = c[2] / 255.0;
    }
    return cols;
  }

  _uploadColorsOnly() {
    if (!this.gl || !this.preview) return;
    const gl = this.gl;
    const cols = this._buildColorArray();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ptColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cols, gl.STATIC_DRAW);
  }

  _uploadPoints() {
    if (!this.gl || !this.preview) return;
    const gl = this.gl;
    const pts = this.preview.points;
    this.pointCount = pts.count;

    const posArr = new Float32Array(pts.xyz);
    const colArr = this._buildColorArray();
    const clsArr = new Float32Array(pts.canonical_label);

    gl.bindVertexArray(this.ptVao);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.ptPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, posArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.ptColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, colArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.ptClsBuf);
    gl.bufferData(gl.ARRAY_BUFFER, clsArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(null);
  }

  _uploadOverlay() {
    if (!this.gl || !this.preview) return;
    const gl = this.gl;
    const lineData = [];
    const triData = [];

    const pushLine = (a, b, r, g, bl, al) => {
      lineData.push(a[0], a[1], a[2], r, g, bl, al, b[0], b[1], b[2], r, g, bl, al);
    };

    const pushQuad = (a, b, c, d, r, g, bl, al) => {
      triData.push(
        a[0], a[1], a[2], r, g, bl, al,
        b[0], b[1], b[2], r, g, bl, al,
        c[0], c[1], c[2], r, g, bl, al,
        a[0], a[1], a[2], r, g, bl, al,
        c[0], c[1], c[2], r, g, bl, al,
        d[0], d[1], d[2], r, g, bl, al,
      );
    };

    // Coordinate reference grid at z_min
    const bounds = this.preview.bounds;
    if (bounds) {
      const z0 = bounds.min[2];
      const gx0 = Math.floor(bounds.min[0] / 2) * 2;
      const gx1 = Math.ceil(bounds.max[0] / 2) * 2;
      const gy0 = Math.floor(bounds.min[1] / 2) * 2;
      const gy1 = Math.ceil(bounds.max[1] / 2) * 2;
      for (let gx = gx0; gx <= gx1; gx += 2) {
        pushLine([gx, gy0, z0], [gx, gy1, z0], 0.18, 0.25, 0.36, 0.45);
      }
      for (let gy = gy0; gy <= gy1; gy += 2) {
        pushLine([gx0, gy, z0], [gx1, gy, z0], 0.18, 0.25, 0.36, 0.45);
      }
    }

    // Extracted walls as 3D bounding prisms + wireframes
    for (const w of this.preview.walls || []) {
      const [x1, y1, z1] = w.start_xyz;
      const [x2, y2] = w.end_xyz;
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy);
      if (len < 1e-4) continue;
      const nx = (-dy / len) * (w.thickness * 0.5);
      const ny = (dx / len) * (w.thickness * 0.5);
      const zTop = z1 + w.height;

      const b0 = [x1 - nx, y1 - ny, z1];
      const b1 = [x2 - nx, y2 - ny, z1];
      const b2 = [x2 + nx, y2 + ny, z1];
      const b3 = [x1 + nx, y1 + ny, z1];
      const t0 = [x1 - nx, y1 - ny, zTop];
      const t1 = [x2 - nx, y2 - ny, zTop];
      const t2 = [x2 + nx, y2 + ny, zTop];
      const t3 = [x1 + nx, y1 + ny, zTop];

      const isPass = w.qa_pct_within_2cm >= 90;
      const cr = isPass ? 0.13 : 0.96;
      const cg = isPass ? 0.77 : 0.62;
      const cb = isPass ? 0.40 : 0.08;

      pushLine(b0, b1, cr, cg, cb, 0.95);
      pushLine(b1, b2, cr, cg, cb, 0.95);
      pushLine(b2, b3, cr, cg, cb, 0.95);
      pushLine(b3, b0, cr, cg, cb, 0.95);
      pushLine(t0, t1, cr, cg, cb, 0.95);
      pushLine(t1, t2, cr, cg, cb, 0.95);
      pushLine(t2, t3, cr, cg, cb, 0.95);
      pushLine(t3, t0, cr, cg, cb, 0.95);
      pushLine(b0, t0, cr, cg, cb, 0.85);
      pushLine(b1, t1, cr, cg, cb, 0.85);
      pushLine(b2, t2, cr, cg, cb, 0.85);
      pushLine(b3, t3, cr, cg, cb, 0.85);

      pushQuad(b0, b1, t1, t0, cr, cg, cb, 0.12);
      pushQuad(b2, b3, t3, t2, cr, cg, cb, 0.12);
    }

    // Extracted door boxes
    const wallById = new Map((this.preview.walls || []).map((w) => [w.wall_id, w]));
    for (const d of this.preview.doors || []) {
      const host = wallById.get(d.host_wall_id);
      let ux = 1; let uy = 0;
      if (host) {
        const dx = host.end_xyz[0] - host.start_xyz[0];
        const dy = host.end_xyz[1] - host.start_xyz[1];
        const l = Math.hypot(dx, dy) || 1;
        ux = dx / l; uy = dy / l;
      }
      const [cx, cy, cz] = d.insertion_xyz;
      const hw = d.width * 0.5;
      const pL0 = [cx - ux * hw, cy - uy * hw, cz];
      const pR0 = [cx + ux * hw, cy + uy * hw, cz];
      const pL1 = [cx - ux * hw, cy - uy * hw, cz + d.height];
      const pR1 = [cx + ux * hw, cy + uy * hw, cz + d.height];
      pushLine(pL0, pR0, 0.22, 0.74, 0.97, 1.0);
      pushLine(pR0, pR1, 0.22, 0.74, 0.97, 1.0);
      pushLine(pR1, pL1, 0.22, 0.74, 0.97, 1.0);
      pushLine(pL1, pL0, 0.22, 0.74, 0.97, 1.0);
    }

    const lineF32 = new Float32Array(lineData);
    this.lineVertexCount = lineF32.length / 7;
    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, lineF32, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);

    const triF32 = new Float32Array(triData);
    this.triVertexCount = triF32.length / 7;
    gl.bindVertexArray(this.triVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.triBuf);
    gl.bufferData(gl.ARRAY_BUFFER, triF32, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);

    gl.bindVertexArray(null);
  }

  _resizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  _renderLoop() {
    this.draw();
    window.addEventListener("resize", () => this.draw());
  }

  draw() {
    if (!this.gl) return;
    this._resizeCanvas();
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.035, 0.052, 0.082, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const { yaw, pitch, dist, target } = this.camera;
    const cp = Math.cos(pitch);
    const eye = [
      target[0] + dist * cp * Math.cos(yaw),
      target[1] + dist * cp * Math.sin(yaw),
      target[2] + dist * Math.sin(pitch),
    ];
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const proj = perspective(Math.PI / 4, aspect, 0.1, 1000.0);
    const view = lookAtZUp(eye, target);
    const mvp = mulMat4(proj, view);

    if (this.pointCount > 0) {
      gl.useProgram(this.ptProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.ptProg, "uMvp"), false, mvp);
      gl.uniform1f(gl.getUniformLocation(this.ptProg, "uPointSize"), this.pointSize);
      gl.uniform1fv(gl.getUniformLocation(this.ptProg, "uVisibleMask"), this.visibleMask);
      gl.bindVertexArray(this.ptVao);
      gl.drawArrays(gl.POINTS, 0, this.pointCount);
    }

    if (this.showOverlay) {
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.lineProg, "uMvp"), false, mvp);
      if (this.lineVertexCount > 0) {
        gl.bindVertexArray(this.lineVao);
        gl.drawArrays(gl.LINES, 0, this.lineVertexCount);
      }
      if (this.triVertexCount > 0) {
        gl.depthMask(false);
        gl.bindVertexArray(this.triVao);
        gl.drawArrays(gl.TRIANGLES, 0, this.triVertexCount);
        gl.depthMask(true);
      }
    }

    gl.bindVertexArray(null);
  }
}
