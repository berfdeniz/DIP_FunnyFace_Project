// Live preview for Slime mode. The accumulated displacement field D lives in a
// float texture on the GPU; each brush step is composed into it with the same
// formulas as src/effects/slime.py. Every applied step is recorded and sent to
// Python, which replays them to render the exported and analysed image.

const VERTEX = `#version 300 es
in vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }`;

// Field texel (x, y) holds D for image pixel (x, row y).
const FIELD_SAMPLER = `
uniform sampler2D u_field;
uniform vec2 u_size;
vec2 fieldAt(vec2 q) {                      // bilinear, border replicated
    q = clamp(q, vec2(0.0), u_size - 1.0);
    vec2 f = floor(q);
    vec2 t = q - f;
    ivec2 i0 = ivec2(f);
    ivec2 i1 = min(i0 + 1, ivec2(u_size) - 1);
    vec2 a = texelFetch(u_field, i0, 0).xy;
    vec2 b = texelFetch(u_field, ivec2(i1.x, i0.y), 0).xy;
    vec2 c = texelFetch(u_field, ivec2(i0.x, i1.y), 0).xy;
    vec2 d = texelFetch(u_field, i1, 0).xy;
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}`;

// One brush step d, composed as D'(p) = d(p) + D(p + d(p)).
const STEP = `#version 300 es
precision highp float;
${FIELD_SAMPLER}
uniform int u_kind;        // 0 press, 1 drag
uniform vec2 u_center;     // brush centre m
uniform vec2 u_vector;     // drag: b - a
uniform float u_amount;    // press: growth of the dent
uniform float u_radius;    // sigma = radius / 2
out vec4 outField;
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec2 r = p - u_center;
    float sigma = max(u_radius / 2.0, 1e-6);
    float dist2 = dot(r, r);
    float w = dist2 > 16.0 * sigma * sigma ? 0.0 : exp(-dist2 / (2.0 * sigma * sigma));
    vec2 d = u_kind == 0 ? u_amount * w * r : -u_vector * w;
    outField = vec4(d + fieldAt(p + d), 0.0, 1.0);
}`;

// Backward mapping: output pixel p shows the original at p + D(p).
// After a release the last stroke's change wobbles: D = after + (after - before) * k(t).
const DISPLAY = `#version 300 es
precision highp float;
uniform sampler2D u_field;
uniform sampler2D u_before;
uniform sampler2D u_image;
uniform vec2 u_size;
uniform float u_wobble;
out vec4 color;
void main() {
    vec2 p = vec2(floor(gl_FragCoord.x), u_size.y - 1.0 - floor(gl_FragCoord.y));   // canvas top = row 0
    vec2 after = texelFetch(u_field, ivec2(p), 0).xy;
    vec2 before = texelFetch(u_before, ivec2(p), 0).xy;
    vec2 q = p + after + (after - before) * u_wobble;
    color = texture(u_image, (q + 0.5) / u_size);   // LINEAR + CLAMP = bilinear, replicated border
}`;

let WOBBLE_AMPLITUDE = 0.45;
const PRESS = 0;
const DRAG = 1;

function program(gl, fragment, names) {
    const make = (type, source) => {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
        return shader;
    };
    const handle = gl.createProgram();
    gl.attachShader(handle, make(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(handle, make(gl.FRAGMENT_SHADER, fragment));
    gl.bindAttribLocation(handle, 0, "a_pos");
    gl.linkProgram(handle);
    if (!gl.getProgramParameter(handle, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(handle));
    const uniforms = {};
    for (const name of names) uniforms[name] = gl.getUniformLocation(handle, name);
    return { handle, uniforms };
}

function texture(gl, filter) {
    const handle = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, handle);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    return handle;
}

function setup(root) {
    const canvas = root.querySelector("canvas");
    const gl = canvas.getContext("webgl2", { premultipliedAlpha: false, antialias: false });
    if (!gl || !gl.getExtension("EXT_color_buffer_float")) return null;
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    return {
        root, canvas, gl,
        step: program(gl, STEP, ["u_field", "u_size", "u_kind", "u_center", "u_vector", "u_amount", "u_radius"]),
        display: program(gl, DISPLAY, ["u_field", "u_before", "u_image", "u_size", "u_wobble"]),
        image: texture(gl, gl.LINEAR),
        fields: [], targets: [], current: 0,
        ready: false, source: null, reset: null, strokes: [],
        holding: false, stroke: null, last: [0, 0], brush: [0, 0], pointer: [0, 0], holdStart: 0, depthApplied: 0,
        lastFrame: 0, wobbleStart: null, frame: 0,
    };
}

function allocateFields(s, width, height) {
    const { gl } = s;
    for (const t of s.fields) gl.deleteTexture(t);
    for (const f of s.targets) gl.deleteFramebuffer(f);
    s.fields = [];
    s.targets = [];
    for (let i = 0; i < 3; i++) {          // two ping-pong fields + the field before the stroke
        const field = texture(gl, gl.NEAREST);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, null);
        const target = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, target);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, field, 0);
        s.fields.push(field);
        s.targets.push(target);
    }
    clearFields(s);
}

function clearFields(s) {
    const { gl } = s;
    gl.clearColor(0, 0, 0, 0);
    for (const target of s.targets) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, target);
        gl.clear(gl.COLOR_BUFFER_BIT);
    }
    s.current = 0;
}

const BEFORE = 2;

function snapshot(s) {
    const { gl } = s;
    const { width, height } = s.data;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, s.targets[s.current]);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, s.targets[BEFORE]);
    gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
}

// Compose one brush step into the field (ping-pong between the two textures).
function compose(s, kind, center, vector, amount, radius) {
    const { gl, step } = s;
    const u = step.uniforms;
    gl.useProgram(step.handle);
    gl.bindFramebuffer(gl.FRAMEBUFFER, s.targets[1 - s.current]);
    gl.viewport(0, 0, s.data.width, s.data.height);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, s.fields[s.current]);
    gl.uniform1i(u.u_field, 0);
    gl.uniform2f(u.u_size, s.data.width, s.data.height);
    gl.uniform1i(u.u_kind, kind);
    gl.uniform2f(u.u_center, center[0], center[1]);
    gl.uniform2f(u.u_vector, vector[0], vector[1]);
    gl.uniform1f(u.u_amount, amount);
    gl.uniform1f(u.u_radius, radius);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    s.current = 1 - s.current;
}

function wobbleFactor(t, frequency, damping) {        // same as wobble_factor in slime.py
    t = Math.max(t, 0);
    return -WOBBLE_AMPLITUDE * Math.exp(-t / Math.max(damping, 1e-6)) * Math.sin(2 * Math.PI * frequency * t);
}

function show(s, wobble = 0) {
    const { gl, display } = s;
    const u = display.uniforms;
    gl.useProgram(display.handle);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, s.canvas.width, s.canvas.height);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, s.fields[s.current]);
    gl.uniform1i(u.u_field, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, s.image);
    gl.uniform1i(u.u_image, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, s.fields[BEFORE]);
    gl.uniform1i(u.u_before, 2);
    gl.uniform2f(u.u_size, s.data.width, s.data.height);
    gl.uniform1f(u.u_wobble, wobble);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

// Same as press_depth / drag_substeps in slime.py.
function pressDepth(c, hold) {
    const grow = 1 - Math.exp(-Math.max(hold, 0) / c.hold_tau);
    return Math.min(Math.max(c.strength, 0), 1) * c.max_depth * (c.hold_base + (1 - c.hold_base) * grow);
}

function* dragSubsteps(start, end, radius, stepFraction) {
    const vx = end[0] - start[0];
    const vy = end[1] - start[1];
    const count = Math.max(1, Math.ceil(Math.hypot(vx, vy) / (stepFraction * radius)));
    let previous = start;
    for (let i = 1; i <= count; i++) {
        const point = [start[0] + vx * i / count, start[1] + vy * i / count];
        yield [previous, point];
        previous = point;
    }
}

const round = (value, digits) => Number(value.toFixed(digits));

function applyOp(s, op, radius) {
    if (op[0] === PRESS) {
        compose(s, PRESS, [op[1], op[2]], [0, 0], op[3], radius);
    } else {
        for (const [a, b] of dragSubsteps([op[1], op[2]], [op[3], op[4]], radius, s.data.drag_step)) {
            compose(s, DRAG, b, [b[0] - a[0], b[1] - a[1]], 0, radius);
        }
    }
}

// Turn pointer movement and hold time since the last frame into brush steps.
// The brush trails the pointer (viscosity), so fast moves stretch the slime out.
function advance(s, catchUp = false) {
    const { stroke } = s;
    const now = performance.now();
    const follow = catchUp ? 1 : 1 - Math.exp(-(now - s.lastFrame) / 1000 / s.data.viscosity);
    s.lastFrame = now;
    s.brush = [s.brush[0] + (s.pointer[0] - s.brush[0]) * follow, s.brush[1] + (s.pointer[1] - s.brush[1]) * follow];
    const pointer = [round(s.brush[0], 2), round(s.brush[1], 2)];
    if (pointer[0] !== s.last[0] || pointer[1] !== s.last[1]) {
        const op = [DRAG, s.last[0], s.last[1], pointer[0], pointer[1]];
        applyOp(s, op, stroke.radius);
        stroke.ops.push(op);
        s.last = pointer;
    }
    const depth = pressDepth(s.data, (now - s.holdStart) / 1000);
    const amount = round(depth - s.depthApplied, 6);
    if (amount > 1e-5) {
        const op = [PRESS, pointer[0], pointer[1], amount];
        applyOp(s, op, stroke.radius);
        stroke.ops.push(op);
        s.depthApplied += amount;
    }
}

function tick(s) {
    s.frame = 0;
    if (!s.ready || !s.canvas.isConnected) return;
    if (s.holding) advance(s);
    let wobble = 0;
    if (s.wobbleStart !== null) {
        const t = (performance.now() - s.wobbleStart) / 1000;
        if (t < s.data.settle) wobble = wobbleFactor(t, s.data.frequency, s.data.damping);
        else s.wobbleStart = null;
    }
    show(s, wobble);
    if (s.holding || s.wobbleStart !== null) s.frame = requestAnimationFrame(() => tick(s));
}

function redraw(s) {
    if (!s.frame) s.frame = requestAnimationFrame(() => tick(s));
}

function imagePoint(s, event) {
    const bounds = s.canvas.getBoundingClientRect();
    const x = (event.clientX - bounds.left) * s.data.width / bounds.width - 0.5;
    const y = (event.clientY - bounds.top) * s.data.height / bounds.height - 0.5;
    return [Math.min(Math.max(x, 0), s.data.width - 1), Math.min(Math.max(y, 0), s.data.height - 1)];
}

function publish(s) {
    s.send("strokes", { upload: s.data.upload, reset: s.reset, strokes: s.strokes });
}

function bindPointer(s) {
    const { canvas } = s;
    canvas.onpointerdown = (event) => {
        if (!s.ready || event.button > 0) return;
        canvas.setPointerCapture(event.pointerId);
        s.pointer = imagePoint(s, event);
        s.brush = s.pointer;
        s.last = [round(s.pointer[0], 2), round(s.pointer[1], 2)];
        s.lastFrame = performance.now();
        s.wobbleStart = null;
        snapshot(s);
        s.stroke = { radius: round(s.data.radius, 4), ops: [] };
        s.holdStart = performance.now();
        s.depthApplied = 0;
        s.holding = true;
        redraw(s);
    };
    canvas.onpointermove = (event) => {
        if (s.holding) s.pointer = imagePoint(s, event);
    };
    const release = () => {
        if (!s.holding) return;
        advance(s);
        s.holding = false;
        if (s.stroke.ops.length) {
            s.wobbleStart = performance.now();
            s.strokes.push(s.stroke);
            publish(s);
        }
        s.stroke = null;
        redraw(s);
    };
    canvas.onpointerup = release;
    canvas.onpointercancel = release;
    canvas.onlostpointercapture = release;
}

function startOver(s) {
    s.holding = false;
    s.wobbleStart = null;
    s.stroke = null;
    s.strokes = [];
    if (s.fields.length) clearFields(s);
    redraw(s);
}

function loadImage(s, url) {
    s.source = url;
    s.ready = false;
    const image = new Image();
    image.onload = () => {
        if (s.source !== url) return;
        const { gl } = s;
        s.canvas.width = image.naturalWidth;
        s.canvas.height = image.naturalHeight;
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, s.image);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
        allocateFields(s, image.naturalWidth, image.naturalHeight);
        s.ready = true;
        redraw(s);
    };
    image.src = url;
}

export default function ({ parentElement, data, setStateValue }) {
    const root = parentElement.querySelector(".slime");
    root.style.aspectRatio = `${data.width} / ${data.height}`;
    let s = root.__slime;
    if (s === undefined) {
        try {
            s = root.__slime = setup(root);
        } catch (error) {
            s = root.__slime = null;
            console.error(error);
        }
        if (s === null) {
            root.querySelector(".fallback").hidden = false;
            return;
        }
        bindPointer(s);
    }
    if (s === null) return;
    s.data = data;
    WOBBLE_AMPLITUDE = data.wobble_amplitude;
    s.send = setStateValue;
    if (s.source !== data.image) {
        startOver(s);
        s.reset = data.reset;
        loadImage(s, data.image);
    } else if (s.reset !== data.reset) {
        s.reset = data.reset;
        startOver(s);
        publish(s);
    } else {
        redraw(s);
    }
}
