// ICGN3D1 (src/oc_icgn.cpp) for one point per invocation. The CPU code is the
// reference: same guards, same status codes, same stopping rule.
//
// What is computed differently, to the same result, is as in icgn2d1.wgsl: the
// warped cube is not stored, its mean, norm, cost and gradient come from sums
// gathered in one pass. They are summed by row, then by slice, with the reference
// mean taken off, which keeps single precision honest. The slopes of the reference
// are worked out where they are used: stored, they would be three more volumes.

struct Params {
    nx: i32, ny: i32, nz: i32, max_iterations: u32,
    rx: i32, ry: i32, rz: i32, criterion: f32,
    first: u32, count: u32, pad0: u32, pad1: u32,
}

struct Point {
    x: f32, y: f32, z: f32,
    // u, ux, uy, uz, then the same of v and of w
    d: array<f32, 12>,
    zncc: f32, iteration: f32, convergence: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> reference: array<f32>;
// The target's B-spline coefficients, as TricubicBspline::prepare() makes them.
@group(0) @binding(2) var<storage, read> coefficients: array<f32>;
@group(0) @binding(3) var<storage, read_write> points: array<Point>;

// oc_dic.h
const INVALID_SUBSET_OR_GUESS = -3.0;
const MAX_ITERATIONS_REACHED = -4.0;
const NAN_IN_RESULT = -5.0;
const HESSIAN_SINGULAR = -8.0;
const EPSILON = 1.1920929e-7;

// WGSL lets a compiler assume there are no NaNs, so x != x cannot be trusted.
fn finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

// basis0() to basis3() of oc_cubic_bspline.cpp.
fn weights(t: f32) -> vec4<f32> {
    let c3 = vec4<f32>(-1.0, 3.0, -3.0, 1.0) / 6.0;
    let c2 = vec4<f32>(3.0, -6.0, 3.0, 0.0) / 6.0;
    let c1 = vec4<f32>(-3.0, 0.0, 3.0, 0.0) / 6.0;
    return ((c3 * t + c2) * t + c1) * t + vec4<f32>(1.0, 4.0, 1.0, 0.0) / 6.0;
}

fn sample(p: vec3<f32>) -> f32 {
    let f = floor(p);
    let t = p - f;
    let wx = weights(t.x);
    let wy = weights(t.y);
    let wz = weights(t.z);
    let line = params.nx;
    let first = vec3<i32>(f) - 1;
    var slice = (first.z * params.ny + first.y) * line + first.x;
    var value = 0.0;
    for (var k = 0; k < 4; k++) {
        var at = slice;
        var rows: vec4<f32>;
        for (var j = 0; j < 4; j++) {
            rows[j] = dot(wx, vec4<f32>(coefficients[at], coefficients[at + 1],
                                        coefficients[at + 2], coefficients[at + 3]));
            at += line;
        }
        value += wz[k] * dot(wy, rows);
        slice += line * params.ny;
    }
    return value;
}

// slopes() of oc_icgn.cpp.
fn slope(at: i32, step: i32, place: i32, size: i32) -> f32 {
    if (place < 2 || place >= size - 2) { return 0.0; }
    return (8.0 * (reference[at + step] - reference[at - step])
            - (reference[at + 2 * step] - reference[at - 2 * step])) / 12.0;
}

fn slopes(at: i32, p: vec3<i32>) -> vec3<f32> {
    return vec3<f32>(slope(at, 1, p.x, params.nx),
                     slope(at, params.nx, p.y, params.ny),
                     slope(at, params.nx * params.ny, p.z, params.nz));
}

// The displacement field: each row is u, ux, uy, uz of one direction.
struct Warp { u: vec4<f32>, v: vec4<f32>, w: vec4<f32>, }

// Sums of a slope times something, for each direction times 1, x, y and z.
struct Sums { x: vec4<f32>, y: vec4<f32>, z: vec4<f32>, }

struct Cube {
    center: vec3<i32>,
    mean: f32, norm: f32,
    sum: f32,        // of the zero-mean values: rounding, not quite zero
    slopes: Sums,    // sums of the steepest-descent images
    values: Sums,    // and of those times the values
}

struct Match {
    ok: bool,        // every sample inside the volume
    mean: f32, norm: f32,
    znssd: f32,
    slopes: Sums,
}

fn add(s: Sums, x: vec2<f32>, y: vec2<f32>, z: vec2<f32>, b: f32, c: f32) -> Sums {
    // x.x is a row's sum, x.y that sum times x; b and c are y and z of the row
    return Sums(s.x + vec4<f32>(x, x.x * b, x.x * c),
                s.y + vec4<f32>(y, y.x * b, y.x * c),
                s.z + vec4<f32>(z, z.x * b, z.x * c));
}

fn correlate(s: Cube, w: Warp) -> Match {
    var m: Match;
    m.ok = false;
    let top = vec3<f32>(vec3<i32>(params.nx, params.ny, params.nz) - 2);
    let center = vec3<f32>(s.center);
    var total = vec3<f32>(0.0);      // of the values, their squares, and with the reference
    for (var k = -params.rz; k <= params.rz; k++) {
        var slice = vec3<f32>(0.0);
        var part = Sums();
        for (var j = -params.ry; j <= params.ry; j++) {
            var row = vec3<f32>(0.0);
            var gx = vec2<f32>(0.0);
            var gy = vec2<f32>(0.0);
            var gz = vec2<f32>(0.0);
            var at = ((s.center.z + k) * params.ny + s.center.y + j) * params.nx
                     + s.center.x - params.rx;
            for (var i = -params.rx; i <= params.rx; i++) {
                let here = vec4<f32>(1.0, f32(i), f32(j), f32(k));
                let p = center + (here.yzw + vec3<f32>(dot(w.u, here), dot(w.v, here), dot(w.w, here)));
                if (any(p < vec3<f32>(1.0)) || any(p >= top)) { return m; }
                let value = sample(p) - s.mean;
                let g = slopes(at, s.center + vec3<i32>(i, j, k));
                row += vec3<f32>(value, value * value, value * (reference[at] - s.mean));
                gx += g.x * value * here.xy;
                gy += g.y * value * here.xy;
                gz += g.z * value * here.xy;
                at++;
            }
            slice += row;
            part = add(part, gx, gy, gz, f32(j), f32(k));
        }
        total += slice;
        m.slopes = Sums(m.slopes.x + part.x, m.slopes.y + part.y, m.slopes.z + part.z);
    }
    let n = f32((2 * params.rx + 1) * (2 * params.ry + 1) * (2 * params.rz + 1));
    m.ok = true;
    m.mean = total.x / n;
    m.norm = sqrt(max(total.y - m.mean * total.x, 0.0));
    if (m.norm > 0.0) {
        m.znssd = 2.0 - 2.0 * (total.z - m.mean * s.sum) / (m.norm * s.norm);
    }
    return m;
}

// Every variable inside a loop is given its value there. The language says that one
// without a value starts at zero each time round; wgpu 0.33 let it keep the last one.
const N = 12;
var<private> h: array<array<f32, N>, N>;
var<private> l: array<array<f32, N>, N>;
var<private> inverse: array<array<f32, N>, N>;

// invertHessian(): observability first, then the conditioning of the
// equilibrated matrix. Cholesky, the matrix being symmetric; the condition
// number is computed where Eigen's rcond() estimates it.
fn invert() -> bool {
    var largest = 0.0;
    for (var i = 0; i < N; i++) { largest = max(largest, h[i][i]); }
    if (!(largest > 0.0) || !finite(largest)) { return false; }
    var scale: array<f32, N>;
    for (var i = 0; i < N; i++) {
        if (!(h[i][i] > largest * f32(N) * EPSILON)) { return false; }
        scale[i] = 1.0 / sqrt(h[i][i]);
    }
    var norm = 0.0;
    for (var i = 0; i < N; i++) {
        var row = 0.0;
        for (var j = 0; j < N; j++) { row += abs(h[i][j] * scale[i] * scale[j]); }
        norm = max(norm, row);
        for (var j = 0; j <= i; j++) {
            var a = h[i][j] * scale[i] * scale[j];
            for (var k = 0; k < j; k++) { a -= l[i][k] * l[j][k]; }
            if (i == j) {
                if (!(a > 0.0)) { return false; }
                l[i][i] = sqrt(a);
            } else {
                l[i][j] = a / l[j][j];
            }
        }
    }
    // The inverse of l, in the place of h, then its transpose times itself.
    for (var j = 0; j < N; j++) {
        h[j][j] = 1.0 / l[j][j];
        for (var i = j + 1; i < N; i++) {
            var a = 0.0;
            for (var k = j; k < i; k++) { a -= l[i][k] * h[k][j]; }
            h[i][j] = a / l[i][i];
        }
    }
    var inverse_norm = 0.0;
    for (var i = 0; i < N; i++) {
        var row = 0.0;
        for (var j = 0; j < N; j++) {
            var a = 0.0;
            for (var k = max(i, j); k < N; k++) { a += h[k][i] * h[k][j]; }
            row += abs(a);
            inverse[i][j] = a * scale[i] * scale[j];
        }
        inverse_norm = max(inverse_norm, row);
    }
    return 1.0 >= 100.0 * EPSILON * norm * inverse_norm;
}

// The reference cube's sums and the Hessian.
fn prepare(s: ptr<function, Cube>) {
    let n = f32((2 * params.rx + 1) * (2 * params.ry + 1) * (2 * params.rz + 1));
    let center = (*s).center;
    var mean = 0.0;
    for (var k = -params.rz; k <= params.rz; k++) {
        var slice = 0.0;
        for (var j = -params.ry; j <= params.ry; j++) {
            var row = 0.0;
            let at = ((center.z + k) * params.ny + center.y + j) * params.nx + center.x;
            for (var i = -params.rx; i <= params.rx; i++) { row += reference[at + i]; }
            slice += row;
        }
        mean += slice / n;
    }
    (*s).mean = mean;

    // For each pair of directions, the sum of both slopes times (1, x, y, z)
    // times (1, x, y, z).
    var moments: array<mat4x4<f32>, 6>;
    var total = vec2<f32>(0.0);
    for (var k = -params.rz; k <= params.rz; k++) {
        var slice = vec2<f32>(0.0);
        var part = array<mat4x4<f32>, 6>();
        for (var j = -params.ry; j <= params.ry; j++) {
            // of the row: both slopes, times 1, x and x squared
            var rows = array<vec3<f32>, 6>();
            var sums = vec2<f32>(0.0);
            var gx = vec2<f32>(0.0);
            var gy = vec2<f32>(0.0);
            var gz = vec2<f32>(0.0);
            var vx = vec2<f32>(0.0);
            var vy = vec2<f32>(0.0);
            var vz = vec2<f32>(0.0);
            var at = ((center.z + k) * params.ny + center.y + j) * params.nx
                     + center.x - params.rx;
            for (var i = -params.rx; i <= params.rx; i++) {
                let x = f32(i);
                let g = slopes(at, center + vec3<i32>(i, j, k));
                let value = reference[at] - mean;
                let powers = vec3<f32>(1.0, x, x * x);
                rows[0] += g.x * g.x * powers;
                rows[1] += g.x * g.y * powers;
                rows[2] += g.x * g.z * powers;
                rows[3] += g.y * g.y * powers;
                rows[4] += g.y * g.z * powers;
                rows[5] += g.z * g.z * powers;
                sums += vec2<f32>(value, value * value);
                gx += g.x * powers.xy;
                gy += g.y * powers.xy;
                gz += g.z * powers.xy;
                vx += g.x * value * powers.xy;
                vy += g.y * value * powers.xy;
                vz += g.z * value * powers.xy;
                at++;
            }
            slice += sums;
            let y = f32(j);
            let z = f32(k);
            (*s).slopes = add((*s).slopes, gx, gy, gz, y, z);
            (*s).values = add((*s).values, vx, vy, vz, y, z);
            for (var q = 0; q < 6; q++) {
                let r = rows[q];
                part[q] += mat4x4<f32>(
                    vec4<f32>(r.x, r.y, r.x * y, r.x * z),
                    vec4<f32>(r.y, r.z, r.y * y, r.y * z),
                    vec4<f32>(r.x * y, r.y * y, r.x * y * y, r.x * y * z),
                    vec4<f32>(r.x * z, r.y * z, r.x * y * z, r.x * z * z));
            }
        }
        total += slice;
        for (var q = 0; q < 6; q++) { moments[q] += part[q]; }
    }
    (*s).sum = total.x;
    (*s).norm = sqrt(total.y);

    var q = 0;
    for (var a = 0; a < 3; a++) {
        for (var b = a; b < 3; b++) {
            for (var i = 0; i < 4; i++) {
                for (var j = 0; j < 4; j++) {
                    h[4 * a + i][4 * b + j] = moments[q][i][j];
                    h[4 * b + j][4 * a + i] = moments[q][i][j];
                }
            }
            q++;
        }
    }
}

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    let index = params.first + id.x;
    var p = points[index];
    if (p.zncc < 0.0) { return; }
    let place = vec3<f32>(p.x, p.y, p.z);
    let guess = vec3<f32>(p.d[0], p.d[4], p.d[8]);
    let radius = vec3<f32>(vec3<i32>(params.rx, params.ry, params.rz));
    let size = vec3<f32>(vec3<i32>(params.nx, params.ny, params.nz));
    if (any(place - radius < vec3<f32>(0.0)) || any(place + radius > size - 1.0)
        || !finite(guess.x) || !finite(guess.y) || !finite(guess.z)
        || any(abs(guess) >= size)) {
        points[index].zncc = INVALID_SUBSET_OR_GUESS;
        return;
    }

    var s: Cube;
    s.center = vec3<i32>(place);
    // a point between voxels is measured at its voxel and the answer carried to it
    let off = vec4<f32>(0.0, place - vec3<f32>(s.center));
    prepare(&s);
    if (!invert()) {
        points[index].zncc = HESSIAN_SINGULAR;
        return;
    }

    var w = Warp(vec4<f32>(p.d[0], p.d[1], p.d[2], p.d[3]),
                 vec4<f32>(p.d[4], p.d[5], p.d[6], p.d[7]),
                 vec4<f32>(p.d[8], p.d[9], p.d[10], p.d[11]));
    w.u.x -= dot(w.u, off);
    w.v.x -= dot(w.v, off);
    w.w.x -= dot(w.w, off);
    var iteration = 0u;
    var change = 0.0;
    var m: Match;
    loop {
        iteration++;
        m = correlate(s, w);
        if (!m.ok) {
            points[index].zncc = INVALID_SUBSET_OR_GUESS;
            return;
        }
        if (!(m.norm > 0.0)) { break; }
        let gain = s.norm / m.norm;
        var numerator = array<vec4<f32>, 3>(
            gain * (m.slopes.x - m.mean * s.slopes.x) - s.values.x,
            gain * (m.slopes.y - m.mean * s.slopes.y) - s.values.y,
            gain * (m.slopes.z - m.mean * s.slopes.z) - s.values.z);
        var step: array<vec4<f32>, 3>;
        for (var i = 0; i < N; i++) {
            var sum = 0.0;
            for (var j = 0; j < N; j++) { sum += inverse[i][j] * numerator[j / 4][j % 4]; }
            step[i / 4][i % 4] = sum;
        }
        // w = w * inverse(step), the matrices given by their columns
        let a = vec3<f32>(1.0 + step[0].y, step[1].y, step[2].y);
        let b = vec3<f32>(step[0].z, 1.0 + step[1].z, step[2].z);
        let c = vec3<f32>(step[0].w, step[1].w, 1.0 + step[2].w);
        let moved = vec3<f32>(step[0].x, step[1].x, step[2].x);
        let bc = cross(b, c);
        let undo = transpose(mat3x3<f32>(bc, cross(c, a), cross(a, b))) * (1.0 / dot(a, bc));
        let now = mat3x3<f32>(vec3<f32>(1.0 + w.u.y, w.v.y, w.w.y),
                              vec3<f32>(w.u.z, 1.0 + w.v.z, w.w.z),
                              vec3<f32>(w.u.w, w.v.w, 1.0 + w.w.w)) * undo;
        let t = vec3<f32>(w.u.x, w.v.x, w.w.x) - now * moved;
        w = Warp(vec4<f32>(t.x, now[0].x - 1.0, now[1].x, now[2].x),
                 vec4<f32>(t.y, now[0].y, now[1].y - 1.0, now[2].y),
                 vec4<f32>(t.z, now[0].z, now[1].z, now[2].z - 1.0));
        change = length(moved);
        if (iteration >= params.max_iterations || !(change >= params.criterion)) { break; }
    }

    w.u.x += dot(w.u, off);
    w.v.x += dot(w.v, off);
    w.w.x += dot(w.w, off);
    for (var i = 0; i < 4; i++) {
        p.d[i] = w.u[i];
        p.d[4 + i] = w.v[i];
        p.d[8 + i] = w.w[i];
    }
    p.zncc = 0.5 * (2.0 - m.znssd);
    p.iteration = f32(iteration);
    p.convergence = change;
    if (change >= params.criterion && iteration >= params.max_iterations) {
        p.zncc = MAX_ITERATIONS_REACHED;
    }
    if (!(m.norm > 0.0) || !finite(p.zncc) || !finite(w.u.x) || !finite(w.v.x) || !finite(w.w.x)) {
        p.d[0] = guess.x;
        p.d[4] = guess.y;
        p.d[8] = guess.z;
        p.zncc = NAN_IN_RESULT;
    }
    points[index] = p;
}
