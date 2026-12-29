// ICGN2D1 (src/oc_icgn.cpp) and the two figures of Uncertainty2D
// (src/oc_uncertainty.cpp) for one point per invocation. The CPU code is the
// reference: same guards, same status codes, same stopping rule.
//
// Two things to know, the second computed differently, to the same result:
//
// - The target is QuinticBspline::filtered(), so filtering it stays with the CPU:
//   rows of width + 4, two more than the image at every edge.
// - The warped subset is not stored. Mean, norm, cost and gradient come from
//   sums gathered in one pass over it. Values are summed by row first and with
//   the reference mean taken off, which keeps single precision honest.

struct Params {
    width: i32, height: i32, rx: i32, ry: i32,
    first: u32, count: u32, max_iterations: u32, reliability: u32,
    criterion: f32, noise: f32, perturbation: f32, pad: f32,
}

struct Point {
    x: f32, y: f32,
    u: f32, ux: f32, uy: f32, v: f32, vx: f32, vy: f32,
    zncc: f32, iteration: f32, convergence: f32, sigma: f32, beta: f32,
    pad0: f32, pad1: f32, pad2: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Reference: value, gradient in x, gradient in y.
@group(0) @binding(1) var<storage, read> reference: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> target_image: array<f32>;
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

// quinticWeights() of oc_cubic_bspline.h: the first three of the six, the others
// being these for 1 - t in reverse.
fn weights(t: f32) -> vec3<f32> {
    let a = 1.0 - t;
    let t2 = t * t;
    return vec3<f32>(a * a * a * a * a,
                     26.0 + t * (-50.0 + t * (20.0 + t * (20.0 + t * (-20.0 + 5.0 * t)))),
                     66.0 + t2 * (-60.0 + t2 * (30.0 - 10.0 * t))) / 120.0;
}

fn inside(x: f32, y: f32) -> bool {
    return x >= 1.0 && y >= 1.0 && x < f32(params.width - 2) && y < f32(params.height - 2);
}

fn sample(x: f32, y: f32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let x0 = weights(x - fx);
    let x1 = weights(1.0 - (x - fx));
    let y0 = weights(y - fy);
    let y1 = weights(1.0 - (y - fy));
    var down = array<f32, 6>(y0.x, y0.y, y0.z, y1.z, y1.y, y1.x);
    let line = params.width + 4;
    var at = i32(fy) * line + i32(fx);
    // counted from the one just before the place, as on the CPU
    let middle = target_image[at + 2 * line + 2];
    var value = 0.0;
    for (var i = 0; i < 6; i++) {
        value += down[i]
            * (dot(x0, vec3<f32>(target_image[at], target_image[at + 1], target_image[at + 2]) - middle)
             + dot(x1, vec3<f32>(target_image[at + 5], target_image[at + 4], target_image[at + 3]) - middle));
        at += line;
    }
    return middle + value;
}

// A displacement field: p.x + p.y * x + p.z * y in each direction.
struct Warp { x: vec3<f32>, y: vec3<f32>, }

// The reference subset, once per point.
struct Subset {
    corner: i32,           // index of its centre pixel
    mean: f32, norm: f32,
    sum: f32,              // of the zero-mean values: rounding, not quite zero
    sd_x: vec3<f32>, sd_y: vec3<f32>,        // sums of the steepest-descent images
    ref_x: vec3<f32>, ref_y: vec3<f32>,      // and of those times the values
}

// What one pass over the warped subset gives.
struct Match {
    ok: bool,              // every sample inside the image
    mean: f32, norm: f32,  // mean is relative to the reference mean
    znssd: f32,
    sd_x: vec3<f32>, sd_y: vec3<f32>,
}

fn correlate(center: vec2<f32>, s: Subset, w: Warp) -> Match {
    var m: Match;
    m.ok = false;
    var sum = 0.0;
    var square = 0.0;
    var cross = 0.0;
    for (var r = -params.ry; r <= params.ry; r++) {
        var row_sum = 0.0;
        var row_square = 0.0;
        var row_cross = 0.0;
        var row_x = vec2<f32>(0.0);     // gradient times value, and times x as well
        var row_y = vec2<f32>(0.0);
        let y = f32(r);
        for (var c = -params.rx; c <= params.rx; c++) {
            let x = f32(c);
            let here = vec3<f32>(1.0, x, y);
            let px = center.x + (x + dot(w.x, here));
            let py = center.y + (y + dot(w.y, here));
            if (!inside(px, py)) { return m; }
            let value = sample(px, py) - s.mean;
            let pixel = reference[s.corner + r * params.width + c];
            row_sum += value;
            row_square += value * value;
            row_cross += value * (pixel.x - s.mean);
            row_x += pixel.y * value * here.xy;
            row_y += pixel.z * value * here.xy;
        }
        sum += row_sum;
        square += row_square;
        cross += row_cross;
        m.sd_x += vec3<f32>(row_x, row_x.x * y);
        m.sd_y += vec3<f32>(row_y, row_y.x * y);
    }
    let n = f32((2 * params.rx + 1) * (2 * params.ry + 1));
    m.ok = true;
    m.mean = sum / n;
    // A patch of one gray value samples as that value give or take rounding, of
    // the weights and of the sums. That is no texture, not a very faint one.
    let gray = m.mean + s.mean;
    let rounding = EPSILON * (16.0 * square + 8.0 * EPSILON * gray * gray * n);
    let spread = square - m.mean * sum;
    m.norm = select(0.0, sqrt(max(spread, 0.0)), spread > rounding);
    if (m.norm > 0.0) {
        m.znssd = 2.0 - 2.0 * (cross - m.mean * s.sum) / (m.norm * s.norm);
    }
    return m;
}

// invertHessian(): observability first, then the conditioning of the
// equilibrated matrix. Cholesky, the matrix being symmetric; the condition
// number is computed where Eigen's rcond() estimates it.
fn invert(h: ptr<function, array<array<f32, 6>, 6>>,
          inverse: ptr<function, array<array<f32, 6>, 6>>) -> bool {
    var largest = 0.0;
    for (var i = 0; i < 6; i++) { largest = max(largest, (*h)[i][i]); }
    if (!(largest > 0.0) || !finite(largest)) { return false; }
    var scale: array<f32, 6>;
    for (var i = 0; i < 6; i++) {
        if (!((*h)[i][i] > largest * 6.0 * EPSILON)) { return false; }
        scale[i] = 1.0 / sqrt((*h)[i][i]);
    }
    var l: array<array<f32, 6>, 6>;
    var norm = 0.0;
    for (var i = 0; i < 6; i++) {
        var row = 0.0;
        for (var j = 0; j < 6; j++) { row += abs((*h)[i][j] * scale[i] * scale[j]); }
        norm = max(norm, row);
        for (var j = 0; j <= i; j++) {
            var a = (*h)[i][j] * scale[i] * scale[j];
            for (var k = 0; k < j; k++) { a -= l[i][k] * l[j][k]; }
            if (i == j) {
                if (!(a > 0.0)) { return false; }
                l[i][i] = sqrt(a);
            } else {
                l[i][j] = a / l[j][j];
            }
        }
    }
    // The inverse of l, then its transpose times itself.
    var g: array<array<f32, 6>, 6>;
    for (var j = 0; j < 6; j++) {
        g[j][j] = 1.0 / l[j][j];
        for (var i = j + 1; i < 6; i++) {
            var a = 0.0;
            for (var k = j; k < i; k++) { a -= l[i][k] * g[k][j]; }
            g[i][j] = a / l[i][i];
        }
    }
    var inverse_norm = 0.0;
    for (var i = 0; i < 6; i++) {
        var row = 0.0;
        for (var j = 0; j < 6; j++) {
            var a = 0.0;
            for (var k = max(i, j); k < 6; k++) { a += g[k][i] * g[k][j]; }
            row += abs(a);
            (*inverse)[i][j] = a * scale[i] * scale[j];
        }
        inverse_norm = max(inverse_norm, row);
    }
    return 1.0 >= 100.0 * EPSILON * norm * inverse_norm;
}

// Uncertainty2D's slope of the cost along one direction; negative when it
// cannot be told.
fn slope(center: vec2<f32>, s: Subset, w: Warp, by: Warp, amount: f32, cost: f32,
         factor: f32) -> f32 {
    let plus = correlate(center, s, Warp(w.x + by.x, w.y + by.y));
    let minus = correlate(center, s, Warp(w.x - by.x, w.y - by.y));
    if (!plus.ok || !minus.ok || !(plus.norm > 0.0) || !(minus.norm > 0.0)) { return -1.0; }
    let p = abs(plus.znssd - cost);
    let m = abs(minus.znssd - cost);
    if (p < 1.0e-10 || m < 1.0e-10) { return -1.0; }
    return 0.5 * factor * (amount / p + amount / m);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.count) { return; }
    let index = params.first + id.x;
    var p = points[index];
    if (p.zncc < 0.0) { return; }
    let rx = f32(params.rx);
    let ry = f32(params.ry);
    if (p.y - ry < 0.0 || p.x - rx < 0.0
        || p.y + ry > f32(params.height - 1) || p.x + rx > f32(params.width - 1)
        || !finite(p.u) || !finite(p.v)
        || abs(p.u) >= f32(params.width) || abs(p.v) >= f32(params.height)) {
        points[index].zncc = INVALID_SUBSET_OR_GUESS;
        return;
    }

    let n = f32((2 * params.rx + 1) * (2 * params.ry + 1));
    let center = vec2<f32>(p.x, p.y);
    var s: Subset;
    s.corner = i32(p.y) * params.width + i32(p.x);
    for (var r = -params.ry; r <= params.ry; r++) {
        var row = 0.0;
        for (var c = -params.rx; c <= params.rx; c++) {
            row += reference[s.corner + r * params.width + c].x;
        }
        s.mean += row;
    }
    s.mean /= n;

    var h: array<array<f32, 6>, 6>;
    var square = 0.0;
    for (var r = -params.ry; r <= params.ry; r++) {
        let y = f32(r);
        // Products of the gradients, times 1, x and x squared; y is constant here.
        var xx = vec3<f32>(0.0);
        var xy = vec3<f32>(0.0);
        var yy = vec3<f32>(0.0);
        var row_square = 0.0;
        var row_sum = 0.0;
        var sd_x = vec2<f32>(0.0);
        var sd_y = vec2<f32>(0.0);
        var ref_x = vec2<f32>(0.0);
        var ref_y = vec2<f32>(0.0);
        for (var c = -params.rx; c <= params.rx; c++) {
            let x = f32(c);
            let pixel = reference[s.corner + r * params.width + c];
            let value = pixel.x - s.mean;
            let powers = vec3<f32>(1.0, x, x * x);
            xx += pixel.y * pixel.y * powers;
            xy += pixel.y * pixel.z * powers;
            yy += pixel.z * pixel.z * powers;
            row_square += value * value;
            row_sum += value;
            sd_x += pixel.y * powers.xy;
            sd_y += pixel.z * powers.xy;
            ref_x += pixel.y * value * powers.xy;
            ref_y += pixel.z * value * powers.xy;
        }
        square += row_square;
        s.sum += row_sum;
        s.sd_x += vec3<f32>(sd_x, sd_x.x * y);
        s.sd_y += vec3<f32>(sd_y, sd_y.x * y);
        s.ref_x += vec3<f32>(ref_x, ref_x.x * y);
        s.ref_y += vec3<f32>(ref_y, ref_y.x * y);
        for (var k = 0; k < 3; k++) {
            // xx, xy, yy fill the three distinct 3 x 3 blocks.
            let q = select(select(yy, xy, k == 1), xx, k == 0);
            let i = select(0, 3, k > 0);
            let j = select(0, 3, k > 1);
            h[i][j] += q.x;
            h[i + 1][j] += q.y;
            h[i + 2][j] += q.x * y;
            h[i + 1][j + 1] += q.z;
            h[i + 2][j + 1] += q.y * y;
            h[i + 2][j + 2] += q.x * y * y;
        }
    }
    s.norm = sqrt(square);
    // Each block is symmetric in itself; then the whole matrix.
    for (var b = 0; b < 3; b++) {
        let i = select(0, 3, b > 0);
        let j = select(0, 3, b > 1);
        h[i][j + 1] = h[i + 1][j];
        h[i][j + 2] = h[i + 2][j];
        h[i + 1][j + 2] = h[i + 2][j + 1];
    }
    for (var i = 3; i < 6; i++) {
        for (var j = 0; j < 3; j++) { h[j][i] = h[i][j]; }
    }
    let energy = min(h[0][0], h[3][3]);

    var inverse: array<array<f32, 6>, 6>;
    if (!invert(&h, &inverse)) {
        points[index].zncc = HESSIAN_SINGULAR;
        return;
    }

    let guess = vec2<f32>(p.u, p.v);
    var w = Warp(vec3<f32>(p.u, p.ux, p.uy), vec3<f32>(p.v, p.vx, p.vy));
    var iteration = 0u;
    var change = 0.0;
    var m: Match;
    loop {
        iteration++;
        m = correlate(center, s, w);
        if (!m.ok) {
            points[index].zncc = INVALID_SUBSET_OR_GUESS;
            return;
        }
        if (!(m.norm > 0.0)) { break; }
        let gain = s.norm / m.norm;
        let nx = gain * (m.sd_x - m.mean * s.sd_x) - s.ref_x;
        let ny = gain * (m.sd_y - m.mean * s.sd_y) - s.ref_y;
        var d: array<f32, 6>;
        for (var i = 0; i < 6; i++) {
            d[i] = inverse[i][0] * nx.x + inverse[i][1] * nx.y + inverse[i][2] * nx.z
                 + inverse[i][3] * ny.x + inverse[i][4] * ny.y + inverse[i][5] * ny.z;
        }
        // w = w * inverse(increment)
        let a = 1.0 + d[1];
        let b = d[2];
        let c = d[4];
        let e = 1.0 + d[5];
        let det = a * e - b * c;
        let xx = ((1.0 + w.x.y) * e - w.x.z * c) / det;
        let xy = (w.x.z * a - (1.0 + w.x.y) * b) / det;
        let yx = (w.y.y * e - (1.0 + w.y.z) * c) / det;
        let yy = ((1.0 + w.y.z) * a - w.y.y * b) / det;
        w = Warp(vec3<f32>(w.x.x - xx * d[0] - xy * d[3], xx - 1.0, xy),
                 vec3<f32>(w.y.x - yx * d[0] - yy * d[3], yx, yy - 1.0));
        change = sqrt(d[0] * d[0] + d[3] * d[3]
                      + rx * rx * (d[1] * d[1] + d[4] * d[4])
                      + ry * ry * (d[2] * d[2] + d[5] * d[5]));
        if (iteration >= params.max_iterations || !(change >= params.criterion)) { break; }
    }

    p.u = w.x.x; p.ux = w.x.y; p.uy = w.x.z;
    p.v = w.y.x; p.vx = w.y.y; p.vy = w.y.z;
    p.zncc = 0.5 * (2.0 - m.znssd);
    p.iteration = f32(iteration);
    p.convergence = change;
    if (change >= params.criterion && iteration >= params.max_iterations) {
        p.zncc = MAX_ITERATIONS_REACHED;
    }
    if (!(m.norm > 0.0) || !finite(p.zncc) || !finite(p.u) || !finite(p.v)) {
        p.u = guess.x;
        p.v = guess.y;
        p.zncc = NAN_IN_RESULT;
    }

    if (params.reliability != 0u) {
        p.sigma = -1.0;
        p.beta = -1.0;
        if (p.zncc >= 0.0) {
            if (energy > 0.0) { p.sigma = sqrt(2.0 * params.noise * params.noise / energy); }
            let zero = correlate(center, s, w);
            if (s.norm > 0.0 && zero.ok && zero.norm > 0.0) {
                let step = params.perturbation;
                let turn = step / max(1.0, max(rx, ry));
                let none = vec3<f32>(0.0);
                let bu = slope(center, s, w, Warp(vec3<f32>(step, 0.0, 0.0), none),
                               step, zero.znssd, 1.0e-3);
                let bv = slope(center, s, w, Warp(none, vec3<f32>(step, 0.0, 0.0)),
                               step, zero.znssd, 1.0e-3);
                let bt = slope(center, s, w, Warp(vec3<f32>(0.0, 0.0, -turn),
                                                  vec3<f32>(0.0, turn, 0.0)),
                               turn, zero.znssd, 1.0e-1);
                if (bu >= 0.0 && bv >= 0.0 && bt >= 0.0) {
                    p.beta = sqrt(bu * bu + bv * bv + bt * bt);
                }
            }
        }
    }
    points[index] = p;
}
