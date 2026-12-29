/*
 * This file is part of OpenCorr, an open source C++ library for
 * study and development of 2D, 3D/stereo and volumetric
 * digital image correlation.
 *
 * Copyright (C) 2021-2025, Zhenyu Jiang <zhenyujiang@scut.edu.cn>
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one from http://mozilla.org/MPL/2.0/.
 *
 * More information about OpenCorr can be found at https://www.opencorr.org/
 */

#pragma once

#ifndef _ICGN_DEVICE_SHADER_H_
#define _ICGN_DEVICE_SHADER_H_

namespace opencorr
{
	//In two parts because a compiler need not take a string as long as this.
	static const char* const ICGN3D1_SHADER[2] = { R"WGSL(// ICGN3D1 (oc_icgn.cpp) for one point per workgroup. The CPU code is the
// reference: same guards, same status codes, same stopping rule.
//
// LANES invocations share the rows of the cube, and the first of them solves for the
// step. One point per invocation was five times slower than the CPU on a card: a cube is
// 36,000 samples, so one point alone took 0.3 s, and a piece of work short enough for a
// desktop filled a hundredth of the card.
//
// What is computed differently, to the same result: the warped cube is not stored, its
// mean, norm, cost and gradient come from sums gathered in one pass. They are summed by row, then by invocation, with the reference
// mean taken off, which keeps single precision honest. The slopes of the reference
// are worked out where they are used: stored, they would be three more volumes.

struct Params {
    nx: i32, ny: i32, nz: i32, max_iterations: u32,
    rx: i32, ry: i32, rz: i32, criterion: f32,
    first: u32, count: u32, masked: u32, least: f32,
    // the target's size
    tx: i32, ty: i32, tz: i32, pad: u32,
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
// ValidVoxelMask3D, a bit a voxel; one word that is not looked at where nothing is masked.
@group(0) @binding(3) var<storage, read> valid: array<u32>;
@group(0) @binding(4) var<storage, read_write> points: array<Point>;

// oc_dic.h
const INVALID_SUBSET_OR_GUESS = -3.0;
const MAX_ITERATIONS_REACHED = -4.0;
const NAN_IN_RESULT = -5.0;
const HESSIAN_SINGULAR = -8.0;
const TOO_FEW_VALID_PIXELS = -9.0;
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
    let line = params.tx;
    let first = vec3<i32>(f) - 1;
    var slice = (first.z * params.ty + first.y) * line + first.x;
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
        slice += line * params.ty;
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

fn counts(at: i32) -> bool {
    return params.masked == 0u || ((valid[u32(at) / 32u] >> (u32(at) % 32u)) & 1u) == 1u;
}

// The displacement field: each row is u, ux, uy, uz of one direction.
struct Warp { u: vec4<f32>, v: vec4<f32>, w: vec4<f32>, }

const LANES = 64u;
const CHUNK = 32u;
// What the invocations of a workgroup add up between them.
const MOMENTS = 26u;             // where the Hessian's begin, after 2 and 24 others
const MOST = 96u;                // a whole number of chunks

var<private> mine: array<f32, MOST>;
var<workgroup> handed: array<f32, LANES * CHUNK>;
var<workgroup> total: array<f32, MOST>;

// total[i] = the sum of every invocation's mine[i], for the first `chunks` chunks.
// Every invocation has to arrive here, and `chunks` has to be the same for all.
fn gather(lane: u32, chunks: u32) {
    for (var c = 0u; c < chunks; c++) {
        for (var i = 0u; i < CHUNK; i++) { handed[lane * CHUNK + i] = mine[c * CHUNK + i]; }
        workgroupBarrier();
        if (lane < CHUNK) {
            var sum = 0.0;
            for (var k = 0u; k < LANES; k++) { sum += handed[k * CHUNK + lane]; }
            total[c * CHUNK + lane] = sum;
        }
        workgroupBarrier();
    }
}

// The point being solved, set by the first invocation and read by all.
const GO_ON = 0u;
const STOP = 1u;
struct Cube {
    center: vec3<i32>,
    voxels: f32,                 // of the cube, those that count
    norm: f32,
    sum: f32,                    // of the zero-mean values: rounding, not quite zero
    // sums of the steepest-descent images, and of those times the values: for each
    // direction, times 1, x, y and z
    slopes: array<vec4<f32>, 3>,
    values: array<vec4<f32>, 3>,
}
var<workgroup> cube: Cube;
var<workgroup> warp: Warp;
var<workgroup> phase: u32;

fn row_count() -> i32 { return (2 * params.ry + 1) * (2 * params.rz + 1); }
// y and z of a row, from the center
fn row_place(row: i32) -> vec2<i32> {
    let across = 2 * params.ry + 1;
    return vec2<i32>(row % across - params.ry, row / across - params.rz);
}
fn row_start(center: vec3<i32>, jk: vec2<i32>) -> i32 {
    return ((center.z + jk.y) * params.ny + center.y + jk.x) * params.nx + center.x - params.rx;
}
// x.x is a row's sum, x.y that sum times x; b and c are y and z of the row
fn put(at: u32, x: vec2<f32>, b: f32, c: f32) {
    mine[at] += x.x;
    mine[at + 1u] += x.y;
    mine[at + 2u] += x.x * b;
    mine[at + 3u] += x.x * c;
}
fn four(at: u32) -> vec4<f32> { return vec4<f32>(total[at], total[at + 1u], total[at + 2u], total[at + 3u]); }

// This invocation's rows of the target cube: 0 to 2 the values, their squares and with the
// reference, 3 to 14 the slopes, 15 above zero where a sample lies outside the volume.
fn correlate(lane: u32, middle: vec3<i32>, mean: f32, w: Warp) {
    for (var i = 0u; i < CHUNK; i++) { mine[i] = 0.0; }
    let top = vec3<f32>(vec3<i32>(params.tx, params.ty, params.tz) - 2);
    let center = vec3<f32>(middle);
    for (var q = i32(lane); q < row_count(); q += i32(LANES)) {
        let jk = row_place(q);
        var row = vec3<f32>(0.0);
        var gx = vec2<f32>(0.0);
        var gy = vec2<f32>(0.0);
        var gz = vec2<f32>(0.0);
        var at = row_start(middle, jk);
        for (var i = -params.rx; i <= params.rx; i++) {
            // one that does not count may lie outside as well
            if (!counts(at)) { at++; continue; }
            let here = vec4<f32>(1.0, f32(i), vec2<f32>(jk));
            let p = center + (here.yzw + vec3<f32>(dot(w.u, here), dot(w.v, here), dot(w.w, here)));
            if (any(p < vec3<f32>(1.0)) || any(p >= top)) { mine[15] = 1.0; return; }
            let value = sample(p) - mean;
            let g = slopes(at, middle + vec3<i32>(i, jk));
            row += vec3<f32>(value, value * value, value * (reference[at] - mean));
            gx += g.x * value * here.xy;
            gy += g.y * value * here.xy;
            gz += g.z * value * here.xy;
            at++;
        }
        for (var i = 0u; i < 3u; i++) { mine[i] += row[i]; }
        let b = f32(jk.x);
        let c = f32(jk.y);
        put(3u, gx, b, c);
        put(7u, gy, b, c);
        put(11u, gz, b, c);
    }
}

// Every variable inside a loop is given its value there. The language says that one
// without a value starts at zero each time round; wgpu 0.33 let it keep the last one.
const N = 12;
var<workgroup> h: array<array<f32, N>, N>;
var<workgroup> l: array<array<f32, N>, N>;
var<workgroup> inverse: array<array<f32, N>, N>;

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

// This invocation's part of the reference cube's sum, and of how many voxels count.
fn add_up(lane: u32, middle: vec3<i32>) {
    for (var i = 0u; i < CHUNK; i++) { mine[i] = 0.0; }
    for (var q = i32(lane); q < row_count(); q += i32(LANES)) {
        let at = row_start(middle, row_place(q));
        var row = 0.0;
        var many = 0.0;
        for (var i = 0; i <= 2 * params.rx; i++) {
            if (counts(at + i)) {
                row += reference[at + i];
                many += 1.0;
            }
        }
        mine[0] += row;
        mine[1] += many;
    }
}

// This invocation's part of the reference's sums and the Hessian: 0 and 1 the values and their
// squares, 2 to 13 the slopes, 14 to 25 those times the values, then for each pair of
// directions both slopes times 1, x, y, z, xx, xy, xz, yy, yz and zz.
fn prepare(lane: u32, middle: vec3<i32>, mean: f32) {
    for (var i = 0u; i < MOST; i++) { mine[i] = 0.0; }
    for (var q = i32(lane); q < row_count(); q += i32(LANES)) {
        let jk = row_place(q);
        // of the row: both slopes, times 1, x and x squared
        var rows = array<vec3<f32>, 6>();
        var sums = vec2<f32>(0.0);
        var gx = vec2<f32>(0.0);
        var gy = vec2<f32>(0.0);
        var gz = vec2<f32>(0.0);
        var vx = vec2<f32>(0.0);
        var vy = vec2<f32>(0.0);
        var vz = vec2<f32>(0.0);
        var at = row_start(middle, jk);
        for (var i = -params.rx; i <= params.rx; i++) {
            if (!counts(at)) { at++; continue; }
            let x = f32(i);
            let g = slopes(at, middle + vec3<i32>(i, jk));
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
        let y = f32(jk.x);
        let z = f32(jk.y);
        mine[0] += sums.x;
        mine[1] += sums.y;
        put(2u, gx, y, z);
        put(6u, gy, y, z);
        put(10u, gz, y, z);
        put(14u, vx, y, z);
        put(18u, vy, y, z);
        put(22u, vz, y, z);
        for (var pair = 0u; pair < 6u; pair++) {
            let r = rows[pair];
            let to = MOMENTS + 10u * pair;
            mine[to] += r.x;
            mine[to + 1u] += r.y;
            mine[to + 2u] += r.x * y;
            mine[to + 3u] += r.x * z;
            mine[to + 4u] += r.z;
            mine[to + 5u] += r.y * y;
            mine[to + 6u] += r.y * z;
            mine[to + 7u] += r.x * y * y;
            mine[to + 8u] += r.x * y * z;
            mine[to + 9u] += r.x * z * z;
        }
    }
}

// Where the moment of i and j (0 to 3: 1, x, y, z) is among a pair's ten.
fn moment(i: i32, j: i32) -> u32 {
    let a = min(i, j);
    let b = max(i, j);
    return u32(a * (7 - a) / 2 + b);
}

)WGSL", R"WGSL(// By the first invocation, from what was gathered. False where the Hessian cannot be inverted.
fn set_up() -> bool {
    cube.sum = total[0];
    cube.norm = sqrt(total[1]);
    for (var i = 0u; i < 3u; i++) {
        cube.slopes[i] = four(2u + 4u * i);
        cube.values[i] = four(14u + 4u * i);
    }
    var pair = 0u;
    for (var a = 0; a < 3; a++) {
        for (var b = a; b < 3; b++) {
            for (var i = 0; i < 4; i++) {
                for (var j = 0; j < 4; j++) {
                    let value = total[MOMENTS + 10u * pair + moment(i, j)];
                    h[4 * a + i][4 * b + j] = value;
                    h[4 * b + j][4 * a + i] = value;
                }
            }
            pair++;
        }
    }
    return invert();
}

// a point between voxels is measured at its voxel and the answer carried to it
fn between(place: vec3<f32>) -> vec4<f32> { return vec4<f32>(0.0, place - vec3<f32>(vec3<i32>(place))); }

// By the first invocation: whether the point can be tried, and where it starts.
fn begin(index: u32) -> bool {
    let p = points[index];
    if (p.zncc < 0.0) { return false; }
    let place = vec3<f32>(p.x, p.y, p.z);
    let guess = vec3<f32>(p.d[0], p.d[4], p.d[8]);
    let radius = vec3<f32>(vec3<i32>(params.rx, params.ry, params.rz));
    let size = vec3<f32>(vec3<i32>(params.nx, params.ny, params.nz));
    if (any(place - radius < vec3<f32>(0.0)) || any(place + radius > size - 1.0)
        || !finite(guess.x) || !finite(guess.y) || !finite(guess.z)
        || any(abs(guess) >= size)) {
        points[index].zncc = INVALID_SUBSET_OR_GUESS;
        return false;
    }
    cube.center = vec3<i32>(place);
    let off = between(place);
    var w = Warp(vec4<f32>(p.d[0], p.d[1], p.d[2], p.d[3]),
                 vec4<f32>(p.d[4], p.d[5], p.d[6], p.d[7]),
                 vec4<f32>(p.d[8], p.d[9], p.d[10], p.d[11]));
    w.u.x -= dot(w.u, off);
    w.v.x -= dot(w.v, off);
    w.w.x -= dot(w.w, off);
    warp = w;
    return true;
}

// By the first invocation, after each pass over the target cube: one step, and the answer
// written once it is the last. False when there is nothing more to do.
fn go_on(index: u32, iteration: u32) -> bool {
    if (total[15] > 0.0) {
        points[index].zncc = INVALID_SUBSET_OR_GUESS;
        return false;
    }
    let mean = total[0] / cube.voxels;
    let norm = sqrt(max(total[1] - mean * total[0], 0.0));
    var znssd = 0.0;
    var change = 0.0;
    var w = warp;
    if (norm > 0.0) {
        znssd = 2.0 - 2.0 * (total[2] - mean * cube.sum) / (norm * cube.norm);
        let gain = cube.norm / norm;
        var numerator: array<vec4<f32>, 3>;
        for (var i = 0u; i < 3u; i++) {
            numerator[i] = gain * (four(3u + 4u * i) - mean * cube.slopes[i]) - cube.values[i];
        }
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
        if (iteration < params.max_iterations && change >= params.criterion) {
            warp = w;
            return true;
        }
    }

    var p = points[index];
    let guess = vec3<f32>(p.d[0], p.d[4], p.d[8]);
    let off = between(vec3<f32>(p.x, p.y, p.z));
    w.u.x += dot(w.u, off);
    w.v.x += dot(w.v, off);
    w.w.x += dot(w.w, off);
    for (var i = 0; i < 4; i++) {
        p.d[i] = w.u[i];
        p.d[4 + i] = w.v[i];
        p.d[8 + i] = w.w[i];
    }
    p.zncc = 0.5 * (2.0 - znssd);
    p.iteration = f32(iteration);
    p.convergence = change;
    if (change >= params.criterion && iteration >= params.max_iterations) {
        p.zncc = MAX_ITERATIONS_REACHED;
    }
    if (!(norm > 0.0) || !finite(p.zncc) || !finite(w.u.x) || !finite(w.v.x) || !finite(w.w.x)) {
        p.d[0] = guess.x;
        p.d[4] = guess.y;
        p.d[8] = guess.z;
        p.zncc = NAN_IN_RESULT;
    }
    points[index] = p;
    return false;
}

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = params.first + group.x;
    if (lane == 0u) {
        phase = STOP;
        if (begin(index)) { phase = GO_ON; }
    }
    if (workgroupUniformLoad(&phase) == STOP) { return; }
    let center = workgroupUniformLoad(&cube).center;

    add_up(lane, center);
    gather(lane, 1u);
    if (lane == 0u) {
        cube.voxels = total[1];
        if (total[1] < params.least * f32((2 * params.rx + 1) * row_count())) {
            points[index].zncc = TOO_FEW_VALID_PIXELS;
            phase = STOP;
        }
    }
    if (workgroupUniformLoad(&phase) == STOP) { return; }
    let mean = total[0] / max(total[1], 1.0);

    prepare(lane, center, mean);
    gather(lane, MOST / CHUNK);
    if (lane == 0u && !set_up()) {
        points[index].zncc = HESSIAN_SINGULAR;
        phase = STOP;
    }
    for (var iteration = 1u; workgroupUniformLoad(&phase) == GO_ON; iteration++) {
        correlate(lane, center, mean, workgroupUniformLoad(&warp));
        gather(lane, 1u);
        if (lane == 0u && !go_on(index, iteration)) { phase = STOP; }
    }
}
)WGSL" };
}//namespace opencorr

#endif //_ICGN_DEVICE_SHADER_H_
