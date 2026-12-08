#include <metal_stdlib>
using namespace metal;

struct Level { uint side, nodes; };

inline float form(device const float *input, device const float *weights,
                  uint side, uint k, uint row, uint col) {
    float sum = 0;
    for (uint j = 0; j < 9; ++j) {
        uint r = (j / 3) * k + row, c = (j % 3) * k + col;
        sum += input[r * side + c] * weights[j];
    }
    return sum;
}

kernel void expand(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                   device float *x [[buffer(2)]], device float *y [[buffer(3)]],
                   device const float *u [[buffer(4)]], device const float *v [[buffer(5)]],
                   device const uint *permutation [[buffer(6)]], device const uint *schemes [[buffer(7)]],
                   constant Level &level [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint n = level.side, k = n / 3, q = k * k;
    uint position = i % q, path = i / q, node = path / 23;
    uint t = path % 23, local = node % level.nodes;
    uint scheme = schemes[local], row = position / k, col = position % k;
    uint permutations = (local * 23 + t) * (2 * k);
    uint aRow = permutation[permutations + row];
    uint bCol = permutation[permutations + k + col];
    x[i] = form(a + node * n*n, u + (scheme * 23 + t) * 9, n, k, aRow, col);
    y[i] = form(b + node * n*n, v + (scheme * 23 + t) * 9, n, k, row, bCol);
}

kernel void leaves(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                   device float *products [[buffer(2)]], device const float *u [[buffer(3)]],
                   device const float *v [[buffer(4)]], device const uint *schemes [[buffer(5)]],
                   constant Level &level [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint node = i / 23, t = i % 23;
    uint offset = (schemes[node % level.nodes] * 23 + t) * 9;
    products[i] = form(a + node * 9, u + offset, 3, 1, 0, 0) *
                  form(b + node * 9, v + offset, 3, 1, 0, 0);
}

kernel void contract(device const float *products [[buffer(0)]], device float *output [[buffer(1)]],
                     device const float *w [[buffer(2)]], device const uint *schemes [[buffer(3)]],
                     device const uint *restore [[buffer(4)]], constant Level &level [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    uint n = level.side, k = n/3, q = k*k, n2 = n*n;
    uint node = i / n2, local = node % level.nodes;
    uint row = (i % n2) / n, col = i % n;
    uint block = (row / k) * 3 + col / k;
    uint position = (row % k) * k + col % k;
    device const float *weights = w + (schemes[local] * 9 + block) * 23;
    device const float *p = products + node * 23 * q + position;
    float sum = 0;
    for (uint j = 0; j < 23; ++j) {
        sum += p[j * q] * weights[j];
    }
    uint raw = local * (2 * n);
    output[node * n2 + restore[raw + row] * n + restore[raw + n + col]] = sum;
}
