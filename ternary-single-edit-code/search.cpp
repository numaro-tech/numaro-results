// Exact prefix decomposition of the full graph. All three rows use the
// same 243-vertex suffix compatibility graph; masks also propagate across rows.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
using namespace std;
using U = uint64_t;
struct Mask {
  array<U, 4> a{};
  void set(int v) { a[v / 64] |= U(1) << (v % 64); }
  void del(int v) { a[v / 64] &= ~(U(1) << (v % 64)); }
  int first() const {
    for (int i = 0; i < 4; i++)
      if (a[i])
        return i * 64 + __builtin_ctzll(a[i]);
    return -1;
  }
  int count() const {
    int n = 0;
    for (U v : a)
      n += __builtin_popcountll(v);
    return n;
  }
  void remove(const Mask &b) {
    for (int i = 0; i < 4; i++)
      a[i] &= ~b.a[i];
  }
  Mask operator&(const Mask &b) const {
    Mask c;
    for (int i = 0; i < 4; i++)
      c.a[i] = a[i] & b.a[i];
    return c;
  }
};
Mask graph[3][3][243], all;
bool bad[729][729]{};
array<int, 243> order;
int sel[3][16], sizes[3], r, shard, shards, sw[243], goal = 36;
uint64_t seeds = 0, dual = 0, nodes[3]{}, eligible = 0;
string word(int v) {
  string s(6, '0');
  for (int j = 5; j >= 0; j--) {
    s[j] += v % 3;
    v /= 3;
  }
  return s;
}
int swapped(int v) {
  int u = 0, p = 1;
  while (v) {
    int d = v % 3;
    u += p * (d ? 3 - d : 0);
    v /= 3;
    p *= 3;
  }
  return u;
}
bool canonical() {
  // Compare sorted word lists through membership of the least differing id.
  Mask a, b;
  for (int j = 0; j < r; j++) {
    int v = order[sel[0][j]];
    a.set(v);
    b.set(sw[v]);
  }
  for (int j = 0; j < 4; j++) {
    U diff = a.a[j] ^ b.a[j];
    if (diff)
      return (a.a[j] & (diff & -diff)) != 0;
  }
  return true;
}
void save() {
  ofstream out("witness" + to_string(goal) + "-fast-" + to_string(r) + "-" +
               to_string(shard) + ".txt");
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < sizes[i]; j++)
      out << word(i * 243 + order[sel[i][j]]) << "\n";
}
struct Colors {
  unsigned char v[243];
  int n = 0;
  Colors(Mask rest, int need) {
    int color = 0;
    while (rest.first() >= 0) {
      Mask layer = rest;
      int vtx;
      ++color;
      while ((vtx = layer.first()) >= 0) {
        if (color >= need) {
          v[n++] = vtx;
        }
        rest.del(vtx);
        layer.del(vtx);
        layer.remove(graph[0][0][vtx]);
      }
    }
  }
};
template <bool final>
bool extend(int layer, int other, int depth, Mask cand, Mask next) {
  ++nodes[final ? 2 : 1];
  int need = sizes[layer] - depth;
  if (need == 0) {
    if constexpr (final) {
      save();
      return true;
    } else {
      ++dual;
      return extend<true>(other, layer, 0, next, {});
    }
  }
  if (cand.count() < need)
    return false;
  Colors c(cand, need);
  while (c.n) {
    int v = c.v[--c.n];
    sel[layer][depth] = v;
    if constexpr (final) {
      if (extend<true>(layer, other, depth + 1, cand & graph[0][0][v], {}))
        return true;
    } else {
      auto remain = next & graph[layer][other][v];
      if (remain.count() >= sizes[other] &&
          extend<false>(layer, other, depth + 1, cand & graph[0][0][v], remain))
        return true;
    }
    cand.del(v);
  }
  return false;
}
bool first(int depth, Mask cand, Mask b, Mask c) {
  ++nodes[0];
  if (depth == r) {
    if (!canonical())
      return false;
    uint64_t id = seeds++;
    if (id % shards != shard)
      return false;
    eligible++;
    if (eligible % 100000 == 0)
      cout << "checked " << eligible << " seed ordinal " << id
           << " paired rows " << dual << "\n"
           << flush;
    for (int large = (goal + 1 - r) / 2; large <= r; large++) {
      int small = goal - r - large;
      for (int opt = 0; opt < (large == small ? 1 : 2); opt++) {
        int firstRow = (b.count() <= c.count() ? 1 : 2);
        if (opt)
          firstRow = 3 - firstRow;
        sizes[firstRow] = large;
        sizes[3 - firstRow] = small;
        if (extend<false>(firstRow, 3 - firstRow, 0, firstRow == 1 ? b : c,
                          firstRow == 1 ? c : b))
          return true;
      }
    }
    return false;
  }
  Colors colors(cand, r - depth);
  while (colors.n) {
    int v = colors.v[--colors.n];
    sel[0][depth] = v;
    if (first(depth + 1, cand & graph[0][0][v], b & graph[0][1][v],
              c & graph[0][2][v]))
      return true;
    cand.del(v);
  }
  return false;
}
int main(int argc, char **argv) {
  if (argc < 2)
    return 1;
  r = stoi(argv[1]);
  shard = argc > 2 ? stoi(argv[2]) : 0;
  shards = argc > 3 ? stoi(argv[3]) : 1;
  if (argc > 4)
    goal = stoi(argv[4]);
  if ((goal != 35 && goal != 36) || r < (goal + 2) / 3 || r > 15 || shard < 0 ||
      shard >= shards)
    return 2;
  ifstream f("conflicts.txt");
  int a, b, m = 0;
  while (f >> a >> b) {
    bad[a][b] = bad[b][a] = true;
    ++m;
  }
  if (m != 33834)
    return 3;
  iota(order.begin(), order.end(), 0);
  int degree[243] = {};
  for (int i = 0; i < 243; i++)
    for (int j = 0; j < 243; j++)
      degree[i] += !bad[i][j];
  stable_sort(order.begin(), order.end(),
              [&](int i, int j) { return degree[i] > degree[j]; });
  for (int i = 0; i < 243; i++) {
    all.set(i);
    sw[i] = swapped(i);
    for (int j = 0; j < 243; j++)
      for (int p = 0; p < 3; p++)
        for (int q = 0; q < 3; q++)
          if ((p != q || i != j) &&
              !bad[p * 243 + order[i]][q * 243 + order[j]])
            graph[p][q][i].set(j);
  }
  sizes[0] = r;
  bool found = first(0, all, all, all);
  cout << (found ? "FOUND" : "exhausted") << " r=" << r << " shard " << shard
       << "/" << shards << " canonical=" << seeds << " checked=" << eligible
       << " paired rows=" << dual << " nodes=" << nodes[0] << "," << nodes[1]
       << "," << nodes[2] << "\n";
}
