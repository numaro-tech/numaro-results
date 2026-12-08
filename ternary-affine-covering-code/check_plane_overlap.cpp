// Verify residual radius-three set covers in the ternary seven-cube.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <map>
#include <utility>
#include <tuple>
#include <string>
#include <vector>

constexpr int size = 2187;
using Mask = std::array<uint64_t, (size + 63) / 64>;
std::array<Mask, size> balls;
std::vector<int> chosen;
long long visits;

int distance(int a, int b) {
    int result = 0;
    for (int i = 0; i < 7; ++i, a /= 3, b /= 3)
        result += a % 3 != b % 3;
    return result;
}

int coverage(const Mask& holes, const Mask& ball) {
    int count = 0;
    for (size_t j = 0; j < holes.size(); ++j)
        count += std::popcount(holes[j] & ball[j]);
    return count;
}

Mask subtract(Mask holes, int center) {
    for (size_t j = 0; j < holes.size(); ++j)
        holes[j] &= ~balls[center][j];
    return holes;
}

bool search(const Mask& holes, int count, int budget, const std::vector<int>& choices) {
    ++visits;
    if (!count) return true;
    if (!budget || choices.empty()) return false;
    std::vector<std::pair<int,int>> ranked;
    ranked.reserve(choices.size());
    int largest = 0;
    for (int c : choices) {
        int hits = coverage(holes, balls[c]);
        if (hits == count) {
            chosen.push_back(c);
            return true;
        }
        largest = std::max(largest, hits);
        if (hits) ranked.emplace_back(hits, c);
    }
    if (budget * largest < count || budget == 1) return false;
    std::sort(ranked.begin(), ranked.end());
    std::vector<int> candidates;
    for (auto [hits, c] : ranked)
        if (hits + (budget - 1) * largest >= count) candidates.push_back(c);
    if (budget == 2) {
        Mask permitted{};
        for (int c : candidates) permitted[c/64] |= uint64_t(1) << (c%64);
        for (auto it = ranked.rbegin(); it != ranked.rend() && 2*it->first >= count; ++it) {
            int c = it->second;
            auto remaining = subtract(holes,c);
            auto possibles = permitted;
            bool any = true;
            for (size_t j=0; j<remaining.size() && any; ++j) {
                for (uint64_t w = remaining[j]; w && any; w &= w-1) {
                    const auto& allowed = balls[64*j + std::countr_zero(w)];
                    uint64_t combined = 0;
                    for (size_t k=0; k<possibles.size(); ++k)
                        combined |= (possibles[k] &= allowed[k]);
                    any = combined != 0;
                }
            }
            if (any) {
                for (size_t j=0; j<possibles.size(); ++j) if (possibles[j]) {
                    chosen.push_back(64*j+std::countr_zero(possibles[j]));
                    chosen.push_back(c);
                    return true;
                }
            }
        }
        return false;
    }
    // The highest-ranked member of a solution must cover at least its average.
    for (auto it = ranked.rbegin(); it != ranked.rend(); ++it) {
        auto [hits, c] = *it;
        if (budget * hits < count) break;
        candidates.pop_back();
        if (search(subtract(holes, c), count - hits, budget - 1, candidates)) {
            chosen.push_back(c);
            return true;
        }
    }
    return false;
}

int main(int argc, char** argv) {
    const int limit = argc == 2 ? std::stoi(argv[1]) : 11;
    for (int c = 0; c < size; ++c)
        for (int x = 0; x < size; ++x)
            if (distance(x,c) <= 3) balls[c][x/64] |= uint64_t(1) << (x%64);
    int case_id, fixed;
    while (std::cin >> case_id >> fixed) {
        Mask holes{};
        for (int x = 0; x < size; ++x) holes[x/64] |= uint64_t(1) << (x%64);
        std::vector<int> fixed_ids;
        for (int j = 0, c; j < fixed; ++j) {
            std::cin >> c;
            fixed_ids.push_back(c);
            holes = subtract(holes,c);
        }
        std::vector<int> weights(size);
        long long mass = 0;
        for (int x = 0; x < size; ++x) {
            if (!(std::cin >> weights[x]) || weights[x] < 0) return 2;
            if (weights[x] && !(holes[x/64] >> (x%64) & 1)) return 3;
            mass += weights[x];
        }
        std::vector<std::pair<long long,int>> ranked;
        for (int c = 0; c < size; ++c) {
            long long hits = 0;
            for (int x = 0; x < size; ++x)
                if (balls[c][x/64] >> (x%64) & 1) hits += weights[x];
            ranked.emplace_back(hits,c);
        }
        // Interchange coordinates with identical columns on the fixed words.
        std::map<std::vector<int>,std::vector<int>> columns;
        for (int power=1; power<size; power*=3) {
            std::vector<int> col;
            for (int w: fixed_ids) col.push_back(w/power%3);
            columns[col].push_back(power);
        }
        std::vector<int> orbit(size);
        std::map<std::vector<int>,int> orbit_max;
        for (int x=0; x<size; ++x) {
            std::vector<int> key;
            for (const auto& [col, powers] : columns) {
                std::vector<int> slice;
                bool zero = std::all_of(col.begin(),col.end(),[](int v){return v==0;});
                for (int p : powers) {
                    int digit=x/p%3;
                    slice.push_back(zero && digit==2 ? 1 : digit);
                }
                std::sort(slice.begin(),slice.end());
                key.insert(key.end(),slice.begin(),slice.end());
            }
            auto [it, fresh] = orbit_max.emplace(key,x);
            orbit[x]=it->second;
            if (weights[x]!=weights[orbit[x]]) return 4;
        }
        std::vector<int> last(size);
        for (int x=0;x<size;++x) last[orbit[x]]=x;
        std::sort(ranked.begin(),ranked.end(),[&](auto a,auto b){
            return std::tuple(a.first,orbit[a.second],a.second) < std::tuple(b.first,orbit[b.second],b.second);
        });
        long long cap = ranked.back().first;
        int budget = limit-fixed;
        if (budget < 1 || mass <= 0) return 5;
        std::vector<int> candidates;
        for (auto [hits,c] : ranked)
            if (hits + (budget-1)*cap >= mass) candidates.push_back(c);
        int count = std::accumulate(holes.begin(),holes.end(),0,
            [](int n, uint64_t w){return n+std::popcount(w);});
        visits = 0;
        chosen.clear();
        for (auto it=ranked.rbegin(); it!=ranked.rend(); ++it) {
            auto [hits,c] = *it;
            if (budget * hits < mass) break;
            candidates.pop_back();
            if (c!=last[orbit[c]]) continue;
            if (search(subtract(holes,c),count-coverage(holes,balls[c]),budget-1,candidates)) {
                chosen.push_back(c);
                break;
            }
        }
        std::cout << case_id << " " << mass << " " << cap << " " << visits << " " << chosen.size();
        for (int c : chosen) std::cout << " " << c;
        std::cout << std::endl;
    }
}
