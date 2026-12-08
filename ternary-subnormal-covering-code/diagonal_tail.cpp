// Exhaust the repeated-tail case with class counts 4, 4, 3 and a diagonal final class.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Mask = __uint128_t;
constexpr int universe = 81;
constexpr std::array<int, 4> places{27, 9, 3, 1};
using Quartet = std::array<int, 4>;

Mask singleton(int index) { return Mask{1} << index; }

int popcount(Mask mask) {
    return std::popcount(uint64_t(mask)) + std::popcount(uint64_t(mask >> 64));
}

int first(Mask mask) {
    return uint64_t(mask) ? std::countr_zero(uint64_t(mask)) :
        64 + std::countr_zero(uint64_t(mask >> 64));
}

int choose(int n, int k) {
    int total = 1;
    for (int j = 1; j <= k; ++j) total = total * (n + 1 - j) / j;
    return total;
}

int rank(const Quartet& code) {
    int total = 0;
    for (int k = 0; k < int(code.size()); ++k) total += choose(code[k], k + 1);
    return total;
}

std::string word(int index) {
    std::string result;
    for (int place : places) result += char('0' + index / place % 3);
    return result;
}

struct Problem {
    std::array<std::array<uint8_t, universe>, universe> distance{};
    std::array<std::array<Mask, 4>, universe> nearby{};
    std::array<uint8_t, universe> diagonal_distance{};
    std::vector<std::array<int, universe>> symmetries;

    Problem() {
        std::array<std::string, universe> words;
        for (int index = 0; index < universe; ++index) words[index] = word(index);
        for (int a = 0; a < universe; ++a) {
            for (int b = 0; b < universe; ++b) {
                int d = 0;
                for (int k = 0; k < 4; ++k) d += words[a][k] != words[b][k];
                distance[a][b] = d;
                for (int radius = d; radius < 4; ++radius) nearby[a][radius] |= singleton(b);
            }
            diagonal_distance[a] = std::min({distance[a][0], distance[a][40], distance[a][80]});
        }

        std::array coordinates{0, 1, 2, 3};
        do {
            std::array alphabet{0, 1, 2};
            do {
                std::array<int, universe> transform{};
                for (int z = 0; z < universe; ++z) {
                    for (int index : coordinates) transform[z] = 3 * transform[z] + alphabet[words[z][index] - '0'];
                }
                symmetries.push_back(transform);
            } while (std::next_permutation(alphabet.begin(), alphabet.end()));
        } while (std::next_permutation(coordinates.begin(), coordinates.end()));
    }

    bool complete(const std::vector<Mask>& requirements, int remaining,
                  std::vector<int>& chosen) const {
        if (requirements.empty()) return true;
        if (!remaining) return false;
        if (remaining == 1) {
            Mask common = ~Mask{0};
            for (Mask allowed : requirements) common &= allowed;
            if (!common) return false;
            chosen.push_back(first(common));
            return true;
        }

        Mask disjoint = 0;
        int packing = 0;
        for (Mask allowed : requirements) {
            if (allowed & disjoint) continue;
            disjoint |= allowed;
            if (++packing > remaining) return false;
        }

        Mask choices = requirements.front();
        while (choices) {
            const int center = first(choices);
            const Mask bit = singleton(center);
            choices ^= bit;
            std::vector<Mask> pending;
            for (Mask allowed : requirements) {
                if (!(allowed & bit)) pending.push_back(allowed);
            }
            chosen.push_back(center);
            if (complete(pending, remaining - 1, chosen)) return true;
            chosen.pop_back();
        }
        return false;
    }

    bool repair(const Quartet& fixed, int budget, std::vector<int>& chosen) const {
        Mask forced = 0;
        std::vector<Mask> requirements;
        for (int point = 0; point < universe; ++point) {
            const int diagonal = diagonal_distance[point];
            const int d0 = std::min({distance[point][fixed[0]], distance[point][fixed[1]],
                                    distance[point][fixed[2]], distance[point][fixed[3]]});
            if (!diagonal || !d0) continue;
            const int radius = std::max(0, 5 - d0 - diagonal);
            if (!radius) forced |= singleton(point);
            else requirements.push_back(nearby[point][radius]);
        }

        if (popcount(forced) > budget) return false;
        for (Mask set = forced; set; set &= set - 1) chosen.push_back(first(set));
        requirements.erase(std::remove_if(requirements.begin(), requirements.end(),
                                          [&](Mask allowed) { return (allowed & forced) != 0; }),
                           requirements.end());
        std::sort(requirements.begin(), requirements.end(), [](Mask a, Mask b) {
            return popcount(a) < popcount(b);
        });
        return complete(requirements, budget - int(chosen.size()), chosen);
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) throw std::runtime_error("Specify the budget for the remaining class");
    const int budget = std::stoi(argv[1]);
    if (budget < 1 || budget > 5) throw std::runtime_error("Expected a budget from one to five");
    const Problem problem;
    std::vector<uint8_t> seen(choose(universe, 4));
    int representatives = 0;
    int covered = 0;
    for (int a = 0; a < universe; ++a)
        for (int b = a + 1; b < universe; ++b)
            for (int c = b + 1; c < universe; ++c)
                for (int d = c + 1; d < universe; ++d) {
                    const Quartet fixed{a, b, c, d};
                    if (seen[rank(fixed)]) continue;
                    ++representatives;
                    for (const auto& symmetry : problem.symmetries) {
                        Quartet image{symmetry[a], symmetry[b], symmetry[c], symmetry[d]};
                        std::sort(image.begin(), image.end());
                        auto& entry = seen[rank(image)];
                        if (!entry) {
                            entry = 1;
                            ++covered;
                        }
                    }
                    std::vector<int> chosen;
                    if (!problem.repair(fixed, budget, chosen)) continue;
                    for (int center : fixed) std::cout << word(center) << "000\n";
                    for (int center : chosen) std::cout << word(center) << "111\n";
                    for (int center : {0, 40, 80}) std::cout << word(center) << "222\n";
                    std::cerr << "FOUND after " << representatives << " representatives\n";
                    return 0;
                }
    if (covered != int(seen.size())) throw std::runtime_error("Incomplete orbit coverage");
    std::cerr << "EXHAUSTED " << representatives << " representatives across "
              << covered << " distinct quartets\n";
}
