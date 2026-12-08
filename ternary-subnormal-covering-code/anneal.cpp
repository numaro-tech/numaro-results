#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int length = 7;
constexpr int space = 2187;
constexpr int radius = 3;
constexpr int budget = 11;
constexpr std::array<int, length> places{729, 243, 81, 27, 9, 3, 1};
using Code = std::array<int, budget>;
using Ball = std::vector<uint16_t>;
using Residues = std::vector<std::bitset<space>>;

std::string word(int id) {
    std::string result;
    for (int place : places) result += char('0' + id / place % 3);
    return result;
}

int distance(int left, int right) {
    int result = 0;
    for (int place : places) result += left / place % 3 != right / place % 3;
    return result;
}

std::vector<Ball> make_balls(Residues& residues) {
    std::vector<Ball> balls(space);
    for (int left = 0; left < space; ++left) {
        for (int right = 0; right < space; ++right) {
            const int d = distance(left, right);
            if (d <= radius) balls[left].push_back(right);
            if (!residues.empty() && (d == 3 || d == 6)) residues[left].set(right);
        }
        if (balls[left].size() != 379) throw std::runtime_error("Incorrect ball size");
    }
    return balls;
}

bool has_clique(const std::array<unsigned, budget>& graph, unsigned choices, int size) {
    while (std::popcount(choices) >= size) {
        if (size == 1) return true;
        const unsigned vertex = std::countr_zero(choices);
        choices &= choices - 1;
        if (has_clique(graph, choices & graph[vertex], size - 1)) return true;
    }
    return false;
}

bool has_residue_core(const Code& centers, const Residues& residues) {
    if (residues.empty()) return false;
    std::array<unsigned, budget> graph{};
    for (int i = 0; i < budget; ++i) {
        for (int j = i + 1; j < budget; ++j) {
            if (residues[centers[i]][centers[j]]) graph[i] |= 1U << j;
        }
    }
    return has_clique(graph, (1U << budget) - 1, 7);
}

Code load(const char* path) {
    std::ifstream input(path);
    Code values{};
    for (int& value : values) {
        std::string text;
        if (!(input >> text) || text.size() != length || text.find_first_not_of("012") != text.npos)
            throw std::runtime_error("Expected eleven length-seven ternary words");
        value = std::stoi(text, nullptr, 3);
    }
    std::string extra;
    if (input >> extra) throw std::runtime_error("Unexpected extra center");
    auto sorted = values;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::runtime_error("Duplicate center");
    return values;
}

void save(const std::string& path, Code centers) {
    std::sort(centers.begin(), centers.end());
    const auto temp = path + ".tmp";
    {
        std::ofstream output(temp);
        for (int center : centers) output << word(center) << '\n';
        if (!output) throw std::runtime_error("Could not save search result");
    }
    if (std::rename(temp.c_str(), path.c_str()) != 0)
        throw std::runtime_error("Could not publish search result to its local path");
}

struct State {
    Code centers;
    std::array<uint8_t, space> counts{};
    std::array<uint8_t, space> selected{};
    std::array<uint16_t, space> holes{};
    std::array<uint16_t, space> location{};
    int missing = space;

    explicit State(const Code& initial, const std::vector<Ball>& balls): centers(initial) {
        for (int point = 0; point < space; ++point) holes[point] = location[point] = point;
        for (int center : initial) {
            selected[center] = true;
            add(balls[center]);
        }
    }

    void add(const Ball& covered) {
        for (int point : covered) {
            if (counts[point]++ != 0) continue;
            const auto back = holes[--missing];
            holes[location[point]] = back;
            location[back] = location[point];
        }
    }

    void remove(const Ball& covered) {
        for (int point : covered) {
            if (--counts[point] != 0) continue;
            holes[missing] = point;
            location[point] = missing++;
        }
    }
};

int point_move(int center, std::mt19937& rng) {
    const int place = places[rng() % length];
    const int symbol = center / place % 3;
    const int replacement = (symbol + 1 + (rng() & 1)) % 3;
    return center + (replacement - symbol) * place;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 6 && (argc != 7 || std::string(argv[6]) != "avoid-core")) {
        std::cerr << "usage: anneal SEED OUTPUT SECONDS RANDOM_SEED LEAST_COVERED_PENALTY [avoid-core]\n";
        return 2;
    }
    Code initial = load(argv[1]);
    const std::string output(argv[2]);
    const double limit = std::stod(argv[3]);
    std::mt19937 rng(std::stoul(argv[4]));
    const int penalty = std::stoi(argv[5]);
    if (!(limit > 0) || penalty < 0 || penalty >= 50) return 2;
    Residues residues(argc == 7 ? space : 0);
    const auto balls = make_balls(residues);
    while (has_residue_core(initial, residues)) {
        const int next = rng() % space;
        if (std::find(initial.begin(), initial.end(), next) == initial.end()) initial[rng() % budget] = next;
    }
    const auto started = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(); };
    Code best = initial;
    int best_missing = State(initial, balls).missing;
    int64_t attempts = 0;
    const std::array<int, budget + 1> cost{100, penalty, penalty / 4};
    std::array<int, budget + 1> gain{};
    for (int i = 0; i < budget; ++i) gain[i] = cost[i] - cost[i + 1];
    save(output, best);
    std::cout << "start " << best_missing << std::endl;

    for (int restart = 0; best_missing > 0 && elapsed() < limit; ++restart) {
        State state(restart % 6 == 5 ? initial : best, balls);
        const int steps = 40000 + (rng() % 160001);
        const double start_temperature = 55.0 + rng() % 120;
        for (int i = 0; i < steps; ++i) {
            if ((i % 1024 == 0) && elapsed() >= limit) break;
            const int slot = rng() % budget;
            const int old = state.centers[slot];
            const auto type = rng() % 100;
            int next = old;
            if (type < 62) {
                next = point_move(old, rng);
            } else if (type < 96) {
                const int hole = state.holes[rng() % state.missing];
                const auto& proposals = balls[hole];
                next = proposals[rng() % proposals.size()];
            } else {
                next = rng() % space;
            }
            if (state.selected[next]) continue;
            if (!residues.empty()) {
                Code proposal = state.centers;
                proposal[slot] = next;
                if (has_residue_core(proposal, residues)) continue;
            }

            int difference = 0;
            for (int point : balls[old]) difference += gain[state.counts[point] - 1];
            state.remove(balls[old]);
            for (int point : balls[next]) difference -= gain[state.counts[point]];
            const double fraction = 1.0 - double(i) / steps;
            const double temperature = 6.0 + start_temperature * fraction * fraction;
            const bool accept = difference <= 0 ||
                std::generate_canonical<double, 32>(rng) < std::exp(-difference / temperature);
            ++attempts;
            if (!accept) {
                state.add(balls[old]);
                continue;
            }
            state.add(balls[next]);
            state.selected[old] = false;
            state.selected[next] = true;
            state.centers[slot] = next;
            if (state.missing < best_missing) {
                best_missing = state.missing;
                best = state.centers;
                save(output, best);
                std::cout << "best " << best_missing << " after " << attempts
                          << " attempts and " << elapsed() << " seconds" << std::endl;
                if (!best_missing) break;
            }
        }
    }
    std::cout << "end " << best_missing << " after " << attempts
              << " attempts and " << elapsed() << " seconds" << std::endl;
}
