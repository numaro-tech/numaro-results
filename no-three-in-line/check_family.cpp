// Validate simultaneous moves on a board already certified by verify_frame.
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Point = std::pair<int, int>;
constexpr int side = 131074;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <std::size_t N, typename Visitor>
void read_csv(const char* path, const char* header, Visitor visit) {
    std::ifstream input(path);
    std::string line;
    require(static_cast<bool>(std::getline(input, line)), "missing CSV header");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    require(line == header, "unexpected CSV header");
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::array<int, N> values;
        for (std::size_t i = 0; i < N; ++i) {
            if (i) require(row.get() == ',', "missing CSV separator");
            require(static_cast<bool>(row >> values[i]), "missing coordinate");
            require(values[i] >= 0 && values[i] < side, "coordinate outside grid");
        }
        row >> std::ws;
        require(row.eof(), "extra fields in row");
        visit(values);
    }
    require(input.eof(), "CSV read error");
}

Point line_direction(Point anchor, Point site) {
    auto dx = site.first - anchor.first;
    auto dy = site.second - anchor.second;
    auto divisor = std::gcd(dx, dy);
    if (dx < 0 || (dx == 0 && dy < 0)) divisor = -divisor;
    return {dx / divisor, dy / divisor};
}

int main(int argc, char** argv) try {
    require(argc == 3, "usage: check_family expanded.csv independent-moves.csv");
    std::map<Point, int> dot_at;
    read_csv<2>(argv[1], "x,y", [&](auto row) {
        int dot = static_cast<int>(dot_at.size());
        require(dot_at.emplace(Point{row[0], row[1]}, dot).second, "duplicate board site");
    });
    require(dot_at.size() == 197439, "wrong board size");

    const int original_count = static_cast<int>(dot_at.size());
    std::vector<bool> moved(original_count, false);
    std::vector<std::pair<Point, int>> destinations;
    read_csv<4>(argv[2], "old_x,old_y,new_x,new_y", [&](auto row) {
        Point source{row[0], row[1]}, target{row[2], row[3]};
        auto source_entry = dot_at.find(source);
        require(source_entry != dot_at.end(), "source is absent");
        int dot = source_entry->second;
        require(!moved[dot], "source is reused or was a destination");
        require(dot_at.emplace(target, dot).second, "destination is occupied or reused");
        moved[dot] = true;
        destinations.emplace_back(target, dot);
    });
    require(destinations.size() == 1110, "wrong move count");

    // A triple containing only original sites was excluded by verify_frame.
    // Through a destination, group all other dots' possible endpoints by line.
    // Two endpoints of the same dot cannot be occupied together.
    std::vector<std::pair<Point, int>> sites(dot_at.begin(), dot_at.end()), rays;
    rays.reserve(sites.size());
    for (auto [anchor, moved_dot] : destinations) {
        rays.clear();
        for (auto [site, dot] : sites) {
            if (dot != moved_dot) rays.emplace_back(line_direction(anchor, site), dot);
        }
        std::sort(rays.begin(), rays.end());
        for (std::size_t i = 1; i < rays.size(); ++i) {
            require(rays[i].first != rays[i-1].first || rays[i].second == rays[i-1].second,
                    "two distinct dots can share a line through a destination");
        }
    }
    std::cout << "VERIFIED points=197439 independent_moves=1110 arrangements>=2^1110\n";
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
