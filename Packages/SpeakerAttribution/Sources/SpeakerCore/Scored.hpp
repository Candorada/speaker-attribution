#pragma once
#include "Chapter.hpp"
namespace speaker {
struct ScoredUnit {
    Row features;
    std::array<float,4> kinds;
    int kind;
    std::vector<float> probs;
    bool hard;
};
}
