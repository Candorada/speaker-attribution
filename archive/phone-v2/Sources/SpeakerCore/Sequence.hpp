#pragma once
#include "Scored.hpp"
#include "Model.hpp"

namespace speaker {
using SequenceFrame=std::vector<std::vector<std::array<float,48>>>;
SequenceFrame sequenceInputs(const Chapter&,const std::vector<ScoredUnit>&);
void scoreSequence(const SAModel&,const Chapter&,std::vector<ScoredUnit>&);
}
