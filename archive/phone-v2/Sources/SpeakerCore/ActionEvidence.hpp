#pragma once
#include "Scored.hpp"
#include "ActionWeight.hpp"
namespace speaker {

// Quote followed by an independent action beat. Such a beat is weaker evidence
// than a reporting clause, especially if the character is responding to a voice.
inline int actionOwner(const Chapter& chapter, int index, bool& receiver) {
    receiver = false;
    const Unit& u = chapter.units[index];
    if (u.style != "double" || u.spans.size() != 1) return -1;
    const auto& line = chapter.lines[u.line];
    const auto [start, end] = u.spans.front();
    if (start - line.a > 3 || end >= line.b) return -1;
    const auto& ws = line.words;
    auto it = std::lower_bound(ws.begin(), ws.end(), end, [](const Word& w, int offset) { return w.a < offset; });
    if (it == ws.end() || it->inQuote || it->a-end > 6) return -1;
    const int owner = chapter.lookupName(*it);
    if (owner < 0 || (!it->cap && !chapter.people[owner].known)) return -1;
    static const Set motion = words("walk walks walked walking stride strides strode step steps stepped march marches marched"
        " move moves moved turn turns turned nod nods nodded shake shakes shook shrug shrugs shrugged smile smiles smiled"
        " grin grins grinned sigh sighs sighed frown frowns frowned fold folds folded raise raises raised lower lowers lowered"
        " pick picks picked tuck tucks tucked put puts pause pauses paused stand stands stood sit sits sat lean leans leaned");
    const auto subject = it++;
    if (it == ws.end() || it->inQuote) return -1;
    // In a direct listener clause, the only named actor can be the person who
    // hears the line. An unnamed voice should remain an option in that case.
    static const Set orients = words("turn turns turned look looks looked spin spins spun");
    static const Set perceives = words("hear hears heard recognize recognizes recognized recognised listen listens listened");
    static const Set external = words("voice caller speaker shout whisper question");
    bool direction = false, ownVoice = false, source = false;
    for (auto k = it + 1; k < ws.end() && k-it < 8 && !k->inQuote; ++k) {
        if (k->low == "toward" || k->low == "towards" || k->low == "to") direction = true;
        if (k->low == "own") ownVoice = true;
        if (external.count(k->low)) source = true;
    }
    if (source && !ownVoice && (perceives.count(it->low) || (orients.count(it->low) && direction))) {
        receiver = true;
        return owner;
    }
    if (!motion.count(it->low)) return -1;
    static const Set listener = words("voice voices speaker shout shouts shouting caller listener respond responding ignoring"
        " heard hearing words warning orders obey obeying obediently replying listening listened");
    for (auto w = subject + 1; w != ws.end(); ++w) {
        if (w->inQuote || listener.count(w->low)) return -1;
        const int other = chapter.lookupName(*w);
        if (other >= 0 && other != owner && !chapter.people[other].issuer && w->cap) return -1;
    }
    // A named addressee inside the line is particularly unlikely to own it.
    for (auto w = ws.begin(); w != subject; ++w)
        if (w->inQuote && chapter.lookupName(*w) == owner) return -1;
    return owner;
}

inline void applyActionEvidence(const Chapter& chapter, vector<ScoredUnit>& scores) {
    for (int i = 0; i < int(scores.size()); ++i) {
        auto& row = scores[i];
        if (row.hard || row.kind != 0) continue;
        bool receiver = false;
        const int owner = actionOwner(chapter, i, receiver);
        if (owner < 0) continue;
        const auto& ids = row.features.ids;
        auto pos = std::find(ids.begin(), ids.end(), owner);
        if (pos == ids.end()) continue;
        float& p = row.probs[size_t(pos - ids.begin())];
        if (receiver) {
            const float transfer = p * (1.f - listenerOwnershipRate);
            row.probs[0] += transfer;
            p -= transfer;
            continue;
        }
        const float total = 1.f + (actionEvidenceOdds - 1.f) * p;
        p *= actionEvidenceOdds;
        for (auto& probability : row.probs) probability /= total;
    }
}
}
