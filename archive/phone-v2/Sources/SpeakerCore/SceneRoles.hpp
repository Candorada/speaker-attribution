#pragma once
#include "Chapter.hpp"

namespace speaker {

// Different descriptions of an occupation can refer to the same speaker. Only
// offer a trained role if this scene also supplies a distinguishing qualifier.
inline string roleFamily(const string& token) {
    const string head = roleForm(token);
    if (head == "guard" || head == "sentinel" || head == "sentry" || head == "watchman")
        return "guard";
    return head;
}

inline string settingWord(const string& token) {
    if (token == "cage" || token == "dungeon" || token == "gaol" || token == "jailhouse") return "prison";
    return roleForm(token);
}

struct SceneRole {
    string name;
    Set qualifiers;
};

inline void enrichScene(Chapter& chapter, const vector<string>& lexicon) {
    std::unordered_map<string, vector<SceneRole>> roles;
    Set neededQualifiers;
    for (const string& name : lexicon) {
        const auto split = name.rfind(' ');
        if (split == string::npos || name.rfind("!system!", 0) == 0) continue;
        const string family = roleFamily(lower(name.substr(split + 1)));
        if (!roleHeads.count(family)) continue;
        Set qualifiers;
        for (const string& word : words(lower(name.substr(0, split))))
            if (!stop.count(word) || roleAdj.count(word)) qualifiers.insert(settingWord(word));
        if (!qualifiers.empty()) {
            neededQualifiers.insert(qualifiers.begin(), qualifiers.end());
            roles[family].push_back({name, std::move(qualifiers)});
        }
    }

    std::unordered_map<string, vector<int>> sceneWords;
    for (int p = 0; p < int(chapter.lines.size()); ++p) {
        for (const Word& w : chapter.lines[p].words) {
            if (w.inQuote || neededQualifiers.empty()) continue;
            string key = settingWord(w.low);
            if (!neededQualifiers.count(key)) continue;
            auto& occurrences = sceneWords[key];
            if (occurrences.empty() || occurrences.back() != p) occurrences.push_back(p);
        }
    }
    const auto near = [&](const string& token, int line) {
        const auto found = sceneWords.find(token);
        if (found == sceneWords.end()) return false;
        const auto& lines = found->second;
        auto it = std::lower_bound(lines.begin(), lines.end(), line - 12);
        return it != lines.end() && *it <= line + 12;
    };
    const auto add = [&](const string& name, const Word& w, int line, bool role, bool verb) {
        // Candidate expansion is optional at the chapter capacity limit.
        if (chapter.people.size() >= 256 && !chapter.ids.count(lower(name))) return;
        int id = chapter.ensure(name);
        if (id < 0) return;
        Person& person = chapter.people[id];
        auto pos = std::lower_bound(person.refs.begin(), person.refs.end(), w.a,
                                    [](const Ref& ref, int a) { return ref.a < a; });
        if (pos != person.refs.end() && pos->a == w.a) return;
        person.refs.insert(pos, {w.a, w.b, line, w.inQuote, false, false, verb, verb});
        if (role) {
            person.known = person.role = true;
            ++person.narration;
            person.actions += verb;
            if (verb && (chapter.subjects[line] < 0 || chapter.people[chapter.subjects[line]].role))
                chapter.subjects[line] = id;
        }
        chapter.maxCount = std::max(chapter.maxCount, int(person.refs.size()));
    };
    static const Set addressTitles = words("sir lady lord mister master mistress dr doctor professor captain commander reverend venerable elder sergeant lieutenant");
    static const Set physical = words("female male blond masked blind young old tall elderly pale");
    for (int p = 0; p < int(chapter.lines.size()); ++p) {
        const auto& ws = chapter.lines[p].words;
        for (int i = 0; i < int(ws.size()); ++i) {
            const Word& w = ws[i];
            if (w.inQuote) {
                // A form of address can introduce a participant before the narrator
                // supplies their name. It provides candidacy, never an assignment.
                if (i && ws[i-1].inQuote && addressTitles.count(ws[i-1].low) && w.cap &&
                    !stop.count(w.low) && !titles.count(w.low) && !roleWords.count(w.low))
                    add(chapter.canonicalWord(w), w, p, false, false);
                continue;
            }
            auto desc = roles.find(roleFamily(w.low));
            if (desc == roles.end()) continue;
            // Physical descriptors need to qualify this noun in the same phrase.
            Set modifiers;
            for (int j = i-1; j >= std::max(0, i-4); --j) {
                if (ws[j].inQuote || ws[j].b + 1 != ws[j+1].a ||
                    chapter.text[ws[j].b] != ' ' || stop.count(ws[j].low)) break;
                modifiers.insert(settingWord(ws[j].low));
            }
            int best = 0;
            const SceneRole* winner = nullptr;
            for (const auto& role : desc->second) {
                int score = 0;
                bool compatible = true;
                for (const string& q : role.qualifiers) {
                    if (physical.count(q) && !modifiers.count(q)) { compatible = false; break; }
                    if (modifiers.count(q)) score += 4;
                    else if (near(q, p)) ++score;
                }
                if (!compatible || score < 1) continue;
                if (score > best) { best = score; winner = &role; }
                else if (score == best) winner = nullptr;
            }
            if (winner) {
                const bool verb = i+1 < int(ws.size()) && !ws[i+1].inQuote && action(ws[i+1].low);
                add(winner->name, w, p, true, verb);
            }
        }
    }
    chapter.encodedState = chapter.save();
}
}
