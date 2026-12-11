import Foundation

/// Apply the optional v4 chapter voice estimator after resolving quote speakers.
public extension BookVoiceAnnotator {
    func annotateV4(text: String, result: Data, previousState: Data? = nil) throws -> Data {
        let baseline = try annotate(text: text, result: result, previousState: previousState, chapterReview: true)
        guard var output = try JSONSerialization.jsonObject(with: baseline) as? [String:Any],
              let chapter = output["chapter"] as? Int, var cast = output["cast"] as? [[String:Any]],
              var quotes = output["quotes"] as? [[String:Any]], let events = output["voice_events"] as? [[String:Any]]
        else { throw InputError.chapter }
        let params = try ChapterEstimator.parameters.get()
        let p = PronounCoreference.chapterPassage(text,cast,quotes)
        let input = ChapterEstimator.features(p,events)
        var added: [String:[String:Any]] = [:]
        for i in cast.indices {
            guard let id = cast[i]["id"] as? String, let forms = input[id],
                  cast[i]["gender_hint"] as? String != "nonbinary" else { continue }
            let female = forms["female"] ?? Evidence(), male = forms["male"] ?? Evidence()
            var logit = 0.0
            for key in Set(female.counts.keys).union(male.counts.keys) {
                let difference = log1p(male.counts[key,default:0]) - log1p(female.counts[key,default:0])
                logit += params.weights[key,default:0] * difference
            }
            let form = logit > 0 ? "male" : "female", score = 1/(1+exp(-min(abs(logit),50)))
            let old = cast[i]["gender_hint"] as? String
            let cutoff = old == nil ? params.add : params.replace
            guard cutoff < 1, score >= cutoff, old != form,
                  let cue = forms[form]?.cue else { continue }
            let values: [String:Any] = ["voice_default":form,"gender_hint":form,"voice_basis":"chapter-evidence",
                "voice_provisional":true,"voice_confidence":(score*1e6).rounded()/1e6,
                "voice_evidence":["chapter":chapter,"start":cue.start,"end":cue.end,"reason":"chapter-evidence","form":form] as [String:Any]]
            added[id] = values
            cast[i].merge(values) { _,v in v }
        }
        for i in quotes.indices {
            if let id = quotes[i]["speaker_id"] as? String, let v = added[id] { quotes[i].merge(v) { _,new in new } }
        }
        output["cast"] = cast
        output["quotes"] = quotes
        if output["rows"] != nil { output["rows"] = quotes }
        output["voice_revision"] = "chapter-voices/v4"
        return try JSONSerialization.data(withJSONObject:output)
    }
}

private struct Evidence {
    var counts: [String:Double] = [:]
    var cue: (score:Double,start:Int,end:Int)?
    mutating func record(_ score: Double,_ start: Int,_ end: Int) {
        if cue == nil || score > cue!.score { cue = (score,start,end) }
    }
}

private enum ChapterEstimator {
    struct Model: Decodable {
        let weights: [String:Double]
        let add, replace: Double
    }
    static let parameters = Result<Model,Error> {
        guard let url = Bundle.module.url(forResource:"chapter-v4",withExtension:"json") else {
            throw BookVoiceAnnotator.InputError.missingResource("chapter-v4")
        }
        return try JSONDecoder().decode(Model.self,from:Data(contentsOf:url))
    }
    typealias P = PronounCoreference
    typealias EvidenceMap = [String:[String:Evidence]]
    static func features(_ p:P.Passage,_ events:[[String:Any]]) -> EvidenceMap {
        var stats: EvidenceMap = [:]
        for e in events {
            guard let id=e["character_id"] as? String, let form=e["form"] as? String, ["female","male"].contains(form),
                  let reason=e["reason"] as? String, let score=e["score"] as? Double,
                  let start=e["start"] as? Int, let end=e["end"] as? Int else { continue }
            stats[id,default:[:]][form,default:Evidence()].counts["event/"+reason,default:0] += 1
            stats[id,default:[:]][form,default:Evidence()].counts["events",default:0] += 1
            stats[id,default:[:]][form,default:Evidence()].record(score,start,end)
        }
        let t = p.tokens
        for (i,tok) in t.enumerated() {
            guard !tok.masked, let form = P.forms[tok.word], form != "they" else { continue }
            var near: [String:(Int,P.Mention)] = [:]
            let lo=P.precedingEnd(p,i-65), hi=P.precedingEnd(p,i+65)
            for m in p.mentions[lo..<hi] {
                guard abs(t[m.a].sentence-tok.sentence)<=3, t[m.a].raw.first?.isUppercase==true else {continue}
                let d=max(0,m.a-i-1,i-m.b)
                if d < (near[m.id]?.0 ?? Int.max) { near[m.id]=(d,m) }
            }
            let shortest = near.values.map{$0.0}.min()
            for (who,(distance,m)) in near {
                let left=m.b<=i, sent=abs(tok.sentence-t[m.a].sentence)
                let gap=left ? p.words[m.b..<i] : p.words[min(i+1,m.a)..<m.a]
                let between=near.values.contains{m.b <= $0.1.a && $0.1.a < i || i < $0.1.a && $0.1.a < m.a}
                let flags=[("one",near.count==1),("same",sent==0),("nearest",distance==shortest),
                           ("undisturbed",!between),("subject",m.a==0 || t[m.a].sentence != t[m.a-1].sentence),
                           ("preposition",m.a>0 && P.prep.contains(t[m.a-1].word)),("short",distance<=5),
                           ("names-only",!gap.contains(where:P.people.contains)),
                           ("unquoted",!t[min(m.b,i)..<max(m.a,i)].contains(where:{$0.masked}))]
                let d=distance<=3 ? "near" : (distance<=12 ? "mid" : "far")
                let side=left ? "before" : "after"
                let role:String
                switch tok.word {
                case "she","he": role="subject"
                case "herself","himself": role="reflexive"
                case "him": role="object"
                case "his": role="possessive"
                case "her":
                    role=i+1<t.count && t[i+1].word.allSatisfy(\.isLetter) && !P.prep.contains(t[i+1].word) ? "possessive" : "object"
                default: role="other"
                }
                let weight=1/(1+0.08*Double(distance)+Double(sent)+0.4*Double(near.count-1))
                var ev=stats[who]?[form] ?? Evidence()
                let base=[side,role,String(sent),d,side+"/"+d+"/"+String(sent),side+"/"+role+"/"+String(sent)]
                ev.counts["any",default:0] += weight
                for key in base { ev.counts[key,default:0] += weight }
                for (key,yes) in flags where yes {
                    ev.counts[key,default:0] += weight
                    ev.counts[key+"/"+side+"/"+role,default:0] += weight
                }
                ev.record(0.3*weight,tok.start,tok.end)
                stats[who,default:[:]][form]=ev
            }
        }
        return stats
    }
}
