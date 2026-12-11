import Foundation

/// Links English third-person pronouns to cast entries. Uncertain references emit no event.
public struct PronounCoreference {
    private struct Model: Decodable {
        let bias, cutoff, margin: Double
        let trees: [[[Double]]]
    }
    private struct ChapterModel: Decodable {
        let weights: [Double]
        let cutoff: Double
    }
    private struct DiscourseModel: Decodable {
        let weights: [Double]
        let bias, cutoff, margin: Double
    }
    private let model: Model
    private let chapterModel: ChapterModel?
    private let literaryModel: Model?
    private let discourseModel: DiscourseModel?
    public init(modelURL: URL, chapterModelURL: URL? = nil, literaryModelURL: URL? = nil, discourseModelURL: URL? = nil) throws {
        model = try JSONDecoder().decode(Model.self, from: Data(contentsOf: modelURL))
        literaryModel = try literaryModelURL.map { try JSONDecoder().decode(Model.self, from: Data(contentsOf: $0)) }
        discourseModel = try discourseModelURL.map {
            let fitted = try JSONDecoder().decode(DiscourseModel.self, from: Data(contentsOf: $0))
            guard fitted.weights.count == 16 else { throw CocoaError(.fileReadCorruptFile) }
            return fitted
        }
        chapterModel = try chapterModelURL.map {
            let fitted = try JSONDecoder().decode(ChapterModel.self, from: Data(contentsOf: $0))
            guard fitted.weights.count == 11 else { throw CocoaError(.fileReadCorruptFile) }
            return fitted
        }
    }
    public init() throws {
        guard let url = Bundle.module.url(forResource: "pronoun-coreference", withExtension: "json"),
              let chapterURL = Bundle.module.url(forResource: "literary-voices", withExtension: "json"),
              let literaryURL = Bundle.module.url(forResource: "literary-pronouns", withExtension: "json"),
              let discourseURL = Bundle.module.url(forResource: "discourse-pronouns", withExtension: "json")
        else { throw CocoaError(.fileNoSuchFile) }
        try self.init(modelURL: url, chapterModelURL: chapterURL, literaryModelURL: literaryURL, discourseModelURL: discourseURL)
    }
    private static func words(_ s: String) -> Set<String> { Set(s.split(separator:" ").map(String.init)) }
    private static let subjects = words("she he they")
    private static let possessives = words("her his their")
    private static let reflexives = words("herself himself themself")
    private static let ends = words(". ? !")
    private static let clauses = words(", ; : — – but while when because who which")
    static let prep = words("to by for with from of at about beside near against toward towards behind above under")
    private static let subordinate = words("where who which why when because whose whom that before after although until while since if whether as")
    private static let relations = words("mother father parent daughter son child sister brother sibling wife husband spouse partner aunt uncle cousin niece nephew grandmother grandfather friend teacher mentor pupil student employer employee boss assistant ally rival enemy companion commander captain guard prisoner guest host master servant")
    private static let perception = words("saw see sees seen observed observe observes noticed notice notices studied studies watched watch watches admired admires glimpsed glimpses examined examines noticed assessed inspected recognized recognised admired regarded admired scrutinized scrutinised monitored heard hears measured registered identified detected")
    static let people = words("man woman child boy girl boys girls children guards guard man men women soldiers soldier companion companions stranger strangers people crowd group person persons someone somebody anyone parents couple twins both everyone friends friend sister brother mother father aunt uncle wife husband daughter son visitor visitors captain officer maid servants servant teacher teachers enemies enemy prisoner prisoners workers team captives villagers others women men folks family")
    private static let verbs = words("raised lowered nodded smiled sighed blinked shook waved brushed rubbed closed opened lifted crossed folded touched scratched bit pursed steadied straightened pulled tucked stretched clenched threw turned walked ran sat stood paused frowned laughed arrived entered stopped froze hesitated winced blinked bowed shrugged glanced stepped murmured whispered said answered replied asked")
    private static let active = verbs.union(words("is was had has will would can did does became began went made took wrote met joined won moved worked played returned grew found"))
    private static let body = words("head eyes eye arms arm hand hands face chin shoulders shoulder fists fist lips lip cheek cheeks neck brow brows eyebrow eyebrows hair jaw knees knee throat mouth tongue chest feet foot teeth fingers finger gaze breath nose")
    private static let bodyActions = words("tilted cocked bowed nodded shook raised lifted lowered turned bent craned closed opened widened narrowed blinked rolled rubbed scratched brushed wiped pursed bit clenched folded crossed stretched shrugged flexed snapped straightened twisted")
    private static let reflexiveActions = words("braced steadied caught composed collected introduced reminded dressed excused blamed seated hurt cut taught found find prepared pulled")
    private static let interactions = words("trained training taught teaching greeted greeting thanked thanking invited inviting visited visiting rescued rescuing helped helping questioned questioning met meeting coached coaching followed following accompanied accompanying approached approaching comforted comforting")
    private static let modifiers = words("currently already still just quietly briefly slowly gently slightly suddenly constantly often always recently finally carefully sometimes again")
    private static let interactionAuxiliaries = modifiers.union(words("had has have is was been began to"))
    private static let titles = words("mr mrs ms miss dr prof sir lady lord")
    static let forms: [String:String] = {
        var m: [String:String] = [:]
        for (f,s) in [("female","she her hers herself"),("male","he him his himself"),("they","they them their theirs themself themselves")] {
            for w in words(s) { m[w] = f }
        }
        return m
    }()
    private static let partners = ["she":"her","he":"him","they":"them"]
    private static let expression = try! NSRegularExpression(pattern: #"[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]"#)
    private static let delimiters = [
        #"“[^”]*”"#, #""[^"]*""#, #"(?<!\w)‘[^’]*’(?!\w)"#, #"(?<!\w)'[^'\n]+'(?!\w)"#
    ].map { try! NSRegularExpression(pattern:$0) }
    struct Token {
        let word: String, raw: String
        let start: Int, end: Int, sentence: Int, paragraph: Int
        let masked: Bool
    }
    struct Mention {
        let a: Int, b: Int, id: String
    }
    struct Passage {
        let tokens: [Token], mentions: [Mention]
        let castStarts: Set<Int>
        var words: [String]
    }
    private typealias NameForms = [String:[([String],String)]]
    private static func norm(_ s: String) -> String { s.lowercased().precomposedStringWithCanonicalMapping }
    private static func matches(_ text: NSString, _ exp: NSRegularExpression) -> [NSRange] {
        exp.matches(in:text as String,range:NSRange(location:0,length:text.length)).map(\.range)
    }
    private static func castForms(_ cast: [[String:Any]]) -> NameForms {
        var people: [[String]:Set<String>] = [:]
        for person in cast {
            guard let name=person["name"] as? String, let id=person["id"] as? String else {continue}
            for surface in [name]+(person["aliases"] as? [String] ?? []) {
                let ns=surface as NSString, tokens=matches(ns,expression).map {norm(ns.substring(with:$0))}
                if let first=tokens.first, tokens.count<=10, forms[first]==nil {people[tokens,default:[]].insert(id)}
            }
        }
        var result:NameForms=[:]
        for (variant,ids) in people where ids.count==1 {result[variant[0],default:[]].append((variant,ids.first!))}
        for key in Array(result.keys) {result[key]!.sort {$0.0.count > $1.0.count}}
        return result
    }
    private static func passage(_ text:String,_ names:NameForms,_ quotes:[[String:Any]],inside:Bool) -> Passage {
        let ns=text as NSString, bytes=Array(text.utf8)
        var offsets=[0]
        for scalar in text.unicodeScalars {
            let old=offsets.last!
            if scalar.value>65535 {offsets.append(old)}
            offsets.append(old+scalar.utf8.count)
        }
        var masked:[(Int,Int)]=[]
        if !inside {
            for q in quotes {for s in q["spans"] as? [[Int]] ?? [] where s.count==2 && s[0]<s[1] {masked.append((s[0],s[1]))}}
            for rule in delimiters {for r in matches(ns,rule) {masked.append((offsets[r.location],offsets[NSMaxRange(r)]))}}
        }
        masked.sort {$0.0 < $1.0}
        var merged:[(Int,Int)]=[]
        for pair in masked {
            if let last=merged.last, pair.0<=last.1 {merged[merged.count-1].1=max(last.1,pair.1)}
            else {merged.append(pair)}
        }
        var tokens:[Token]=[], j=0, sentence=0, paragraph=0
        for r in matches(ns,expression) {
            let start=offsets[r.location], end=offsets[NSMaxRange(r)]
            while j<merged.count && merged[j].1<=start {j+=1}
            if let previous=tokens.last {
                if ends.contains(previous.word) && !previous.masked &&
                    (previous.word != "." || tokens.count<2 || !titles.contains(tokens[tokens.count-2].word)) {sentence+=1}
                if bytes[previous.end..<start].filter({$0==10}).count>=2 {
                    paragraph+=1
                    if !ends.contains(previous.word) {sentence+=1}
                }
            }
            let raw=ns.substring(with:r)
            tokens.append(Token(word:norm(raw),raw:raw,start:start,end:end,sentence:sentence,paragraph:paragraph,
                                masked:j<merged.count && merged[j].0<end))
        }
        let w=tokens.map(\.word)
        var mentions:[Mention]=[], castStarts=Set<Int>(), i=0
        while i<tokens.count {
            var found=false
            for (variant,id) in names[w[i]] ?? [] {
                let end=i+variant.count
                if end<=w.count && Array(w[i..<end])==variant {
                    if tokens[i].raw.first?.isUppercase == true { castStarts.insert(i) }
                    if tokens[i..<end].contains(where:{$0.masked}) { continue }
                    mentions.append(Mention(a:i,b:end,id:id));i=end;found=true;break
                }
            }
            if !found {i+=1}
        }
        return Passage(tokens:tokens,mentions:mentions,castStarts:castStarts,words:w)
    }
    static func chapterPassage(_ text: String, _ cast: [[String:Any]], _ quotes: [[String:Any]]) -> Passage {
        passage(text, castForms(cast), quotes, inside: false)
    }

    static func precedingEnd(_ p:Passage,_ i:Int) -> Int {
        var lo=0, hi=p.mentions.count
        while lo<hi {let mid=(lo+hi)/2;if p.mentions[mid].b<=i {lo=mid+1} else {hi=mid}}
        return lo
    }
    private static func nearby(_ p:Passage,_ i:Int) -> [String:[Mention]] {
        let t=p.tokens
        var map:[String:[Mention]]=[:]
        for m in p.mentions[..<precedingEnd(p,i)].reversed() {
            if i-m.b>65 || t[i].sentence-t[m.b-1].sentence>2 || t[i].paragraph-t[m.b-1].paragraph>1 {break}
            map[m.id,default:[]].append(m)
        }
        return map
    }
    private static func features(_ p:Passage,_ i:Int,_ near:[String:[Mention]],_ owner:String) -> [Double] {
        let t=p.tokens, w=p.words, c=near[owner]!, m=c[0], a=m.a, b=m.b
        let gap=w[b..<i],dist=gap.count, left=a>0 ? w[a-1] : ""
        let next=i+1<w.count ? w[i+1] : "", following=b<w.count ? w[b] : ""
        let others=near.filter {$0.key != owner}.flatMap(\.value)
        let previous=p.mentions.prefix {$0.b<=i}
        func flag(_ condition:Bool)->Double {condition ? 1:0}
        func cap(_ count:Int,_ bound:Int)->Double {Double(min(count,bound))/Double(bound)}
        return [
            cap(dist,65),1/(1+Double(dist)),cap(t[i].sentence-t[b-1].sentence,3),
            flag(t[i].paragraph != t[b-1].paragraph),cap(others.filter{$0.a>=b}.count,4),
            cap(others.filter{t[$0.a].sentence==t[i].sentence}.count,4),cap(near.count,6),cap(c.count,4),
            flag(prep.contains(left)),flag(a==0 || t[a].sentence != t[a-1].sentence),
            flag(subjects.contains(w[i])),flag(possessives.contains(w[i])),flag(reflexives.contains(w[i])),
            cap(gap.filter{clauses.contains($0)}.count,4),cap(gap.filter{verbs.contains($0)}.count,3),
            cap(gap.filter{forms[$0] != nil}.count,3),flag(gap.contains("and")),flag(gap.contains("that")),
            flag(body.contains(next)),flag(gap.first.map{verbs.contains($0)} ?? false),flag(left=="and" || left=="or"),
            flag(gap.contains(where:prep.contains)),cap(gap.filter{people.contains($0)}.count,3),flag(t[b..<i].contains(where:{$0.masked})),
            flag(active.contains(following) || following.hasSuffix("ed") || following.hasSuffix("ing")),
            flag(following=="'" || following=="’"),flag(prep.contains(following)),flag(clauses.contains(following)),
            flag(clauses.contains(left)),flag(previous.first?.id==owner),cap(previous.filter{$0.id==owner}.count,7),
            flag(gap.contains{"his"==$0 || "her"==$0 || "their"==$0}),flag(a>=2 && prep.contains(w[a-2])),
            flag(["a","an","the"].contains(left)),flag(others.contains{t[$0.a].sentence==t[a].sentence}),
            flag(["in","as","at","on"].contains(following)),flag(gap.contains("with") || gap.contains("to")),
            flag(i>0 && ["that","because","when","where","since","as","and","but"].contains(w[i-1]))
        ]
    }
    private static func probability(_ x:[Double], _ model:Model) -> Double {
        var s=model.bias
        for tree in model.trees {
            var n=0
            while tree[n][0]>=0 {
                let node=tree[n]
                n=Int(x[Int(node[0])]<=node[1] ? node[2]:node[3])
            }
            s+=tree[n][1]
        }
        return 1/(1+exp(-max(-50,min(50,s))))
    }

    private func rank(_ p:Passage,_ i:Int,_ near:[String:[Mention]]) -> [(Double,String)] {
        let result=near.keys.map { owner in (Self.probability(Self.features(p,i,near,owner), model), owner) }
        return result.sorted {$0.0==$1.0 ? $0.1>$1.1 : $0.0>$1.0}
    }
    private func resolve(_ p:Passage,_ i:Int) -> (String,String,Double)? {
        let t=p.tokens, w=p.words, pron=w[i]
        guard !t[i].masked, i==0 || w[i-1] != "/" else {return nil}
        let near=Self.nearby(p,i)
        guard let latest=near.values.compactMap(\.first).max(by:{$0.a<$1.a}) else {return nil}
        let a=latest.a,b=latest.b,who=latest.id, gap=Array(w[b..<i])
        let sent=t[i].sentence-t[b-1].sentence, next=i+1<w.count ? w[i+1]:""
        if let pair=Self.partners[pron],i+2<w.count,w[i+1]=="/",w[i+2]==pair,
            [["("],["uses"],[",","who","uses"]].contains(gap) {return (who,"declared-pronouns",1)}
        if ["him","them","themselves","hers","theirs"].contains(pron) {return nil}
        if pron=="her" && (next.isEmpty || !next.allSatisfy(\.isLetter) || Self.prep.contains(next) || Self.clauses.contains(next) ||
            Self.forms[next] != nil || ["a","an","the","and","was","is","then","up","down","back","out"].contains(next) ||
            i>0 && Self.prep.contains(w[i-1])) {return nil}
        if Self.possessives.contains(pron) && next != "own" {
            if Self.relations.contains(next) && gap.suffix(4).contains(where:{["is","was","were","are","be","been","became","become","remained"].contains($0)}) {return nil}
            if sent==0 && gap.contains(where:{Self.perception.contains($0) || Self.possessives.contains($0)}) {return nil}
        }
        let previous=near.values.flatMap{$0}.filter{t[$0.a].sentence==t[b-1].sentence}
        var local=max(0,a-17)
        if a>0 { for k in stride(from:a-1,through:max(0,a-17),by:-1) where t[k].sentence != t[a].sentence {local=k+1;break} }
        let clause=w[local..<i], unknown=clause.contains(where:Self.people.contains)
        let other=(local..<i).contains {k in
            t[k].raw.first?.isUppercase==true && w[k].allSatisfy(\.isLetter) && Self.forms[w[k]]==nil &&
            !["i","the","a","when","as","at","after","but","then"].contains(w[k]) &&
            !previous.contains(where:{$0.a<=k && k<$0.b})
        }
        if w[max(local,a-2)..<min(w.count,b+2)].contains("and") || clause.contains("both") || t[b..<i].contains(where:{$0.masked}) {return nil}
        let competing=previous.contains{$0.id != who}
        if (Self.possessives.contains(pron) || Self.reflexives.contains(pron)) && sent==0 && !competing && !unknown && !other &&
            gap.count<=4 && !gap.contains(where:{Self.prep.contains($0) || Self.clauses.contains($0)}) {
            let action=gap.contains(where:Self.verbs.contains) || (next=="own" && gap.contains{$0.hasSuffix("ed")}) ||
                (Self.reflexives.contains(pron) && (gap.isEmpty || gap.count==1 && Self.forms[gap[0]]==nil))
            if action && (next=="own" || Self.body.contains(next) || Self.reflexives.contains(pron)) {return (who,"subject-linked-possession",0.98)}
        }
        if Self.subjects.contains(pron) && sent==1 && !competing && !unknown && !other && t[i].paragraph-t[b-1].paragraph<=1 &&
            gap.count<=12, let first=gap.first, let last=gap.last, Self.ends.contains(last), Self.verbs.contains(first),
            !gap.contains(where:{Self.clauses.contains($0) || $0=="and" || $0=="or"}) {return (who,"continuing-subject",0.97)}
        if Self.forms[pron]=="they" || near.count<2 || (competing && sent>0 && Self.subjects.contains(pron) && gap.count<10) {return nil}
        if (unknown && gap.count<5) || (other && gap.isEmpty) {return nil}
        let ranks=rank(p,i,near)
        let winner=near[ranks[0].1]![0], referenceGap=w[winner.b..<i]
        if Self.subjects.contains(pron) && referenceGap.contains(where:Self.subordinate.contains) {return nil}
        if Self.possessives.contains(pron) && sent==0 && referenceGap.suffix(3).contains(where:Self.prep.contains) {return nil}
        guard ranks[0].0>=model.cutoff && ranks[0].0-ranks[1].0>=model.margin else {return nil}
        return (ranks[0].1,"learned-narrative-coreference",ranks[0].0)
    }
    private typealias StructuralLink = (owner: String, reason: String, strength: Double, ready: Int)

    private static func boundSubject(_ p: Passage, _ i: Int, _ m: Mention) -> StructuralLink? {
        let t = p.tokens, w = p.words
        guard i - m.b <= 10, t[m.a].sentence == t[i].sentence, t[m.a].raw.first?.isUppercase == true,
              !t[m.a...i].contains(where: { $0.masked }) else { return nil }
        if m.a > 0, t[m.a-1].sentence == t[m.a].sentence, !t[m.a-1].masked,
           !ends.contains(w[m.a-1]), w[m.a-1] != ";", w[m.a-1] != ":" { return nil }
        let path = w[m.b..<i].filter { !modifiers.contains($0) }
        if possessives.contains(w[i]), i+1 < w.count, body.contains(w[i+1]),
           path.count == 1, bodyActions.contains(path[0]) {
            return (m.id, "named-body-action", 0.98, i+1)
        }
        if possessives.contains(w[i]), i+1 < w.count, body.contains(w[i+1]), path.count >= 5,
           bodyActions.contains(path[0]), path[1] == w[i], body.contains(path[2]), bodyActions.contains(path.last!),
           [[",","then"],["and"],[",","and","then"],["and","then"]].contains(Array(path[3..<(path.count-1)])) {
            return (m.id, "coordinated-body-actions", 0.98, i+1)
        }
        guard reflexives.contains(w[i]) else { return nil }
        if path.count == 1 && reflexiveActions.contains(path[0]) ||
            path.count == 4 && ["was","is","seemed","felt"].contains(path[0]) &&
            ["surprised","pleased","relieved","ashamed","afraid","startled","determined","ready"].contains(path[1]) &&
            path[2] == "to" && reflexiveActions.contains(path[3]) {
            return (m.id, "bound-narrative-reflexive", 0.99, i)
        }
        return nil
    }

    private struct Interaction {
        let patient: String
        let subject, nextSubject, objective: Int
    }

    private static func interaction(_ p: Passage, _ i: Int, _ m: Mention) -> Interaction? {
        let t = p.tokens, w = p.words
        guard ["he","she"].contains(w[i]), i-m.b <= 64, m.a >= 2, m.b < i,
              t[m.a].raw.first?.isUppercase == true, interactions.contains(w[m.a-1]), ends.contains(w[m.b]),
              t[i].paragraph-t[m.b-1].paragraph <= 2 else { return nil }
        var turns = 0
        for k in m.b+1..<i {
            guard t[k].masked, forms[w[k]] == nil, !people.contains(w[k]), !p.castStarts.contains(k) else { return nil }
            if !t[k-1].masked { turns += 1 }
        }
        guard turns <= 1 else { return nil }
        var subject = m.a-2
        while subject >= 0, m.a-subject <= 8, interactionAuxiliaries.contains(w[subject]) { subject -= 1 }
        let opposite = w[i] == "she" ? "he" : "she"
        guard subject >= 0, w[subject] == opposite, !t[subject..<m.b].contains(where: { $0.masked }) else { return nil }
        let target = opposite == "he" ? "him" : "her"
        for k in i+1..<min(i+24,w.count) {
            if t[k].sentence != t[i].sentence || t[k].masked || people.contains(w[k]) || subjects.contains(w[k]) ||
                ["and","but","or","who","which"].contains(w[k]) || t[k].raw.first?.isUppercase == true { break }
            if w[k] == target, prep.contains(w[k-1]) {
                if target == "her", k+1 < w.count, w[k+1].allSatisfy(\.isLetter), !prep.contains(w[k+1]),
                    !["again","instead","too","quietly"].contains(w[k+1]) { continue }
                return Interaction(patient: m.id, subject: subject, nextSubject: i, objective: k)
            }
        }
        return nil
    }

    private static func partnerEvents(_ p: Passage, _ scenes: [Interaction], _ bound: [(Int,String)]) -> [[String:Any]] {
        let t = p.tokens, w = p.words
        var result: [[String:Any]] = []
        for scene in scenes {
            let obj = scene.objective, form = forms[w[scene.subject]]!
            for (cue,owner) in bound where obj < cue && cue <= obj+21 && forms[w[cue]] == form && owner != scene.patient {
                let name = p.mentions[precedingEnd(p,cue)-1].a
                guard name > obj+1 else { continue }
                let gap = w[(obj+1)..<name]
                guard let last = gap.last, ends.contains(last), !gap.dropLast().contains(where: ends.contains),
                      t[name].sentence == t[obj].sentence+1, t[name].paragraph-t[obj].paragraph <= 1,
                      !t[obj..<name].contains(where: { $0.masked }),
                      !gap.contains(where: { people.contains($0) || subjects.contains($0) }),
                      !t[(obj+1)..<name].contains(where: { $0.raw.first?.isUppercase == true }),
                      bound.contains(where: { $0.0 < scene.subject && $0.1 == owner && forms[w[$0.0]] == form })
                else { continue }
                let possessive = form == "male" ? "his" : "her"
                let possessions = ((scene.nextSubject+1)..<obj).filter { w[$0] == possessive }
                for k in [scene.subject]+possessions+[obj] {
                    result.append(["character_id":owner,"form":form,"start":t[k].start,"end":t[k].end,
                                   "available_at":t[min(cue+1,w.count-1)].end,"reason":"grounded-dialogue-partner","score":0.94])
                }
                break
            }
        }
        return result
    }

    private func read(_ p:Passage,_ offset:Int,_ availability:Int,_ quoted:Bool,_ speaker:String?,_ out:inout [[String:Any]],
                      context: ChapterContext? = nil) {
        let w=p.words
        var prior:(Int,String)?
        var scenes: [Interaction] = [], bound: [(Int,String)] = []
        for i in w.indices {
            guard let form=Self.forms[w[i]] else {continue}
            var structural: StructuralLink?
            if !p.tokens[i].masked {
                let end = Self.precedingEnd(p,i)
                if end > 0 {
                    let name = p.mentions[end-1]
                    structural = Self.boundSubject(p,i,name)
                    if let structural, !quoted {
                        bound.append((i,structural.owner))
                    } else if structural == nil, !quoted, let scene = Self.interaction(p,i,name) {
                        scenes.append(scene)
                        structural = (scene.patient,"contrasting-participants",0.95,min(scene.objective+1,w.count-1))
                    }
                }
            }
            var link=structural.map { ($0.owner,$0.reason,$0.strength) } ?? resolve(p,i)
            if link==nil && !p.tokens[i].masked && Self.subjects.contains(w[i]), let (j,owner)=prior {
                var gap=Array(w[j+1..<i])
                let adverbs=Self.words("later then eventually finally now again")
                if let last=gap.last,adverbs.contains(last) {gap.removeLast()}
                if p.tokens[i].sentence-p.tokens[j].sentence==1 && p.tokens[i].paragraph-p.tokens[j].paragraph<=1 &&
                    (2...5).contains(gap.count),let first=gap.first, let last=gap.last,Self.verbs.contains(first),Self.ends.contains(last),
                    !gap.contains(where:{Self.people.contains($0)||Self.clauses.contains($0)||["and","or"].contains($0)||Self.forms[$0] != nil}),
                    !p.tokens[j..<i].contains(where:{$0.masked}),!p.mentions.contains(where:{j<$0.a && $0.a<i}),
                    !p.tokens[j+1..<i].contains(where:{$0.raw.first?.isUppercase==true && !adverbs.contains($0.word)}) {
                    link=(owner,"continuing-pronoun",0.96)
                }
            }
            if quoted && link?.1=="learned-narrative-coreference" {link=nil}
            if quoted, let speaker, i>=2,i+2<w.count, w[i-2]=="i",w[i-1]=="use",let pair=Self.partners[w[i]],w[i+1]=="/",w[i+2]==pair {
                link=(speaker,"self-declared-pronouns",1)
            }
            var literary = false
            if link == nil, !quoted, !p.tokens[i].masked, form != "they", let context, let literaryModel,
               let hit = Self.literaryLink(p, i, context, literaryModel) {
                link=(hit.1,"learned-literary-coreference",hit.0)
                literary=true
            }
            if Self.subjects.contains(w[i]) {prior = literary ? nil : link.map{(i,$0.0)}}
            guard let (owner,reason,score)=link else {continue}
            let last=literary ? w.count-1 : min(w.count-1,structural?.ready ?? (i+(reason.hasSuffix("declared-pronouns") ? 2 : 1)))
            out.append(["character_id":owner,"form":form,"start":offset+p.tokens[i].start,"end":offset+p.tokens[i].end,
                        "reason":reason,"score":(score*1e6).rounded()/1e6,"available_at":max(availability,offset+p.tokens[last].end)])
        }
        if !scenes.isEmpty {
            let partners = Self.partnerEvents(p,scenes,bound)
            let starts = Set(partners.compactMap { $0["start"] as? Int })
            out.removeAll { starts.contains($0["start"] as! Int) }
            out.append(contentsOf: partners)
        }
    }
    public func evidence(text:String,cast:[[String:Any]],quotes:[[String:Any]],chapterReview:Bool = false) -> [[String:Any]] {
        analyze(text:text,cast:cast,quotes:quotes,chapterReview:chapterReview).events
    }
    func analyze(text:String,cast:[[String:Any]],quotes:[[String:Any]],chapterReview:Bool)
        -> (events:[[String:Any]], estimates:[String:[String:Any]], eligible:Set<String>) {
        let names=Self.castForms(cast), ids=Set(cast.compactMap{$0["id"] as? String}), bytes=Array(text.utf8)
        let narration=Self.passage(text,names,quotes,inside:false)
        let context=chapterReview ? chapterModel.map { Self.chapterContext(narration, quotes, $0) } : nil
        var out:[[String:Any]]=[]
        read(narration,0,0,false,nil,&out,context: context)
        if let discourseModel, let context {
            let extra = Self.discourseEvents(narration,out,context,discourseModel)
            out.append(contentsOf: extra)
        }
        for q in quotes {
            guard let kind=q["kind"] as? String, ["speech","thought"].contains(kind),
                  let spans=q["spans"] as? [[Int]],let last=spans.last,last.count==2 else {continue}
            let id=q["speaker_id"] as? String, speaker=id.flatMap {ids.contains($0) ? $0:nil}
            for span in spans where span.count==2 && span[0]>=0 && span[1]<=bytes.count && span[0]<span[1] {
                guard let part=String(bytes:bytes[span[0]..<span[1]],encoding:.utf8) else {continue}
                read(Self.passage(part,names,[],inside:true),span[0],last[1],true,speaker,&out)
            }
        }
        out.sort { a,b in
            let left=(a["available_at"] as! Int,a["start"] as! Int), right=(b["available_at"] as! Int,b["start"] as! Int)
            return left<right
        }
        return (out,context?.estimates ?? [:],context?.eligible ?? [])
    }
}

private extension PronounCoreference {
    static let animateActions = verbs.union(perception).union(words("spoke cried told felt thought grinned stared glared"))

    struct Support {
        var features = Array(repeating: 0.0, count: 11)
        var mentions = Set<Int>(), sentences = Set<Int>(), cues = 0
        var cueWeights: [Int:Double] = [:]
        var strong = 0.0

        mutating func record(_ weight: Double, _ conditions: [Bool], _ name: Int, _ sentence: Int) {
            for index in conditions.indices where conditions[index] { features[index] += weight }
            if weight >= 0.12 {
                mentions.insert(name)
                sentences.insert(sentence)
                cues += 1
                features[9] = Double(mentions.count)
                features[10] = Double(sentences.count)
            }
        }
    }

    struct ChapterContext {
        var totals: [String:[String:Support]] = [:]
        var estimates: [String:[String:Any]] = [:]
        var logits: [String:Double] = [:]
        var eligible: Set<String> = []
    }

    static let femaleTitles = words("mrs miss ms madam lady queen princess duchess countess")
    static let maleTitles = words("mr sir lord king prince duke baron")
    static let speechTags = words("said says asked asks replied replies answered answers whispered whispers shouted shouts murmured murmurs cried cries exclaimed exclaims called calls muttered mutters added adds")

    private static func discourseEvents(_ p: Passage, _ anchors: [[String:Any]], _ context: ChapterContext,
                                        _ model: DiscourseModel) -> [[String:Any]] {
        let w=p.words, t=p.tokens
        let byStart = Dictionary(uniqueKeysWithValues: t.indices.map { (t[$0].start,$0) })
        let occupied = Set(anchors.compactMap { $0["start"] as? Int })
        var strong: [String:Set<String>] = [:]
        var references: [(index:Int,id:String,form:String,strength:Double)] = []
        for event in anchors {
            guard let start=event["start"] as? Int, let i=byStart[start], !t[i].masked,
                  let form=event["form"] as? String, form=="male" || form=="female",
                  let id=event["character_id"] as? String, let score=event["score"] as? Double else { continue }
            let learned = event["reason"] as? String == "learned-literary-coreference"
            if !learned { strong[id,default: []].insert(form) }
            references.append((i,id,form,learned ? 0.7*score : 1))
        }
        references.sort { $0.index < $1.index }
        let names = p.mentions.compactMap { m -> (index:Int,id:String,tag:Bool)? in
            guard t[m.a].raw.first?.isUppercase == true else { return nil }
            let tag = m.b < w.count && !t[m.b].masked && speechTags.contains(w[m.b]) ||
                m.a > 0 && !t[m.a-1].masked && speechTags.contains(w[m.a-1])
            return (m.a,m.id,tag)
        }
        var out: [[String:Any]] = []
        var nameFrom=0, nameTo=0, refFrom=0, refTo=0
        for i in w.indices {
            guard !t[i].masked, let form=forms[w[i]], form != "they", !occupied.contains(t[i].start) else { continue }
            while nameFrom < names.count && names[nameFrom].index < i-220 { nameFrom+=1 }
            while nameTo < names.count && names[nameTo].index <= i+220 { nameTo+=1 }
            while refFrom < references.count && references[refFrom].index < i-220 { refFrom+=1 }
            while refTo < references.count && references[refTo].index <= i+220 { refTo+=1 }
            func distance(_ j: Int) -> Double {
                let ds=abs(t[i].sentence-t[j].sentence), dp=abs(t[i].paragraph-t[j].paragraph)
                guard ds<=12 && dp<=10 else { return 0 }
                return 1/(1+Double(abs(i-j))/24+0.15*Double(ds)+0.35*Double(dp))
            }
            var scene: [String:[Double]] = [:]
            for name in names[nameFrom..<nameTo] {
                let d=distance(name.index)
                guard d>0 else { continue }
                var v=scene[name.id] ?? Array(repeating:0,count:7)
                let k=name.index>i ? 1 : 0
                v[k]=max(v[k],d)
                v[2]+=d
                if name.tag { v[3]=max(v[3],d) }
                scene[name.id]=v
            }
            for ref in references[refFrom..<refTo] {
                let d=distance(ref.index)*ref.strength
                guard d>0 else { continue }
                var v=scene[ref.id] ?? Array(repeating:0,count:7)
                let k = ref.form == form ? (ref.index>i ? 5 : 4) : 6
                v[k]=max(v[k],d)
                scene[ref.id]=v
            }
            let mass=max(1,scene.values.reduce(0) { $0+$1[2] })
            let nearbyActors=t[max(0,i-12)..<min(t.count,i+13)].filter { !$0.masked && people.contains($0.word) }.count
            let other = form=="male" ? "female" : "male"
            var ranked: [(Double,String)] = []
            for (id,v) in scene {
                let rivals=scene.filter { $0.key != id }.values
                let same=strong[id]?.contains(form)==true, opposite=strong[id]?.contains(other)==true
                let signed=(context.logits[id] ?? 0)*(form=="male" ? 1 : -1)
                let rivalName = rivals.map { max($0[0],$0[1]) }.max() ?? 0.0
                let rivalRef = rivals.map { max($0[4],$0[5]) }.max() ?? 0.0
                let row: [Double] = [tanh(signed/2),Double((same ? 1 : 0)-(opposite ? 1 : 0)),v[0],v[1],v[2]/mass,
                           v[3],v[4],v[5],v[6],rivalName,rivalRef,log1p(Double(rivals.count)),
                           log1p(Double(nearbyActors)),subjects.contains(w[i]) ? 1.0 : 0.0,
                           possessives.contains(w[i]) ? 1.0 : 0.0,log1p(v[2])]
                let logit = model.bias + zip(row,model.weights).reduce(0.0) { $0+$1.0*$1.1 }
                ranked.append((1/(1+exp(-max(-50,min(50,logit)))),id))
            }
            ranked.sort { $0 > $1 }
            guard let first=ranked.first, let winner=scene[first.1],
                  winner[4]>0 || winner[5]>0 || (strong[first.1]?.contains(form)==true &&
                      strong[first.1]?.contains(other) != true && (winner[0]>0 || winner[1]>0)),
                  first.0>=model.cutoff,
                  first.0-(ranked.dropFirst().first?.0 ?? 0)>=model.margin else { continue }
            out.append(["character_id":first.1,"form":form,"start":t[i].start,"end":t[i].end,
                        "available_at":t[t.count-1].end,"reason":"learned-discourse-coreference","score":(first.0*1e6).rounded()/1e6])
        }
        return out
    }

    static let auxWords = words("am is are was were be been being have has had do does did could would should can will might must")
    static let conjunctions = words("and or both either neither nor")
    static func wordClass(_ w: String) -> Int {
        if ends.contains(w) { return 1 }
        if clauses.contains(w) || subordinate.contains(w) { return 2 }
        if conjunctions.contains(w) { return 3 }
        if subjects.contains(w) { return 4 }
        if forms[w] != nil { return 5 }
        if prep.contains(w) { return 6 }
        if auxWords.contains(w) { return 7 }
        if body.contains(w) { return 8 }
        if people.contains(w) { return 9 }
        if perception.contains(w) { return 10 }
        if verbs.contains(w) { return 11 }
        if ["a","an","the"].contains(w) { return 12 }
        if w.hasSuffix("ed") { return 13 }
        if w.hasSuffix("ing") { return 14 }
        if w == "’" || w == "'" { return 15 }
        return 0
    }

    private static func literaryLink(_ p: Passage, _ i: Int, _ context: ChapterContext, _ model: Model) -> (Double,String)? {
        let w=p.words, t=p.tokens, form=forms[w[i]]!, other = form == "male" ? "female" : "male"
        let agreement = form == "male" ? 1.0 : -1.0
        let lo=precedingEnd(p,i-64), hi=precedingEnd(p,i+64)
        var groups: [String:[Mention]] = [:]
        for m in p.mentions[lo..<hi] where m.a >= i-64 && t[m.a].raw.first?.isUppercase == true &&
            abs(t[m.a].sentence-t[i].sentence)<=4 && abs(t[m.a].paragraph-t[i].paragraph)<=4 {
            groups[m.id,default: []].append(m)
        }
        func category(_ j: Int) -> Int { w.indices.contains(j) ? wordClass(w[j]) : -1 }
        func side(_ m: Mention?, _ others: [Mention]) -> [Int] {
            guard let m else { return [Int](repeating: 0, count: 16) }
            let range = m.b <= i ? m.b..<i : i+1..<m.a
            let gap = w[range]
            return [
                1,gap.count,abs(t[m.a].sentence-t[i].sentence),abs(t[m.a].paragraph-t[i].paragraph),
                others.filter { range.contains($0.a) }.count,gap.filter { forms[$0] != nil }.count,
                gap.filter(people.contains).count,gap.filter(prep.contains).count,
                gap.filter { subordinate.contains($0) || conjunctions.contains($0) }.count,
                t[range].contains { $0.masked } ? 1 : 0,m.a == 0 || t[m.a].sentence != t[m.a-1].sentence ? 1 : 0,
                category(m.a-1),category(m.b),category(m.b+1),
                gap.contains(where: perception.contains) ? 1 : 0,gap.contains(where: ends.contains) ? 1 : 0
            ]
        }
        let signals = groups.mapValues { ms -> [Double] in
            let support=context.totals[ms[0].id]
            let primary = support?[form], rival = support?[other]
            let same = max(0,(primary?.features[0] ?? 0)-(primary?.cueWeights[i] ?? 0))
            let diff = rival?.features[0] ?? 0
            return [primary?.strong ?? 0,rival?.strong ?? 0,same,diff,(same+1)/(same+diff+2)]
        }
        var ranks: [(Double,String)] = []
        for (id,mentions) in groups {
            let personal = signals[id]!
            if personal[0] == 0 && (personal[2] < 0.15 || personal[1] > 0) { continue }
            let before = mentions.filter { $0.b <= i }, after = mentions.filter { $0.a > i }
            let rivalIds = groups.keys.filter { $0 != id }
            let others = rivalIds.flatMap { groups[$0]! }
            var x = [groups.count,others.count,before.count,after.count,subjects.contains(w[i]) ? 1 : 0,
                     reflexives.contains(w[i]) ? 1 : 0,["him","hers"].contains(w[i]) ? 1 : 0,
                     category(i-1),category(i+1),category(i+2)]
            x += side(before.last,others)
            x += side(after.first,others)
            var row = x.map(Double.init) + personal
            for k in [0,1,4] { row.append(rivalIds.map { signals[$0]![k] }.max() ?? 0) }
            row.append(agreement*(context.logits[id] ?? 0))
            row.append(rivalIds.map { agreement*(context.logits[$0] ?? 0) }.max() ?? 0)
            ranks.append((probability(row,model),id))
        }
        ranks.sort { $0 > $1 }
        guard let best = ranks.first, best.0 >= model.cutoff,
              best.0-(ranks.dropFirst().first?.0 ?? 0) >= model.margin else { return nil }
        return best
    }

    private static func chapterContext(_ p: Passage, _ quotes: [[String:Any]], _ model: ChapterModel) -> ChapterContext {
        let w=p.words, t=p.tokens
        var eligible = Set(quotes.compactMap { q in
            ["speech","thought"].contains(q["kind"] as? String ?? "") ? q["speaker_id"] as? String : nil
        })
        for m in p.mentions where m.b < w.count && t[m.a].raw.first?.isUppercase == true &&
            !t[m.b].masked && animateActions.contains(w[m.b]) { eligible.insert(m.id) }
        var context = ChapterContext()
        context.eligible = eligible
        for m in p.mentions where t[m.a].raw.first?.isUppercase == true {
            var title = m.b > m.a+1 ? w[m.a] : ""
            var j = m.a-1
            if j >= 0, w[j] == "." { j -= 1 }
            if !femaleTitles.contains(title), !maleTitles.contains(title), j >= 0, !t[j].masked,
               t[j].raw.first?.isUppercase == true { title = w[j] }
            if femaleTitles.contains(title) { context.totals[m.id,default: [:]]["female",default: Support()].strong += 1 }
            if maleTitles.contains(title) { context.totals[m.id,default: [:]]["male",default: Support()].strong += 1 }
        }
        for i in w.indices {
            guard let form = forms[w[i]], form != "they", !t[i].masked else { continue }
            let stop = precedingEnd(p,i)
            if stop > 0, let bound = boundSubject(p,i,p.mentions[stop-1]) {
                context.totals[bound.owner,default: [:]][form,default: Support()].strong += 1
            }
            let range = precedingEnd(p,i-20)..<precedingEnd(p,i+20)
            var nearby: [String:(weight:Double, name:Mention, same:Bool, distance:Int)] = [:]
            for m in p.mentions[range] {
                guard t[m.a].raw.first?.isUppercase == true, abs(t[m.a].sentence-t[i].sentence) <= 1 else { continue }
                let same = t[m.a].sentence == t[i].sentence, distance = max(i-m.b,m.a-i-1,0)
                let weight = (same ? 1.0 : 0.35) / (1.0+0.20*Double(distance))
                if weight > (nearby[m.id]?.weight ?? 0) { nearby[m.id] = (weight,m,same,distance) }
            }
            let denominator = max(1.0,nearby.values.reduce(0.0) { $0+$1.weight })
            for (id,v) in nearby {
                let before = v.name.b <= i
                let signals = [true,v.same,before,subjects.contains(w[i]),possessives.contains(w[i]),
                               reflexives.contains(w[i]),nearby.count == 1,v.distance <= 5,
                               v.same && before && subjects.contains(w[i])]
                let amount = v.weight/denominator
                context.totals[id,default: [:]][form,default: Support()].record(amount, signals, v.name.a, t[i].sentence)
                context.totals[id,default: [:]][form,default: Support()].cueWeights[i] = amount
            }
        }
        for (id,support) in context.totals {
            let male = support["male"] ?? Support(), female = support["female"] ?? Support()
            let z = model.weights.indices.reduce(0.0) { sum,k in
                sum + model.weights[k]*(log1p(male.features[k])-log1p(female.features[k]))
            }
            let form = z > 0 ? "male" : "female", score = 1/(1+exp(-abs(z)))
            context.logits[id] = z
            guard eligible.contains(id), let best = support[form], best.cues > 0, score >= model.cutoff else { continue }
            context.estimates[id] = ["voice_default":form,"gender_hint":form,"voice_basis":"chapter-context","voice_evidence":NSNull(),
                          "voice_provisional":true,"voice_confidence":(score*1e6).rounded()/1e6,
                          "voice_context":["cue_count":best.cues,"name_mentions":best.mentions.count]]
        }
        return context
    }
}
