import CoreML
import CryptoKit
import Foundation

public enum PhoneV4Error: Error { case input, vocabulary, logits, thermalPressure }

struct Selection: Decodable {
    let protect,weight:Double
    var beat:Double?=nil
}

struct ChapterPass {
    let base:[String:Any], cast:[[String:Any]]
    var quotes:[[String:Any]]
    private let bytes:[UInt8]

    init(text:String, base:Data) throws {
        guard let obj=try JSONSerialization.jsonObject(with:base) as? [String:Any],
              let cast=obj["cast"] as? [[String:Any]],let quotes=obj["quotes"] as? [[String:Any]]
        else { throw PhoneV4Error.input }
        let content=Array(text.utf8)
        if let digest=obj["source_sha256"] as? String {
            let actual=SHA256.hash(data:content).map{String(format:"%02x",$0)}.joined()
            guard digest==actual else {throw PhoneV4Error.input}
        }
        self.base=obj; self.cast=cast; self.quotes=quotes; bytes=content
    }

    private func partial(_ a:Int,_ b:Int) -> String {
        var lo=a,hi=b
        while lo<hi && bytes[lo]&0xc0 == 0x80 {lo+=1}
        while hi>lo && hi<bytes.count && bytes[hi]&0xc0 == 0x80 {hi-=1}
        return String(decoding:bytes[lo..<hi],as:UTF8.self)
    }

    func row(_ i:Int, selection:Selection) throws -> SpeechRow? {
        let q=quotes[i]
        guard q["kind"] as? String == "speech", q["confidence_basis"] as? String != "explicit-tag",
              let confidence=q["confidence"] as? Double, confidence<selection.protect else {return nil}
        guard let spans=q["spans"] as? [[Int]], !spans.isEmpty,
              let candidates=q["candidates"] as? [[String:Any]] else {throw PhoneV4Error.input}
        var parts:[String]=[],last=0
        for s in spans {
            guard s.count==2,last<=s[0],s[0]<s[1],s[1]<=bytes.count,
                  let part=String(bytes:bytes[s[0]..<s[1]],encoding:.utf8) else {throw PhoneV4Error.input}
            parts.append(part);last=s[1]
        }
        let a=spans[0][0],b=last
        let l=partial(max(0,a-2400),a),r=partial(b,min(b+1800,bytes.count))
        let near=(String(l.unicodeScalars.suffix(550))+" "+String(r.unicodeScalars.prefix(270)))
            .folding(options:.caseInsensitive,locale:Locale(identifier:"en_US_POSIX"))
        let ranked=candidates.enumerated().filter{ $0.element["name"] is String }.sorted{
            let x=$0.element["probability"] as? Double ?? 0, y=$1.element["probability"] as? Double ?? 0
            return x==y ? $0.offset<$1.offset : x>y
        }.compactMap{$0.element["name"] as? String}
        let extra=cast.compactMap{$0["name"] as? String}.filter{ name in
            let folded=name.folding(options:.caseInsensitive,locale:Locale(identifier:"en_US_POSIX"))
            return near.range(of:"\\b"+NSRegularExpression.escapedPattern(for:folded)+"\\b",options:.regularExpression) != nil
        }
        var seen=Set<String>(),names:[String]=[]
        for n in Array(ranked.prefix(5))+extra+ranked.dropFirst(5) {
            let name=n.trimmingCharacters(in:.whitespacesAndNewlines)
            if !name.isEmpty && seen.insert(name).inserted { names.append(name) }
            if names.count==12 {break}
        }
        return SpeechRow(quote:parts.joined(separator:" "),context_before:l,context_after:r,candidates:names)
    }

    mutating func combine(_ i:Int,_ names:[String],_ logits:[Double],weight:Double) throws {
        let options:[String?]=[nil]+names.map(Optional.some)
        guard logits.count==13,logits.allSatisfy(\.isFinite),let peak=logits.max(),
              let old=quotes[i]["candidates"] as? [[String:Any]] else {throw PhoneV4Error.logits}
        let expZ=logits.map{exp($0-peak)},sum=expZ.reduce(0,+)
        var order=options,probs:[String?:Double]=[:]
        for (j,name) in options.enumerated(){probs[name]=weight*expZ[j]/sum}
        for c in old {
            let name=c["name"] as? String
            if !order.contains(name) {order.append(name)}
            probs[name,default:0]+=(1-weight)*(c["probability"] as? Double ?? 0)
        }
        let ids=cast.reduce(into:[String:String]()){ d,p in
            if let name=p["name"] as? String,let id=p["id"] as? String {d[name]=id}
        }
        var best=0
        for j in order.indices where probs[order[j],default:0] > probs[order[best],default:0] {best=j}
        let winner=order[best],uid=winner.flatMap{ids[$0]}
        var q=quotes[i]
        q["speaker_label"]=winner as Any? ?? NSNull();q["speaker_id"]=uid as Any? ?? NSNull()
        q["status"]=winner == nil ? "unknown" : "assigned"
        q["confidence"]=probs[winner];q["unknown_probability"]=probs[nil,default:0]
        q["confidence_basis"]="phone-v4-mixture"
        q["candidates"]=order.map{ n -> [String:Any] in
            ["name":n as Any? ?? NSNull(),"id":n.flatMap{ids[$0]} as Any? ?? NSNull(),"probability":probs[n,default:0]]
        }
        quotes[i]=q
    }


    mutating func applyBeat(_ i:Int, strength:Double) throws {
        guard strength>0, quotes[i]["confidence_basis"] as? String=="phone-v4-mixture",
              let spans=quotes[i]["spans"] as? [[Int]], let a=spans.first?.first,
              var candidates=quotes[i]["candidates"] as? [[String:Any]] else {return}
        let left=partial(max(0,a-1200),a)
        let trim=CharacterSet(charactersIn:" \"'“‘\t\r\n")
        let tail=left.unicodeScalars.reversed().drop(while:trim.contains)
        let last=String(String.UnicodeScalarView(tail.reversed())).components(separatedBy:"\n").last?
            .trimmingCharacters(in:.whitespacesAndNewlines) ?? ""
        guard !last.isEmpty && last.unicodeScalars.count<=320 else {return}
        let start = #"(?:^|[.!?…]["”']?\s+|\n\s*)"#
        let action = #"(?:\s*,[^,.!?\n]{1,28},)?(?:\s+(?:then|finally|slightly|slowly|quietly|briefly|suddenly|softly|calmly|eventually|just|merely))?\s+(?:said|asked|added|continued|answered|replied|explained|declared|spoke|whispered|muttered|shouted|sighed|paused|hesitated|shook|blinked|nodded|scoffed|shrugged|frowned|grinned|smiled|laughed|coughed|cleared|raised|pursed|gritted|grimaced|stared|flinched|snorted)\b"#
        var hits:[Int]=[]
        for (j,c) in candidates.enumerated() {
            guard let name=c["name"] as? String else {continue}
            let re=try NSRegularExpression(pattern:start+NSRegularExpression.escapedPattern(for:name)+action,
                                           options:.caseInsensitive)
            let possessive = #"\b"#+NSRegularExpression.escapedPattern(for:name)+#"['’]s(?:\s+[\w-]+){0,3}\s+voice\s*[:.]?$"#
            if let lastMatch=re.matches(in:last,range:NSRange(last.startIndex...,in:last)).last,
               let range=Range(lastMatch.range,in:last),last[range.upperBound...].unicodeScalars.count<145 {
                hits.append(j)
            } else if last.range(of:possessive,options:[.regularExpression,.caseInsensitive]) != nil {hits.append(j)}
        }
        if hits.isEmpty && i>0, let previous=quotes[i-1]["speaker_label"] as? String,
           let priorSpans=quotes[i-1]["spans"] as? [[Int]],let end=priorSpans.last?.last,end>=0,end<=a,
           let j=candidates.firstIndex(where:{$0["name"] as? String == previous}) {
            let gap = partial(end,a).trimmingCharacters(in:CharacterSet(charactersIn:" \"'“”‘’\t\r\n"))
            let continuation = #"^(?:He|She|They) (?:(?:paused|hesitated|stopped)[, ]+(?:then |and )?(?:said|added|continued)|went on|continued|added)(?:[^.!?\n]{0,80})[.:,]?$"#
            if gap.unicodeScalars.count<240 && gap.range(of:continuation,options:[.regularExpression,.caseInsensitive]) != nil {
                hits.append(j)
            }
        }
        guard hits.count==1 else {return}
        let values=candidates.enumerated().map{ j,c in
            (c["probability"] as? Double ?? 0) * (j==hits[0] ? exp(strength) : 1)
        }
        let total=values.reduce(0,+)
        var top=0,unknown=0.0
        for j in values.indices {
            candidates[j]["probability"]=values[j]/total
            if values[j]>values[top]{top=j}
            if candidates[j]["id"] is NSNull {unknown=values[j]/total}
        }
        let winner=candidates[top]
        quotes[i]["candidates"]=candidates
        quotes[i]["speaker_label"]=winner["name"];quotes[i]["speaker_id"]=winner["id"]
        quotes[i]["status"]=winner["id"] is String ? "assigned" : "unknown"
        quotes[i]["confidence"]=values[top]/total;quotes[i]["unknown_probability"]=unknown
        quotes[i]["confidence_basis"]="phone-v4-narrative-beat"
    }

    func data() throws -> Data {
        var result=base;result["quotes"]=quotes
        return try JSONSerialization.data(withJSONObject:result)
    }
}

/// Rerank a Phone v3 attribution result. Create one instance and reuse it across chapters.
public actor PhoneV4Reader {
    private let configuration:Selection, tokenizer:WordPieces, url:URL
    private var model:MLModel?
    public init(compiledModel:URL, vocabulary:URL, selection:URL) throws {
        url=compiledModel
        configuration=try JSONDecoder().decode(Selection.self,from:Data(contentsOf:selection))
        tokenizer=WordPieces(try String(contentsOf:vocabulary,encoding:.utf8))
        guard tokenizer.vocabulary[Data("[CLS]".utf8)]==101,tokenizer.vocabulary[Data("[SEP]".utf8)]==102 else {throw PhoneV4Error.vocabulary}
    }
    private func load() throws -> MLModel {
        if let model {return model}
        let cfg=MLModelConfiguration();cfg.computeUnits = .all
        let m=try MLModel(contentsOf:url,configuration:cfg);model=m;return m
    }
    private static func array(_ values:[Int32],_ shape:[NSNumber]) throws -> MLMultiArray {
        let a=try MLMultiArray(shape:shape,dataType:.int32)
        values.withUnsafeBufferPointer{buf in a.dataPointer.assumingMemoryBound(to:Int32.self).update(from:buf.baseAddress!,count:buf.count)}
        return a
    }
    private func score(_ p:PackedSpeech) throws -> [Double] {
        let mask=(0..<13).flatMap{j in p.marks.map{Int32(($0 >> j)&1)}}
        let inputs=try MLDictionaryFeatureProvider(dictionary:[
            "input_ids":Self.array(p.ids,[1,224]),"token_type_ids":Self.array(p.segments,[1,224]),
            "slot_positions":Self.array(p.slots,[1,13]),"mention_mask":Self.array(mask,[1,13,224])])
        guard let v=try load().prediction(from:inputs).featureValue(for:"logits")?.multiArrayValue,v.count==13
        else {throw PhoneV4Error.logits}
        return (0..<13).map{v[$0].doubleValue}
    }
    public func attribute(text:String, phoneV3JSON:Data) async throws -> Data {
        var pass=try ChapterPass(text:text,base:phoneV3JSON)
        var burst=ProcessInfo.processInfo.systemUptime
        for i in pass.quotes.indices {
            try Task.checkCancellation()
            guard let row=try pass.row(i,selection:configuration) else {continue}
            if [.critical,.serious].contains(ProcessInfo.processInfo.thermalState) { throw PhoneV4Error.thermalPressure }
            let logits=try score(tokenizer.pack(row))
            try pass.combine(i,row.candidates,logits,weight:configuration.weight)
            try pass.applyBeat(i,strength:configuration.beat ?? 0)
            if ProcessInfo.processInfo.systemUptime-burst>=0.25 {
                try await Task.sleep(nanoseconds:250_000_000);burst=ProcessInfo.processInfo.systemUptime
            }
        }
        return try pass.data()
    }
}
