import Foundation

struct PackedSpeech: Encodable {
    let ids, segments, slots, marks: [Int32]
}

struct SpeechRow: Codable {
    let quote: String
    let context_before: String
    let context_after: String
    let candidates: [String]
}

struct WordPieces {
    let vocabulary: [Data:Int32]
    let specials = ["[CLS]", "[MASK]", "[PAD]", "[SEP]", "[UNK]"]

    init(_ data:String) {
        var index: [Data:Int32] = [:]
        for (i,s) in data.split(whereSeparator:\.isNewline).enumerated() where !s.isEmpty {
            index[Data(s.utf8)] = Int32(i)
        }
        vocabulary = index
    }

    private func split(_ word:[Unicode.Scalar]) -> [Int32] {
        if word.isEmpty { return [] }
        if word.count > 100 { return [100] }
        var result: [Int32] = [], from=0
        while from < word.count {
            var found=false, end=word.count
            while from < end {
                let key=(from == 0 ? "" : "##")+String(String.UnicodeScalarView(word[from..<end]))
                if let id=vocabulary[Data(key.utf8)] {
                    result.append(id)
                    from=end
                    found=true
                    break
                }
                end-=1
            }
            if !found { return [100] }
        }
        return result
    }

    func tokens(_ text:String) -> [Int32] {
        var result:[Int32]=[], word:[Unicode.Scalar]=[]
        let sc=text.unicodeScalars
        var i=sc.startIndex
        while i<sc.endIndex {
            let scalar=sc[i], n=scalar.value, cat=scalar.properties.generalCategory
            if scalar=="[", let special=specials.first(where:{sc[i...].starts(with:$0.unicodeScalars)}) {
                result+=split(word); word.removeAll(keepingCapacity:true)
                result.append(vocabulary[Data(special.utf8)]!)
                i=sc.index(i,offsetBy:special.utf8.count)
                continue
            }
            i=sc.index(after:i)
            let space=(9...13).contains(n) || cat == .spaceSeparator || scalar.properties.isWhitespace
            if n==0 || n==0xfffd || (!space && (cat == .control || cat == .format)) { continue }
            let cjk=(0x4e00...0x9fff).contains(n) || (0x3400...0x4dbf).contains(n) ||
                (0x20000...0x2a6df).contains(n) || (0x2a700...0x2b73f).contains(n) ||
                (0x2b740...0x2b81f).contains(n) || (0x2b820...0x2ceaf).contains(n) ||
                (0xf900...0xfaff).contains(n) || (0x2f800...0x2fa1f).contains(n)
            let punctuation=(33...47).contains(n) || (58...64).contains(n) ||
                (91...96).contains(n) || (123...126).contains(n) || CharacterSet.punctuationCharacters.contains(scalar)
            if space || cjk || punctuation {
                result+=split(word); word.removeAll(keepingCapacity:true)
                if !space { result+=split([scalar]) }
            } else { word.append(scalar) }
        }
        return result+split(word)
    }

    func pack(_ row:SpeechRow) -> PackedSpeech {
        var seq:[Int32]=[101],slots=[Int32](repeating:-1,count:13), pieces:[[Int32]]=[]
        slots[0]=0
        for (j,name) in row.candidates.enumerated() {
            var p=Array(tokens(name).prefix(6))
            if p.isEmpty { p=[100] }
            pieces.append(p); slots[j+1]=Int32(seq.count)
            seq+=p+[102]
        }
        let remaining=224-seq.count-3
        let q=tokens(String(row.quote.unicodeScalars.prefix(450))).prefix(min(40,remaining/3))
        let left=tokens(String(row.context_before.unicodeScalars.suffix(1200)))
        let right=tokens(String(row.context_after.unicodeScalars.prefix(800)))
        let side=remaining-q.count, nl=min(left.count,max(Int(Double(side)*0.6),side-right.count))
        let start=seq.count
        let ctx=Array(left.suffix(nl))+[102]+q+[102]+right.prefix(side-nl)+[102]
        seq+=ctx
        var seg=[Int32](repeating:0,count:224), marks=seg
        for k in ctx.indices {
            seg[start+k]=1
            for (j,p) in pieces.enumerated() where ctx[k...].starts(with:p) {
                marks[start+k] |= 1 << (j+1)
            }
        }
        seq += Array(repeating:0,count:224-seq.count)
        return PackedSpeech(ids:seq,segments:seg,slots:slots,marks:marks)
    }
}
