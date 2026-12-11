#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace speaker {
inline std::string hex(const unsigned char *data, size_t count) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(count*2);
    for (size_t i=0; i<count; ++i) {
        result += digits[data[i]>>4]; result += digits[data[i]&15];
    }
    return result;
}
inline uint32_t rotr(uint32_t x,unsigned n) { return (x>>n)|(x<<(32-n)); }
inline std::string sha256(std::string_view input) {
    constexpr uint32_t k[]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t h[]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,
                  0x9b05688c,0x1f83d9ab,0x5be0cd19};
    size_t bytes=((input.size()+72)/64)*64;
    uint64_t bits=static_cast<uint64_t>(input.size())*8;
    for(size_t offset=0;offset<bytes;offset+=64){
        uint32_t w[64]{};
        for(unsigned j=0;j<64;j++){
            size_t pos=offset+j;
            unsigned x= pos<input.size()?static_cast<unsigned char>(input[pos]):pos==input.size()?128:
                pos>=bytes-8?static_cast<unsigned>((bits>>(8*(bytes-1-pos)))&255):0;
            w[j/4]|=uint32_t(x)<<(24-8*(j%4));
        }
        for(int j=16;j<64;j++){
            uint32_t a=w[j-15],b=w[j-2];
            w[j]=w[j-16]+(rotr(a,7)^rotr(a,18)^(a>>3))+w[j-7]+(rotr(b,17)^rotr(b,19)^(b>>10));
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],z=h[7];
        for(int j=0;j<64;j++){
            uint32_t t=z+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^(~e&g))+k[j]+w[j];
            uint32_t s=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(a&c)^(b&c));
            z=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+s;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;
    }
    unsigned char digest[32];
    for(unsigned i=0;i<32;++i) digest[i]=static_cast<unsigned char>(h[i/4]>>(24-8*(i%4)));
    return hex(digest,32);
}
}
