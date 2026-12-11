// swift-tools-version: 5.9
import PackageDescription
let package = Package(
    name: "PhoneSpeakerV3", platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "SpeakerAttribution", targets: ["SpeakerAttribution"]),
               .executable(name: "phone-v3-check", targets: ["PhoneCheck"])],
    targets: [.target(name: "SpeakerCore", publicHeadersPath: "include"),
              .target(name: "SpeakerAttribution", dependencies: ["SpeakerCore"],
                      resources: [.copy("Resources/speaker.bin"), .copy("Resources/vocab.txt"),
                                  .copy("Resources/policy.json"), .copy("Resources/SpeakerRanker.mlmodelc")]),
              .executableTarget(name: "PhoneCheck", dependencies: ["SpeakerAttribution"])],
    cxxLanguageStandard: .cxx17
)
