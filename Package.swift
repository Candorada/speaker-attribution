// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ChapterSpeakerAttribution",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [
        .library(name: "SpeakerAttribution", targets: ["SpeakerAttribution"]),
        .library(name: "BookVoiceHints", targets: ["BookVoiceHints"]),
        .executable(name: "chapter-scan", targets: ["ChapterScan"])
    ],
    targets: [
        .target(
            name: "SpeakerCore",
            path: "Packages/SpeakerAttribution/Sources/SpeakerCore",
            publicHeadersPath: "include"
        ),
        .target(
            name: "SpeakerAttribution",
            dependencies: ["SpeakerCore"],
            path: "Packages/SpeakerAttribution/Sources/SpeakerAttribution",
            resources: [
                .copy("Resources/speaker.bin"),
                .copy("Resources/vocab.txt"),
                .copy("Resources/policy.json"),
                .copy("Resources/SpeakerRanker.mlmodelc")
            ]
        ),
        .target(
            name: "BookVoiceHints",
            path: "Packages/BookVoiceHints/Sources/BookVoiceHints",
            resources: [.process("Resources")]
        ),
        .executableTarget(
            name: "ChapterScan",
            dependencies: ["SpeakerAttribution", "BookVoiceHints"],
            path: "examples/ChapterScan"
        ),
        .testTarget(
            name: "BookVoiceHintsTests",
            dependencies: ["BookVoiceHints"],
            path: "Packages/BookVoiceHints/Tests/BookVoiceHintsTests"
        )
    ],
    cxxLanguageStandard: .cxx17
)
