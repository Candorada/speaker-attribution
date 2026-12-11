// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ChapterSpeakerAttribution",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [
        .library(name: "SpeakerAttribution", targets: ["SpeakerAttribution"]),
        .library(name: "BookVoiceHints", targets: ["BookVoiceHints"]),
        .executable(name: "chapter-scan", targets: ["ChapterScan"]),
        .library(name: "PhoneV4", targets: ["PhoneV4"]),
        .executable(name: "chapter-scan-v4", targets: ["ChapterScanV4"])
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
        .target(
            name: "PhoneV4",
            dependencies: ["SpeakerAttribution", "BookVoiceHints"],
            path: "Packages/PhoneV4/Sources/PhoneV4"
        ),
        .executableTarget(
            name: "ChapterScanV4",
            dependencies: ["PhoneV4"],
            path: "examples/ChapterScanV4"
        ),
        .testTarget(
            name: "BookVoiceHintsTests",
            dependencies: ["BookVoiceHints"],
            path: "Packages/BookVoiceHints/Tests/BookVoiceHintsTests"
        )
    ],
    cxxLanguageStandard: .cxx17
)
