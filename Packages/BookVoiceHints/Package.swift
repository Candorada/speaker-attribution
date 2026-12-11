// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "BookVoiceHints",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "BookVoiceHints", targets: ["BookVoiceHints"])],
    targets: [
        .target(name: "BookVoiceHints", resources: [.process("Resources")]),
        .executableTarget(name: "NameHintsCheck", dependencies: ["BookVoiceHints"]),
        .testTarget(name: "BookVoiceHintsTests", dependencies: ["BookVoiceHints"]),
    ]
)
