// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SpeakerAttribution",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "SpeakerAttribution", targets: ["SpeakerAttribution"])],
    targets: [
        .target(name: "SpeakerCore", publicHeadersPath: "include"),
        .target(name: "SpeakerAttribution", dependencies: ["SpeakerCore"],
                resources: [.copy("Resources/speaker.bin")])
    ],
    cxxLanguageStandard: .cxx17
)
