// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "PlamoCoreAI",
    platforms: [.macOS(.v27)],
    products: [.library(name: "PlamoCoreAI", targets: ["PlamoCoreAI"])],
    targets: [
        .target(name: "PlamoCoreAI"),
        .testTarget(name: "PlamoCoreAITests", dependencies: ["PlamoCoreAI"]),
    ]
)
