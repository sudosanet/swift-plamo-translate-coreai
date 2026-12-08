// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "swift-plamo-translate-coreai",
    platforms: [.macOS("27.0"), .iOS("27.0")],
    products: [
        .library(name: "PlamoTranslate", targets: ["PlamoTranslate"]),
        .executable(name: "plamo-translate", targets: ["plamo-translate"]),
    ],
    targets: [
        .target(name: "PlamoTranslate"),
        .executableTarget(name: "plamo-translate", dependencies: ["PlamoTranslate"]),
        .testTarget(name: "PlamoTranslateTests", dependencies: ["PlamoTranslate"], resources: [.copy("Fixtures")]),
    ]
)
