import Foundation
import PlamoTranslate

let usage = """
usage: plamo-translate --models <dir> [--from ja] [--to en] [--context <text>] <text>
"""

var options = [String: String](), words = [String]()
var rest = CommandLine.arguments.dropFirst()
while let arg = rest.popFirst() {
    if arg.hasPrefix("--"), let value = rest.popFirst() { options[arg] = value } else { words.append(arg) }
}
guard let models = options["--models"] ?? ProcessInfo.processInfo.environment["PLAMO_MODELS"], !words.isEmpty else {
    FileHandle.standardError.write(Data(usage.utf8))
    exit(2)
}

let clock = ContinuousClock()
var start = clock.now
let translator = try await PlamoTranslator(modelDirectory: URL(filePath: models))
FileHandle.standardError.write(Data("load: \(clock.now - start)\n".utf8))
start = clock.now
let out = try await translator.translate(words.joined(separator: " "), from: options["--from"] ?? "ja",
                                         to: options["--to"] ?? "en", context: options["--context"])
FileHandle.standardError.write(Data("translate: \(clock.now - start)\n".utf8))
print(out)
