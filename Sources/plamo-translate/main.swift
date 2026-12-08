import Foundation
import PlamoTranslate

let usage = """
usage: plamo-translate --models <dir> [--to en] [--from ja] [--context <text>] [--glossary 原語=訳語,…]
                       [--form plain|polite] [--stream] <text>

"""

var options = [String: String](), words = [String](), streaming = false
var rest = CommandLine.arguments.dropFirst()
while let arg = rest.popFirst() {
    if arg == "--stream" { streaming = true } else if arg.hasPrefix("--"), let value = rest.popFirst() { options[arg] = value } else { words.append(arg) }
}
guard let models = options["--models"] ?? ProcessInfo.processInfo.environment["PLAMO_MODELS"], !words.isEmpty else {
    FileHandle.standardError.write(Data(usage.utf8))
    exit(2)
}
func log(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

var request = PlamoTranslator.Options(source: options["--from"], context: options["--context"])
request.glossary = (options["--glossary"] ?? "").split(separator: ",").compactMap {
    let pair = $0.split(separator: "=", maxSplits: 1).map(String.init)
    return pair.count == 2 ? .init(pair[0], pair[1]) : nil
}
request.form = options["--form"].flatMap(PlamoTranslator.Form.init(rawValue:))
let text = words.joined(separator: " "), target = options["--to"] ?? "en"

let clock = ContinuousClock()
var start = clock.now
let translator = try await PlamoTranslator(modelDirectory: URL(filePath: models))
log("load: \(clock.now - start)")
start = clock.now
if streaming {
    var printed = ""
    for try await partial in translator.stream(text, to: target, options: request) {
        if partial.text.hasPrefix(printed) { print(partial.text.dropFirst(printed.count), terminator: "") } else { print("\n" + partial.text, terminator: "") }
        fflush(stdout)
        printed = partial.text
        if let reason = partial.finishReason { print(); fflush(stdout); log("finish: \(reason)") }
    }
} else {
    let result = try await translator.translate(text, to: target, options: request)
    print(result.text)
    log("finish: \(result.finishReason)")
}
log("translate: \(clock.now - start)")
