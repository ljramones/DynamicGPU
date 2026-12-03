// Compile generated stage functions with the actual Metal driver.
import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else {
    FileHandle.standardError.write(Data("Native Metal device required\n".utf8))
    exit(1)
}
let arguments = Array(CommandLine.arguments.dropFirst())
for i in stride(from: 0, to: arguments.count, by: 2) {
    let shader = arguments[i]
    do {
        let source = try String(contentsOfFile: arguments[i + 1], encoding: .utf8)
        let library = try device.makeLibrary(source: source, options: nil)
        let stage: MTLFunctionType = shader.hasSuffix(".comp") ? .kernel : (shader.hasSuffix(".vert") ? .vertex : .fragment)
        guard let function = library.functionNames.compactMap({ library.makeFunction(name: $0) }).first(where: { $0.functionType == stage }) else {
            throw NSError(domain: "Expected shader stage is missing", code: 1)
        }
        if stage == .kernel {
            _ = try device.makeComputePipelineState(function: function)
        }
        print("Metal passed on \(device.name): \(shader)")
    } catch {
        FileHandle.standardError.write(Data("\(shader): \(error)\n".utf8))
        exit(1)
    }
}
