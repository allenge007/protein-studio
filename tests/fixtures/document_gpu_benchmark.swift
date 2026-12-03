// Offline Metal fixture. Each work item computes a checksum over an independent document.
import Foundation
import Metal

enum BenchmarkError: Error { case deviceUnavailable, allocation, verification }

func runBenchmark() throws -> [String: Any] {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue()
        else { throw BenchmarkError.deviceUnavailable }
    let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void checksum(device const uint *words [[buffer(0)]], device uint *hashes [[buffer(1)]],
                             constant uint &offset [[buffer(2)]], uint id [[thread_position_in_grid]]) {
            uint index = offset + id;
            uint hash = 2166136261u;
            for (uint j = 0; j < 256; ++j) hash = (hash ^ words[index * 256 + j]) * 16777619u;
            hashes[index] = hash;
        }
        """
    let library = try device.makeLibrary(source: source, options: nil)
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "checksum")!)
    let blocks = 32, documentsPerBlock = 256
    let count = blocks * documentsPerBlock
    let words = (0..<(count * 256)).map { UInt32(truncatingIfNeeded: $0) &* 2654435761 }
    guard let input = device.makeBuffer(bytes: words, length: words.count * 4, options: .storageModeShared),
          let output = device.makeBuffer(length: count * 4, options: .storageModeShared)
        else { throw BenchmarkError.allocation }
    let expected = (0..<count).map { index in
        words[(index * 256)..<((index + 1) * 256)].reduce(UInt32(2166136261)) { ($0 ^ $1) &* 16777619 }
    }
    var trials = [[String: Any]]()
    for size in [1, 4, 8, 8, 4, 1] {
        memset(output.contents(), 0, count * 4)
        var commands = 0
        var samples = [Double]()
        let start = ProcessInfo.processInfo.systemUptime
        for block in stride(from: 0, to: blocks, by: size) {
            let issued = ProcessInfo.processInfo.systemUptime
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
                else { throw BenchmarkError.allocation }
            var offset = UInt32(block * documentsPerBlock)
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBuffer(output, offset: 0, index: 1)
            encoder.setBytes(&offset, length: 4, index: 2)
            encoder.dispatchThreads(MTLSize(width: size * documentsPerBlock, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            samples.append(ProcessInfo.processInfo.systemUptime - issued)
            commands += 1
        }
        let seconds = ProcessInfo.processInfo.systemUptime - start
        let results = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: UInt32.self), count: count)
        guard results.elementsEqual(expected) else { throw BenchmarkError.verification }
        trials.append(["blocks_per_submission": size, "commands": commands, "seconds": seconds,
                       "documents": count, "verified_documents": count,
                       "submission_p90_s": samples.sorted()[Int(ceil(Double(samples.count) * 0.9)) - 1]])
    }
    return ["device": device.name, "workload": "fixed document checksums", "trials": trials]
}

let report = try runBenchmark()
let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
print(String(decoding: data, as: UTF8.self))
