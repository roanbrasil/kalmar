"""Compare two decoder-v3 workers on a trusted CUDA host using synthetic inputs."""
import argparse
import statistics
import struct
import subprocess
from contextlib import closing


def request(worker, heads, bf16, length, vocab):
    # Match decoder::initial and the fixed decoder-v3 wire format.
    weights = [((i * 37 + i * i * 13 + 13) % 1009 - 504) * 0.0006 for i in range(1248)]
    ids = [i % vocab for i in range(max(length - 128, 0), length)]
    data = weights + [heads, bf16, vocab, length, 128] + ids + [0] * (128 - len(ids))
    worker.stdin.write(struct.pack("<1381f", *data))
    worker.stdin.flush()
    response = worker.stdout.read(40 + 128 * 4)
    if len(response) != 552:
        raise RuntimeError("Incomplete response from CUDA worker")
    hit, micros, *_ = struct.unpack("<5Q", response[:40])
    tokens = struct.unpack("<128I", response[40:])
    if any(token >= vocab for token in tokens):
        raise RuntimeError("Invalid token ID")
    return tokens, micros, hit


def benchmark(host, folder):
    command = ["timeout", "100", "ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=5",
               "-oClearAllForwardings=yes", "--", host,
               f"timeout 90 ~/.local/lib/kalmar/{folder}/rank generate"]
    results = {}
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        with closing(worker.stdin):
            for heads in (1, 2, 4):
                for bf16 in (0, 1):
                    for length in (1, 4, 31, 32, 33, 127, 128, 129, 4096):
                        case = heads, bf16, length, 124
                        results[case] = request(worker, *case)[0]
            for vocab in (4, 124, 288):
                case = 2, 0, 128, vocab
                results[case] = request(worker, *case)[0]
                samples = []
                for _ in range(15):
                    ids, micros, hit = request(worker, *case)
                    if not hit or ids != results[case]:
                        raise RuntimeError(f"Cache mismatch for {case}")
                    samples.append(micros)
                print(folder, vocab, "vocabulary entries, median", statistics.median(samples), "µs")
        if worker.wait():
            raise RuntimeError("CUDA worker failed")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    args = parser.parse_args()
    baseline = benchmark(args.host, "decoder-v3")
    candidate = benchmark(args.host, "warp-check")
    differences = [case for case in baseline if baseline[case] != candidate[case]]
    if differences:
        raise SystemExit(f"Different token sequences for {differences}")
    print(len(baseline), "matching sequences")
