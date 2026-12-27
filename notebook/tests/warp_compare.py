"""Compare two decoder-v3 workers on a trusted CUDA host using synthetic inputs."""
import argparse
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path
from contextlib import closing


def cpu_reference():
    cases = [(heads, bf, length, 124)
             for heads in (1, 2, 4) for bf in (0, 1)
             for length in (1, 4, 31, 32, 33, 127, 128, 129, 4096)]
    cases.extend([(2, 0, 128, 4), (2, 0, 128, 288)])
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "decoder_reference"
        source = Path(__file__).with_name("decoder_reference.rs")
        subprocess.run(["rustc", "--edition=2021", "-O", source, "-o", exe], check=True)
        inputs = "".join("%d %d %d %d\n" % case for case in cases)
        data = subprocess.check_output([exe], input=inputs.encode())
    size = 1381 * 4 + 128 * 4
    if len(data) != size * len(cases):
        raise RuntimeError("CPU reference and decoder-v3 packet sizes differ")
    reference = {}
    for index, case in enumerate(cases):
        record = data[index * size:(index + 1) * size]
        reference[case] = record[:-512], struct.unpack("<128I", record[-512:])
    return reference


def request(worker, packet, vocab):
    worker.stdin.write(packet)
    worker.stdin.flush()
    response = worker.stdout.read(40 + 128 * 4)
    if len(response) != 552:
        raise RuntimeError("Incomplete response from CUDA worker")
    hit, micros, *_ = struct.unpack("<5Q", response[:40])
    tokens = struct.unpack("<128I", response[40:])
    if any(token >= vocab for token in tokens):
        raise RuntimeError("Invalid token ID")
    return tokens, micros, hit


def benchmark(host, folder, reference):
    command = ["timeout", "100", "ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=5",
               "-oClearAllForwardings=yes", "--", host,
               f"timeout 90 ~/.local/lib/kalmar/{folder}/rank generate"]
    results = {}
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        with closing(worker.stdin):
            for case, (packet, _) in reference.items():
                vocab = case[-1]
                results[case] = request(worker, packet, vocab)[0]
                if case[:3] != (2, 0, 128):
                    continue
                samples = []
                for _ in range(15):
                    ids, micros, hit = request(worker, packet, vocab)
                    if not hit or ids != results[case]:
                        raise RuntimeError(f"Cache mismatch for {case}")
                    samples.append(micros)
                print(folder, vocab, "vocabulary entries, median", statistics.median(samples), "µs")
        if worker.wait():
            raise RuntimeError("CUDA worker failed")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("host", nargs="?")
    target.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--installed", action="store_true",
                        help="compare decoder-v3-before-warp with the active decoder-v3")
    args = parser.parse_args()
    if args.installed and args.cpu_only:
        parser.error("--installed requires a host")
    reference = cpu_reference()
    print(len(reference), "CPU sequences checked against cache replay", flush=True)
    if args.cpu_only:
        raise SystemExit(0)
    folders = ("decoder-v3-before-warp", "decoder-v3") if args.installed else ("decoder-v3", "warp-check")
    for folder in folders:
        try:
            results = benchmark(args.host, folder, reference)
        except (OSError, RuntimeError) as error:
            raise SystemExit(f"{args.host} {folder}: {error}") from error
        for case, actual in results.items():
            expected = reference[case][1]
            for index, (a, b) in enumerate(zip(actual, expected)):
                if a != b:
                    raise SystemExit(f"{folder} {case}, token {index}: CUDA {a}, CPU {b}")
        print(folder, len(results), "sequences match CPU")
