# tdigest

Zero-dependency, pure-Crystal merging centroid T-Digest (Dunning & Ertl) for bounded-memory, distributed quantile and CDF estimation with compact `"TDG1"` binary serialization.

## Features

- Accurate tail quantiles (`p50`, `p90`, `p95`, `p99`, `p99.9`) across uniform, normal, exponential, and skewed log-normal distributions.
- Exact linear interpolation on small datasets where centroids remain unmerged.
- Monotonic cumulative distribution function (`#cdf`) bounded in `[0.0, 1.0]`.
- Associative distributed merging (`#merge`) across shards.
- Compact little-endian `"TDG1"` wire format (`#serialize` / `.deserialize`) with strict payload validation (`TDigest::Error`).
- Lifecycle utilities (`#clear`, `#dup`, `#==`) and zero third-party dependencies.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  tdigest:
    github: algo-cr/tdigest
    version: ~> 1.0.0
```

Requires Crystal `>= 1.22.0`.

## Usage

```crystal
require "tdigest"

td = TDigest.new(compression: 100.0)
100_000.times { |i| td.add(i.to_f64) }

td.quantile(0.50)                       # => ~50_000.0
td.quantile(0.99)                       # => ~99_000.0
td.quantiles([0.5, 0.9, 0.95, 0.99])    # => Array(Float64)
td.cdf(50_000.0)                        # => ~0.5

# Serialize & merge across shards ("TDG1" wire format)
bytes = td.serialize
other = TDigest.deserialize(bytes)
td.merge(other)
```

## Wire Format (`TDG1`)

All fields are little-endian:

```text
[MAGIC:u32 = 0x54444731 ("TDG1")]
[compression:f64]
[min:f64]
[max:f64]
[total_weight:f64]
[centroid_count:u32]
([mean:f64][weight:f64]) * centroid_count
```

## Development

```bash
crystal tool format --check src spec bench
crystal spec
crystal spec -Dexecution_context
crystal build --release -Dexecution_context bench/benchmark.cr -o /tmp/tdigest-bench
/tmp/tdigest-bench
/tmp/tdigest-bench --json
```

## License

MIT — see [LICENSE](LICENSE).
