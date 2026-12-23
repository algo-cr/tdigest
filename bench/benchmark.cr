require "json"
require "../src/tdigest"

module BenchHarness
  record Result,
    name : String,
    iterations : Int32,
    min_ms : Float64,
    median_ms : Float64,
    p95_ms : Float64,
    ops_per_sec : Float64,
    throughput : Float64,
    unit : String

  def self.run(
    name : String,
    units_per_iter : Float64,
    unit : String,
    warmup : Int32 = 3,
    iterations : Int32 = 15,
    reps : Int32 = 1,
    &block : -> UInt64
  ) : Result
    sink = 0_u64
    warmup.times do
      reps.times { sink &+= yield }
    end

    samples = Array(Float64).new(iterations)
    iterations.times do
      t0 = Time.instant
      reps.times { sink &+= yield }
      elapsed_ms = (Time.instant - t0).total_milliseconds / reps.to_f64
      samples << elapsed_ms
    end

    raise "unreachable" if sink == 0xDEAD_BEEF_CAFE_BABE_u64 && samples.empty?

    sorted = samples.sort
    n = sorted.size
    min_ms = sorted.first
    median_ms = n.odd? ? sorted[n // 2] : (sorted[n // 2 - 1] + sorted[n // 2]) / 2.0
    p95_idx = Math.min(n - 1, ((0.95 * n).ceil.to_i - 1).clamp(0, n - 1))
    p95_ms = sorted[p95_idx]
    ops_per_sec = median_ms > 0.0 ? 1000.0 / median_ms : 0.0
    throughput = units_per_iter * ops_per_sec

    Result.new(name, iterations, min_ms, median_ms, p95_ms, ops_per_sec, throughput, unit)
  end

  private def self.round_ms(v : Float64) : Float64
    v < 0.1 ? v.round(6) : v.round(4)
  end

  def self.emit(shard : String, results : Array(Result), json_mode : Bool) : Nil
    if json_mode
      JSON.build(STDOUT) do |json|
        json.object do
          json.field "shard", shard
          json.field "benchmarks" do
            json.array do
              results.each do |r|
                json.object do
                  json.field "name", r.name
                  json.field "iterations", r.iterations
                  json.field "min_ms", round_ms(r.min_ms)
                  json.field "median_ms", round_ms(r.median_ms)
                  json.field "p95_ms", round_ms(r.p95_ms)
                  json.field "ops_per_sec", r.ops_per_sec.round(2)
                  json.field "throughput", r.throughput.round(3)
                  json.field "unit", r.unit
                end
              end
            end
          end
        end
      end
      STDOUT.puts
    else
      puts "=== #{shard} ==="
      printf "%-30s %5s %10s %10s %10s %12s %18s\n",
        "Benchmark", "Iters", "Min (ms)", "Med (ms)", "P95 (ms)", "Ops/s", "Throughput"
      puts "-" * 101
      results.each do |r|
        printf "%-30s %5d %10.4f %10.4f %10.4f %12.1f %12.2f %s\n",
          r.name, r.iterations, r.min_ms, r.median_ms, r.p95_ms, r.ops_per_sec, r.throughput, r.unit
      end
    end
  end
end

json_mode = ARGV.includes?("--json")
results = [] of BenchHarness::Result

rng = Random.new(42)
values = Array(Float64).new(100_000) { rng.rand * 1000.0 }

# 1. Streaming add throughput (100k samples, compression = 100)
results << BenchHarness.run("tdigest_add_100k", 100_000.0 / 1_000_000.0, "M items/s") do
  td = TDigest.new(100.0)
  values.each { |v| td.add(v) }
  td.compress!
  td.count.to_u64
end

# 2. Explicit compress! throughput on 4,900 buffered samples (compression = 1000 => max_buffer = 5000)
compress_template = TDigest.new(1000.0)
4_900.times { |i| compress_template.add(values[i]) }

results << BenchHarness.run("tdigest_compress_4900", 4_900.0 / 1_000_000.0, "M items/s", reps: 50) do
  td = compress_template.dup
  td.compress!
  td.centroid_count.to_u64
end

# 3. Distributed merge throughput (8 shards of 10k samples each)
parts = Array(TDigest).new(8) do |p|
  td = TDigest.new(100.0)
  10_000.times { |i| td.add(values[(p * 10_000 + i) % values.size]) }
  td.compress!
  td
end

results << BenchHarness.run("tdigest_merge_8", 8.0 / 1_000.0, "K merges/s", reps: 100) do
  acc = TDigest.new(100.0)
  parts.each { |part| acc.merge(part) }
  acc.count.to_u64
end

# 4. Quantile query throughput (p99)
td_full = TDigest.new(100.0)
values.each { |v| td_full.add(v) }
td_full.compress!

results << BenchHarness.run("tdigest_quantile_p99", 1.0 / 1_000_000.0, "M queries/s", reps: 20_000) do
  td_full.quantile(0.99).to_u64
end

# 5. CDF query throughput
results << BenchHarness.run("tdigest_cdf", 1.0 / 1_000_000.0, "M queries/s", reps: 20_000) do
  (td_full.cdf(750.0) * 1_000_000.0).to_u64
end

# 6. Binary serialize / deserialize throughput
encoded = td_full.serialize
results << BenchHarness.run("tdigest_serialize", 1.0 / 1_000.0, "K ops/s", reps: 2_000) do
  td_full.serialize.size.to_u64
end

results << BenchHarness.run("tdigest_deserialize", 1.0 / 1_000.0, "K ops/s", reps: 2_000) do
  TDigest.deserialize(encoded).count.to_u64
end

BenchHarness.emit("tdigest", results, json_mode)
