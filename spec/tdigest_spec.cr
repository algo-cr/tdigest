require "./spec_helper"

private def exact_quantile(sorted : Array(Float64), q : Float64) : Float64
  return sorted.first if q <= 0.0
  return sorted.last if q >= 1.0
  pos = q * (sorted.size - 1)
  lo = pos.floor.to_i32
  hi = pos.ceil.to_i32
  return sorted[lo] if lo == hi
  sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
end

describe TDigest do
  describe "edge cases" do
    it "handles empty, single-value, NaN, Inf, and invalid weight edge cases" do
      td = TDigest.new
      td.empty?.should be_true
      td.count.should eq(0.0)
      td.centroid_count.should eq(0)
      td.min.should eq(Float64::INFINITY)
      td.max.should eq(-Float64::INFINITY)
      td.quantile(0.5).nan?.should be_true
      td.quantiles([0.0, 0.5, 1.0]).all?(&.nan?).should be_true
      td.cdf(0.5).nan?.should be_true

      # Non-finite values and non-positive/non-finite weights are ignored
      td.add(Float64::NAN)
      td.add(Float64::INFINITY)
      td.add(-Float64::INFINITY)
      td.add(10.0, 0.0)
      td.add(10.0, -5.0)
      td.add(10.0, Float64::NAN)
      td.add(10.0, Float64::INFINITY)
      td.add(10.0, -Float64::INFINITY)
      td.empty?.should be_true
      td.count.should eq(0.0)

      td.add(42.0)
      td.empty?.should be_false
      td.count.should eq(1.0)
      td.centroid_count.should eq(1)
      td.min.should eq(42.0)
      td.max.should eq(42.0)
      [-1.0, 0.0, 0.01, 0.5, 0.99, 1.0, 2.0].each do |q|
        td.quantile(q).should eq(42.0)
      end
      td.quantile(Float64::NAN).nan?.should be_true
      td.quantile(-Float64::INFINITY).should eq(42.0)
      td.quantile(Float64::INFINITY).should eq(42.0)
      td.cdf(-Float64::INFINITY).should eq(0.0)
      td.cdf(41.0).should eq(0.0)
      td.cdf(42.0).should eq(1.0)
      td.cdf(Float64::INFINITY).should eq(1.0)
      td.cdf(Float64::NAN).nan?.should be_true
    end

    it "handles weighted samples and identical repeated values" do
      td = TDigest.new(100.0)
      td.add(10.0, 3.0)
      td.add(20.0, 7.0)
      td.count.should eq(10.0)
      td.min.should eq(10.0)
      td.max.should eq(20.0)
      td.quantile(0.0).should eq(10.0)
      td.quantile(1.0).should eq(20.0)

      same = TDigest.new(100.0)
      1_000.times { same.add(7.5) }
      same.count.should eq(1_000.0)
      same.min.should eq(7.5)
      same.max.should eq(7.5)
      [0.0, 0.25, 0.5, 0.99, 1.0].each { |q| same.quantile(q).should eq(7.5) }
      same.cdf(7.49).should eq(0.0)
      same.cdf(7.5).should eq(1.0)
    end

    it "rejects invalid compression parameters" do
      expect_raises(ArgumentError) { TDigest.new(0.0) }
      expect_raises(ArgumentError) { TDigest.new(-10.0) }
      expect_raises(ArgumentError) { TDigest.new(Float64::NAN) }
      expect_raises(ArgumentError) { TDigest.new(Float64::INFINITY) }
      expect_raises(ArgumentError) { TDigest.new(-Float64::INFINITY) }
    end

    it "computes exact linear interpolation on small datasets" do
      td = TDigest.new(100.0)
      [10.0, 20.0, 30.0, 40.0, 50.0].each { |v| td.add(v) }
      td.quantile(0.0).should eq(10.0)
      td.quantile(0.25).should eq(20.0)
      td.quantile(0.5).should eq(30.0)
      td.quantile(0.75).should eq(40.0)
      td.quantile(1.0).should eq(50.0)
      td.quantiles([0.0, 0.5, 1.0]).should eq([10.0, 30.0, 50.0])
    end
  end

  describe "distribution accuracy (p50..p99.9)" do
    it "accurately estimates quantiles on a uniform distribution" do
      rng = Random.new(101)
      n = 100_000
      td = TDigest.new(200.0)
      values = Array(Float64).new(n) do
        v = rng.rand * 1000.0
        td.add(v)
        v
      end
      values.sort!

      {0.50 => 5.0, 0.90 => 4.0, 0.95 => 3.0, 0.99 => 2.0, 0.999 => 1.5}.each do |q, tol|
        td.quantile(q).should be_close(exact_quantile(values, q), tol)
      end

      td.cdf(500.0).should be_close(0.5, 0.01)
      td.cdf(990.0).should be_close(0.99, 0.005)
      td.centroid_count.should be < 500
    end

    it "accurately estimates quantiles on a normal distribution (Box-Muller)" do
      rng = Random.new(202)
      n = 100_000
      td = TDigest.new(200.0)
      values = Array(Float64).new(n)
      (n // 2).times do
        u1 = Math.max(1e-12, rng.rand)
        u2 = rng.rand
        r = Math.sqrt(-2.0 * Math.log(u1))
        z0 = r * Math.cos(2.0 * Math::PI * u2)
        z1 = r * Math.sin(2.0 * Math::PI * u2)
        td.add(z0)
        td.add(z1)
        values << z0
        values << z1
      end
      values.sort!

      {0.50 => 0.03, 0.90 => 0.03, 0.95 => 0.03, 0.99 => 0.04, 0.999 => 0.08}.each do |q, tol|
        td.quantile(q).should be_close(exact_quantile(values, q), tol)
      end
    end

    it "accurately estimates quantiles on an exponential distribution" do
      rng = Random.new(303)
      n = 100_000
      td = TDigest.new(200.0)
      values = Array(Float64).new(n) do
        u = Math.max(1e-12, 1.0 - rng.rand)
        v = -Math.log(u)
        td.add(v)
        v
      end
      values.sort!

      {0.50 => 0.02, 0.90 => 0.04, 0.95 => 0.05, 0.99 => 0.08, 0.999 => 0.25}.each do |q, tol|
        td.quantile(q).should be_close(exact_quantile(values, q), tol)
      end
    end

    it "accurately estimates quantiles on a heavily skewed log-normal distribution" do
      rng = Random.new(404)
      n = 100_000
      td = TDigest.new(200.0)
      values = Array(Float64).new(n)
      (n // 2).times do
        u1 = Math.max(1e-12, rng.rand)
        u2 = rng.rand
        r = Math.sqrt(-2.0 * Math.log(u1))
        v0 = Math.exp(r * Math.cos(2.0 * Math::PI * u2))
        v1 = Math.exp(r * Math.sin(2.0 * Math::PI * u2))
        td.add(v0)
        td.add(v1)
        values << v0
        values << v1
      end
      values.sort!

      [0.50, 0.90, 0.95, 0.99, 0.999].each do |q|
        exact = exact_quantile(values, q)
        est = td.quantile(q)
        rel_err = (est - exact).abs / exact
        rel_err.should be < 0.04
      end
    end
  end

  describe "CDF monotonicity and bounds" do
    it "is monotonically non-decreasing and bounded in [0.0, 1.0]" do
      rng = Random.new(707)
      td = TDigest.new(150.0)
      50_000.times { td.add(rng.rand * 1000.0 - 500.0) }

      td.cdf(-Float64::INFINITY).should eq(0.0)
      td.cdf(td.min - 1.0).should eq(0.0)
      td.cdf(td.max).should eq(1.0)
      td.cdf(td.max + 1.0).should eq(1.0)
      td.cdf(Float64::INFINITY).should eq(1.0)

      prev = 0.0
      steps = 2_000
      lo = td.min - 10.0
      hi = td.max + 10.0
      (0..steps).each do |i|
        x = lo + (hi - lo) * (i.to_f64 / steps)
        p = td.cdf(x)
        p.should be >= 0.0
        p.should be <= 1.0
        p.should be >= prev - 1e-15
        prev = p
      end

      # CDF and quantile are approximate inverses
      [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99].each do |q|
        td.cdf(td.quantile(q)).should be_close(q, 0.015)
      end
    end
  end

  describe "distributed merging" do
    it "supports associative multi-shard merge with accurate tail quantiles" do
      rng = Random.new(505)
      shards = Array(TDigest).new(4) { TDigest.new(150.0) }
      all_values = Array(Float64).new(40_000)

      40_000.times do |i|
        v = rng.rand * 10_000.0
        shards[i % 4].add(v)
        all_values << v
      end
      all_values.sort!

      # Merge left-to-right: ((s0 + s1) + s2) + s3
      left = TDigest.new(150.0)
      shards.each { |s| left.merge(s) }

      # Merge tree-style: (s0 + s1) + (s2 + s3)
      m01 = TDigest.new(150.0).merge(shards[0]).merge(shards[1])
      m23 = TDigest.new(150.0).merge(shards[2]).merge(shards[3])
      tree = TDigest.new(150.0).merge(m01).merge(m23)

      # Merge with empty digest is a no-op
      tree.merge(TDigest.new(150.0))

      left.count.should eq(40_000.0)
      tree.count.should eq(40_000.0)
      left.min.should eq(all_values.first)
      left.max.should eq(all_values.last)
      tree.min.should eq(all_values.first)
      tree.max.should eq(all_values.last)

      [0.50, 0.90, 0.95, 0.99, 0.999].each do |q|
        exact = exact_quantile(all_values, q)
        left.quantile(q).should be_close(exact, 60.0)
        tree.quantile(q).should be_close(exact, 60.0)
        left.quantile(q).should be_close(tree.quantile(q), 60.0)
      end
    end

    it "supports self-merge cleanly" do
      td = TDigest.new(100.0)
      1_000.times { |i| td.add(i.to_f64) }
      p50_before = td.quantile(0.5)
      td.merge(td)
      td.count.should eq(2_000.0)
      td.quantile(0.5).should be_close(p50_before, 5.0)
    end
  end

  describe "lifecycle (#clear, #dup, #==)" do
    it "clears state while preserving compression" do
      td = TDigest.new(125.0)
      2_000.times { |i| td.add(i.to_f64) }
      td.empty?.should be_false

      td.clear.should be(td)
      td.empty?.should be_true
      td.count.should eq(0.0)
      td.centroid_count.should eq(0)
      td.min.should eq(Float64::INFINITY)
      td.max.should eq(-Float64::INFINITY)
      td.compression.should eq(125.0)

      td.add(5.0)
      td.count.should eq(1.0)
      td.quantile(0.5).should eq(5.0)
    end

    it "duplicates independently and compares equality accurately" do
      rng = Random.new(808)
      td = TDigest.new(100.0)
      1_200.times { td.add(rng.rand * 100.0) }
      # Leave a few entries buffered
      5.times { td.add(rng.rand * 100.0) }

      copy = td.dup
      (copy == td).should be_true
      (td == td).should be_true
      (TDigest.new(100.0) == TDigest.new(100.0)).should be_true
      (TDigest.new(100.0) == TDigest.new(200.0)).should be_false

      # Mutating copy does not affect original
      copy.add(999.0)
      (copy == td).should be_false
      td.max.should be < 100.0
      copy.max.should eq(999.0)
    end
  end

  describe "binary serialization (TDG1)" do
    it "round-trips empty and populated digests through TDG1 binary format" do
      empty_td = TDigest.new(75.0)
      empty_bytes = empty_td.serialize
      empty_bytes.size.should eq(TDigest::HEADER_SIZE)
      IO::ByteFormat::LittleEndian.decode(UInt32, empty_bytes[0, 4]).should eq(TDigest::MAGIC)

      empty_rt = TDigest.deserialize(empty_bytes)
      empty_rt.empty?.should be_true
      empty_rt.compression.should eq(75.0)
      (empty_rt == empty_td).should be_true

      rng = Random.new(606)
      td = TDigest.new(120.0)
      20_000.times { td.add(rng.rand * 500.0) }

      bytes = td.serialize
      bytes.size.should eq(TDigest::HEADER_SIZE + td.centroid_count * 16)
      rt = TDigest.deserialize(bytes)
      rt.compression.should eq(td.compression)
      rt.count.should eq(td.count)
      rt.min.should eq(td.min)
      rt.max.should eq(td.max)
      (rt == td).should be_true

      [0.0, 0.25, 0.5, 0.9, 0.99, 1.0].each do |q|
        rt.quantile(q).should eq(td.quantile(q))
      end
      [0.0, 125.0, 250.0, 375.0, 500.0].each do |x|
        rt.cdf(x).should eq(td.cdf(x))
      end
    end

    it "rejects malformed and truncated binary payloads" do
      # Truncated header
      expect_raises(TDigest::Error, /Truncated/) { TDigest.deserialize(Bytes.new(10)) }

      # Bad magic
      bad_magic = Bytes.new(40, 0_u8)
      expect_raises(TDigest::Error, /Invalid TDigest magic/) { TDigest.deserialize(bad_magic) }

      # Truncated centroid list (header claims 5 centroids, 0 bytes follow)
      io = IO::Memory.new
      io.write_bytes(TDigest::MAGIC, IO::ByteFormat::LittleEndian)
      io.write_bytes(100.0_f64, IO::ByteFormat::LittleEndian)
      io.write_bytes(0.0_f64, IO::ByteFormat::LittleEndian)
      io.write_bytes(10.0_f64, IO::ByteFormat::LittleEndian)
      io.write_bytes(5.0_f64, IO::ByteFormat::LittleEndian)
      io.write_bytes(5_u32, IO::ByteFormat::LittleEndian)
      expect_raises(TDigest::Error, /payload size/) { TDigest.deserialize(io.to_slice) }

      # Trailing garbage
      td = TDigest.new
      td.add(1.0)
      valid = td.serialize
      with_trailing = Bytes.new(valid.size + 4)
      with_trailing.copy_from(valid)
      expect_raises(TDigest::Error, /payload size/) { TDigest.deserialize(with_trailing) }

      # Invalid compression in payload
      bad_comp = valid.dup
      IO::Memory.new(bad_comp).tap do |m|
        m.pos = 4
        m.write_bytes(-5.0_f64, IO::ByteFormat::LittleEndian)
      end
      expect_raises(TDigest::Error, /compression/) { TDigest.deserialize(bad_comp) }

      # NaN bounds in payload
      bad_bounds = valid.dup
      IO::Memory.new(bad_bounds).tap do |m|
        m.pos = 12
        m.write_bytes(Float64::NAN, IO::ByteFormat::LittleEndian)
      end
      expect_raises(TDigest::Error, /bounds/) { TDigest.deserialize(bad_bounds) }

      # Negative total weight in payload
      bad_weight = valid.dup
      IO::Memory.new(bad_weight).tap do |m|
        m.pos = 28
        m.write_bytes(-1.0_f64, IO::ByteFormat::LittleEndian)
      end
      expect_raises(TDigest::Error, /total weight/) { TDigest.deserialize(bad_weight) }

      # Inconsistent zero centroids with positive total weight
      bad_empty = Bytes.new(TDigest::HEADER_SIZE)
      IO::Memory.new(bad_empty).tap do |m|
        m.write_bytes(TDigest::MAGIC, IO::ByteFormat::LittleEndian)
        m.write_bytes(100.0_f64, IO::ByteFormat::LittleEndian)
        m.write_bytes(Float64::INFINITY, IO::ByteFormat::LittleEndian)
        m.write_bytes(-Float64::INFINITY, IO::ByteFormat::LittleEndian)
        m.write_bytes(10.0_f64, IO::ByteFormat::LittleEndian)
        m.write_bytes(0_u32, IO::ByteFormat::LittleEndian)
      end
      expect_raises(TDigest::Error, /zero centroids/) { TDigest.deserialize(bad_empty) }

      # Invalid centroid mean (NaN / Inf) and weight (<= 0)
      bad_mean = valid.dup
      IO::Memory.new(bad_mean).tap do |m|
        m.pos = TDigest::HEADER_SIZE
        m.write_bytes(Float64::INFINITY, IO::ByteFormat::LittleEndian)
      end
      expect_raises(TDigest::Error, /centroid/) { TDigest.deserialize(bad_mean) }

      bad_cweight = valid.dup
      IO::Memory.new(bad_cweight).tap do |m|
        m.pos = TDigest::HEADER_SIZE + 8
        m.write_bytes(0.0_f64, IO::ByteFormat::LittleEndian)
      end
      expect_raises(TDigest::Error, /centroid/) { TDigest.deserialize(bad_cweight) }
    end
  end
end
